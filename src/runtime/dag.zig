//! Dependency-driven execution state for asynchronous HTO pipelines.
//!
//! This module deliberately contains no CPU-thread or Metal-specific code. It
//! turns Graph IR dependencies into a ready queue that any execution engine can
//! drive. Keeping dependency correctness separate from worker implementation
//! lets the synchronous runtime remain the oracle while asynchronous workers
//! are introduced incrementally.

const std = @import("std");
const GraphIR = @import("../ir/tir.zig");

pub const Error = error{
    DuplicateTask,
    UnknownDependencyTask,
    SelfDependency,
    InvalidTask,
    TaskNotRunning,
    DependencyUnderflow,
    BlockedGraph,
    OutOfMemory,
};

pub const TaskState = enum {
    pending,
    running,
    completed,
};

/// Mutable dependency state for one pipeline invocation. `takeReady` is
/// deterministic in pipeline task order, which makes traces reproducible even
/// before concurrent workers are added. A future synchronized wrapper can
/// safely assign returned tasks to CPU and GPU workers.
pub const ReadyQueue = struct {
    allocator: std.mem.Allocator,
    pipeline: GraphIR.PipelineIR,
    positions: std.AutoHashMap(GraphIR.TaskId, usize),
    remaining_predecessors: []usize,
    states: []TaskState,
    completed_count: usize = 0,

    pub fn init(allocator: std.mem.Allocator, pipeline: GraphIR.PipelineIR) Error!ReadyQueue {
        var positions = std.AutoHashMap(GraphIR.TaskId, usize).init(allocator);
        errdefer positions.deinit();

        for (pipeline.tasks, 0..) |task_id, position| {
            if (positions.contains(task_id)) return Error.DuplicateTask;
            try positions.put(task_id, position);
        }

        const remaining = try allocator.alloc(usize, pipeline.tasks.len);
        errdefer allocator.free(remaining);
        @memset(remaining, 0);
        const states = try allocator.alloc(TaskState, pipeline.tasks.len);
        errdefer allocator.free(states);
        @memset(states, .pending);

        for (pipeline.dependencies) |dependency| {
            const predecessor = positions.get(dependency.predecessor) orelse
                return Error.UnknownDependencyTask;
            const successor = positions.get(dependency.successor) orelse
                return Error.UnknownDependencyTask;
            if (predecessor == successor) return Error.SelfDependency;
            remaining[successor] = std.math.add(usize, remaining[successor], 1) catch
                return Error.DependencyUnderflow;
        }

        return .{
            .allocator = allocator,
            .pipeline = pipeline,
            .positions = positions,
            .remaining_predecessors = remaining,
            .states = states,
        };
    }

    pub fn deinit(self: *ReadyQueue) void {
        self.positions.deinit();
        self.allocator.free(self.remaining_predecessors);
        self.allocator.free(self.states);
        self.* = undefined;
    }

    /// Claims the next dependency-ready task. Returning null means either all
    /// work is complete, tasks are currently running, or the graph is blocked.
    pub fn takeReady(self: *ReadyQueue) ?GraphIR.TaskId {
        for (self.pipeline.tasks, 0..) |task_id, position| {
            if (self.states[position] == .pending and self.remaining_predecessors[position] == 0) {
                self.states[position] = .running;
                return task_id;
            }
        }
        return null;
    }

    /// Claims a particular task only if it is currently dependency-ready.
    /// Executors use this to apply resource backpressure without hiding other
    /// ready work that can run on a different device.
    pub fn tryTakeReady(self: *ReadyQueue, task_id: GraphIR.TaskId) Error!bool {
        const position = self.positions.get(task_id) orelse return Error.InvalidTask;
        if (self.states[position] != .pending or self.remaining_predecessors[position] != 0)
            return false;
        self.states[position] = .running;
        return true;
    }

    pub fn isReady(self: *const ReadyQueue, task_id: GraphIR.TaskId) Error!bool {
        const position = self.positions.get(task_id) orelse return Error.InvalidTask;
        return self.states[position] == .pending and self.remaining_predecessors[position] == 0;
    }

    /// Marks one claimed task complete and unlocks its direct successors.
    pub fn complete(self: *ReadyQueue, task_id: GraphIR.TaskId) Error!void {
        const position = self.positions.get(task_id) orelse return Error.InvalidTask;
        if (self.states[position] != .running) return Error.TaskNotRunning;
        self.states[position] = .completed;
        self.completed_count += 1;

        for (self.pipeline.dependencies) |dependency| {
            if (dependency.predecessor != task_id) continue;
            const successor = self.positions.get(dependency.successor) orelse
                return Error.UnknownDependencyTask;
            if (self.remaining_predecessors[successor] == 0)
                return Error.DependencyUnderflow;
            self.remaining_predecessors[successor] -= 1;
        }
    }

    pub fn isFinished(self: *const ReadyQueue) bool {
        return self.completed_count == self.pipeline.tasks.len;
    }

    pub fn runningCount(self: *const ReadyQueue) usize {
        var count: usize = 0;
        for (self.states) |state| if (state == .running) {
            count += 1;
        };
        return count;
    }

    pub fn readyCount(self: *const ReadyQueue) usize {
        var count: usize = 0;
        for (self.states, self.remaining_predecessors) |state, remaining| {
            if (state == .pending and remaining == 0) count += 1;
        }
        return count;
    }

    /// Reports a cycle or malformed dependency set only when no ready or
    /// running task can make progress and unfinished work remains.
    pub fn validateProgress(self: *const ReadyQueue) Error!void {
        if (!self.isFinished() and self.readyCount() == 0 and self.runningCount() == 0)
            return Error.BlockedGraph;
    }
};

/// Thread-safe facade used by concurrent executors. The current wave executor
/// coordinates claims centrally, while this synchronization contract also
/// permits future persistent workers to claim and complete tasks directly.
pub const SynchronizedReadyQueue = struct {
    inner: ReadyQueue,
    mutex: std.atomic.Mutex = .unlocked,

    pub fn init(allocator: std.mem.Allocator, pipeline: GraphIR.PipelineIR) Error!SynchronizedReadyQueue {
        return .{ .inner = try ReadyQueue.init(allocator, pipeline) };
    }

    pub fn deinit(self: *SynchronizedReadyQueue) void {
        self.inner.deinit();
        self.* = undefined;
    }

    fn lock(self: *SynchronizedReadyQueue) void {
        while (!self.mutex.tryLock()) std.atomic.spinLoopHint();
    }

    pub fn takeReady(self: *SynchronizedReadyQueue) ?GraphIR.TaskId {
        self.lock();
        defer self.mutex.unlock();
        return self.inner.takeReady();
    }

    pub fn tryTakeReady(self: *SynchronizedReadyQueue, task_id: GraphIR.TaskId) Error!bool {
        self.lock();
        defer self.mutex.unlock();
        return self.inner.tryTakeReady(task_id);
    }

    pub fn isReady(self: *SynchronizedReadyQueue, task_id: GraphIR.TaskId) Error!bool {
        self.lock();
        defer self.mutex.unlock();
        return self.inner.isReady(task_id);
    }

    pub fn complete(self: *SynchronizedReadyQueue, task_id: GraphIR.TaskId) Error!void {
        self.lock();
        defer self.mutex.unlock();
        return self.inner.complete(task_id);
    }

    pub fn isFinished(self: *SynchronizedReadyQueue) bool {
        self.lock();
        defer self.mutex.unlock();
        return self.inner.isFinished();
    }

    pub fn readyCount(self: *SynchronizedReadyQueue) usize {
        self.lock();
        defer self.mutex.unlock();
        return self.inner.readyCount();
    }

    pub fn validateProgress(self: *SynchronizedReadyQueue) Error!void {
        self.lock();
        defer self.mutex.unlock();
        return self.inner.validateProgress();
    }
};

pub const Analysis = struct {
    topological_order: []const GraphIR.TaskId,
    maximum_ready_width: usize,
};

/// Simulates dependency completion without executing kernels. The maximum
/// ready width is an upper bound on task-level parallelism and will be recorded
/// beside future overlap measurements.
pub fn analyze(allocator: std.mem.Allocator, pipeline: GraphIR.PipelineIR) Error!Analysis {
    var queue = try ReadyQueue.init(allocator, pipeline);
    defer queue.deinit();
    var order = try std.ArrayList(GraphIR.TaskId).initCapacity(allocator, pipeline.tasks.len);
    defer order.deinit(allocator);
    var maximum_ready_width: usize = 0;

    while (!queue.isFinished()) {
        try queue.validateProgress();
        maximum_ready_width = @max(maximum_ready_width, queue.readyCount());
        const task_id = queue.takeReady() orelse return Error.BlockedGraph;
        try order.append(allocator, task_id);
        try queue.complete(task_id);
    }
    return .{
        .topological_order = try order.toOwnedSlice(allocator),
        .maximum_ready_width = maximum_ready_width,
    };
}

const testing = std.testing;

test "ready queue exposes independent DAG branches before their join" {
    const tasks = [_]GraphIR.TaskId{ 0, 1, 2, 3 };
    const dependencies = [_]GraphIR.Dependency{
        .{ .predecessor = 0, .successor = 2, .buffer = 0 },
        .{ .predecessor = 1, .successor = 2, .buffer = 1 },
        .{ .predecessor = 2, .successor = 3, .buffer = 2 },
    };
    const pipeline: GraphIR.PipelineIR = .{
        .name = "fork_join",
        .tasks = &tasks,
        .dependencies = &dependencies,
    };
    var queue = try ReadyQueue.init(testing.allocator, pipeline);
    defer queue.deinit();

    try testing.expectEqual(@as(usize, 2), queue.readyCount());
    try testing.expectEqual(@as(GraphIR.TaskId, 0), queue.takeReady().?);
    try testing.expectEqual(@as(GraphIR.TaskId, 1), queue.takeReady().?);
    try testing.expectEqual(@as(usize, 2), queue.runningCount());
    try queue.complete(1);
    try testing.expectEqual(@as(usize, 0), queue.readyCount());
    try queue.complete(0);
    try testing.expectEqual(@as(GraphIR.TaskId, 2), queue.takeReady().?);
    try queue.complete(2);
    try testing.expectEqual(@as(GraphIR.TaskId, 3), queue.takeReady().?);
    try queue.complete(3);
    try testing.expect(queue.isFinished());

    const analysis = try analyze(testing.allocator, pipeline);
    defer testing.allocator.free(analysis.topological_order);
    try testing.expectEqual(@as(usize, 2), analysis.maximum_ready_width);
}

test "ready queue detects a dependency cycle" {
    const tasks = [_]GraphIR.TaskId{ 0, 1 };
    const dependencies = [_]GraphIR.Dependency{
        .{ .predecessor = 0, .successor = 1, .buffer = 0 },
        .{ .predecessor = 1, .successor = 0, .buffer = 1 },
    };
    const pipeline: GraphIR.PipelineIR = .{
        .name = "cycle",
        .tasks = &tasks,
        .dependencies = &dependencies,
    };
    try testing.expectError(Error.BlockedGraph, analyze(testing.allocator, pipeline));
}

test "ready queue rejects dependencies outside the pipeline" {
    const tasks = [_]GraphIR.TaskId{0};
    const dependencies = [_]GraphIR.Dependency{
        .{ .predecessor = 0, .successor = 4, .buffer = 0 },
    };
    const pipeline: GraphIR.PipelineIR = .{
        .name = "invalid",
        .tasks = &tasks,
        .dependencies = &dependencies,
    };
    try testing.expectError(Error.UnknownDependencyTask, ReadyQueue.init(testing.allocator, pipeline));
}
