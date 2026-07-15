//! Concurrent fork/join execution for HTO Graph IR.
//!
//! Ready CPU tasks run on native worker threads while ready GPU tasks execute
//! through Metal on the coordinator thread. Each wave publishes outputs only
//! after all its tasks join, so successors never observe partial results.

const std = @import("std");
const GraphIR = @import("../ir/tir.zig");
const Scheduler = @import("../scheduler/scheduler.zig");
const Dag = @import("dag.zig");
const Cpu = @import("cpu.zig");
const Llvm = @import("llvm.zig");
const Metal = @import("metal.zig");
const Scheduled = @import("scheduled.zig");

const LockedAllocator = struct {
    backing: std.mem.Allocator,
    mutex: std.atomic.Mutex = .unlocked,

    fn allocator(self: *LockedAllocator) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &.{
            .alloc = alloc,
            .resize = resize,
            .remap = remap,
            .free = free,
        } };
    }

    fn lock(self: *LockedAllocator) void {
        while (!self.mutex.tryLock()) std.atomic.spinLoopHint();
    }

    fn alloc(context: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *LockedAllocator = @ptrCast(@alignCast(context));
        self.lock();
        defer self.mutex.unlock();
        return self.backing.rawAlloc(len, alignment, ret_addr);
    }

    fn resize(context: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *LockedAllocator = @ptrCast(@alignCast(context));
        self.lock();
        defer self.mutex.unlock();
        return self.backing.rawResize(memory, alignment, new_len, ret_addr);
    }

    fn remap(context: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *LockedAllocator = @ptrCast(@alignCast(context));
        self.lock();
        defer self.mutex.unlock();
        return self.backing.rawRemap(memory, alignment, new_len, ret_addr);
    }

    fn free(context: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *LockedAllocator = @ptrCast(@alignCast(context));
        self.lock();
        defer self.mutex.unlock();
        self.backing.rawFree(memory, alignment, ret_addr);
    }
};

pub const TaskTiming = struct {
    task: []const u8,
    device: Scheduler.Device,
    nanoseconds: u64,
    dispatch_epoch: usize,
};

pub const Metrics = struct {
    end_to_end_ns: u64,
    serial_task_ns: u64,
    overlap_ns: u64,
    speedup_over_serial_work: f64,
    concurrent_waves: usize,
    maximum_wave_width: usize,
    cpu_tasks: usize,
    gpu_tasks: usize,
    metal_commands_submitted: usize,
    metal_completion_wait_ns: u64,
    worker_pool_size: usize,
    cpu_jobs_dispatched: usize,
    early_successor_releases: usize,
    completion_checks: usize,
    completion_waits: usize,
    worker_backpressure_events: usize,
    maximum_deferred_cpu_tasks: usize,
    residency: Scheduled.ResidencyMetrics,
};

pub const Execution = struct {
    result: Cpu.Result,
    metrics: Metrics,
    task_timings: []const TaskTiming,
};

const WorkerContext = struct {
    allocator: std.mem.Allocator,
    session: *Llvm.Session,
    task: GraphIR.TaskIR,
    operation: GraphIR.OperationIR,
    values: []?Cpu.Value,
    completion_hub: *Metal.CompletionHub,
    nanoseconds: u64 = 0,
    failure: ?anyerror = null,

    fn run(context: *WorkerContext) void {
        defer context.completion_hub.notify();
        context.nanoseconds = context.session.runOperation(
            context.allocator,
            context.task.name,
            context.operation,
            context.values,
        ) catch |err| {
            context.failure = err;
            return;
        };
    }
};

const WorkerSlot = struct {
    io: std.Io,
    mutex: std.Io.Mutex = .init,
    condition: std.Io.Condition = .init,
    context: ?*WorkerContext = null,
    completed: bool = true,
    stopping: bool = false,
    thread: ?std.Thread = null,

    fn start(self: *WorkerSlot) !void {
        self.thread = try std.Thread.spawn(.{}, workerMain, .{self});
    }

    fn dispatch(self: *WorkerSlot, context: *WorkerContext) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        std.debug.assert(self.context == null and self.completed);
        self.context = context;
        self.completed = false;
        self.condition.signal(self.io);
    }

    fn wait(self: *WorkerSlot) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        while (!self.completed) self.condition.waitUncancelable(self.io, &self.mutex);
    }

    fn isCompleted(self: *WorkerSlot) bool {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.completed;
    }

    fn stop(self: *WorkerSlot) void {
        self.mutex.lockUncancelable(self.io);
        self.stopping = true;
        self.condition.signal(self.io);
        self.mutex.unlock(self.io);
        if (self.thread) |thread| thread.join();
        self.thread = null;
    }

    fn workerMain(self: *WorkerSlot) void {
        while (true) {
            self.mutex.lockUncancelable(self.io);
            while (self.context == null and !self.stopping)
                self.condition.waitUncancelable(self.io, &self.mutex);
            if (self.stopping) {
                self.mutex.unlock(self.io);
                return;
            }
            const context = self.context.?;
            self.mutex.unlock(self.io);
            context.run();
            self.mutex.lockUncancelable(self.io);
            self.context = null;
            self.completed = true;
            self.condition.broadcast(self.io);
            self.mutex.unlock(self.io);
        }
    }
};

pub const WorkerPool = struct {
    slots: []WorkerSlot,

    pub fn init(allocator: std.mem.Allocator, io: std.Io, capacity: usize) !WorkerPool {
        const slots = try allocator.alloc(WorkerSlot, capacity);
        var started: usize = 0;
        errdefer {
            for (slots[0..started]) |*slot| slot.stop();
        }
        for (slots) |*slot| {
            slot.* = .{ .io = io };
            try slot.start();
            started += 1;
        }
        return .{ .slots = slots };
    }

    pub fn deinit(self: *WorkerPool) void {
        for (self.slots) |*slot| slot.stop();
    }

    fn dispatch(self: *WorkerPool, contexts: []WorkerContext) void {
        std.debug.assert(contexts.len <= self.slots.len);
        for (contexts, self.slots[0..contexts.len]) |*context, *slot| slot.dispatch(context);
    }

    fn wait(self: *WorkerPool, count: usize) void {
        for (self.slots[0..count]) |*slot| slot.wait();
    }
};

const ActiveCpu = struct {
    slot_index: usize,
    context: *WorkerContext,
    dispatch_epoch: usize,
};

const PendingGpu = struct {
    command: Metal.Command,
    task: GraphIR.TaskIR,
    dispatch_epoch: usize,
    submission_ns: u64,
};

const BufferState = struct {
    host: ?Cpu.Value = null,
    gpu: ?Metal.Buffer = null,
    residency: Scheduled.Residency = .uninitialized,
    element_count: usize = 0,
};

pub fn execute(
    allocator: std.mem.Allocator,
    io: std.Io,
    graph: GraphIR.ProgramIR,
    inputs: []const Cpu.Input,
    plan: Scheduler.Plan,
    llvm_session: *Llvm.Session,
    metal_session: *Metal.Session,
) !Execution {
    var worker_pool = try WorkerPool.init(allocator, io, recommendedWorkerCount(graph, plan, null));
    defer worker_pool.deinit();
    return executeWithPool(allocator, io, graph, inputs, plan, llvm_session, metal_session, &worker_pool);
}

/// Executes using caller-owned workers. Benchmark runners use this entry point
/// to exclude thread creation from warm-ups and repeated observations.
pub fn executeWithPool(
    allocator: std.mem.Allocator,
    io: std.Io,
    graph: GraphIR.ProgramIR,
    inputs: []const Cpu.Input,
    plan: Scheduler.Plan,
    llvm_session: *Llvm.Session,
    metal_session: *Metal.Session,
    worker_pool: *WorkerPool,
) !Execution {
    if (graph.pipelines.len != 1) return error.ExpectedSinglePipeline;
    const pipeline = graph.pipelines[0];
    if (plan.assignments.len != pipeline.tasks.len) return error.InvalidSchedulePlan;

    // Worker allocations must be safe across native threads. The final result
    // is copied back to the caller allocator before this temporary heap ends.
    var worker_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer worker_arena.deinit();
    var locked_allocator = LockedAllocator{ .backing = worker_arena.allocator() };
    const worker_allocator = locked_allocator.allocator();
    const values = try worker_allocator.alloc(?Cpu.Value, graph.buffers.len);
    @memset(values, null);
    const states = try worker_allocator.alloc(BufferState, graph.buffers.len);
    for (states) |*state| state.* = .{};
    defer releaseMetalBuffers(states);
    try bindInputs(worker_allocator, graph, pipeline, states, values, inputs);

    var queue = try Dag.SynchronizedReadyQueue.init(worker_allocator, pipeline);
    defer queue.deinit();
    var timings = try std.ArrayList(TaskTiming).initCapacity(worker_allocator, pipeline.tasks.len);
    var dispatch_epoch: usize = 0;
    var concurrent_waves: usize = 0;
    var maximum_wave_width: usize = 0;
    var serial_task_ns: u64 = 0;
    var observed_overlap_ns: u64 = 0;
    var cpu_tasks: usize = 0;
    var gpu_tasks: usize = 0;
    var residency_metrics: Scheduled.ResidencyMetrics = .{};
    const worker_capacity = cpuAssignmentCount(graph, plan);
    if (worker_capacity != 0 and worker_pool.slots.len == 0) return error.InsufficientWorkerCapacity;
    var metal_commands_submitted: usize = 0;
    var metal_completion_wait_ns: u64 = 0;
    var cpu_jobs_dispatched: usize = 0;
    var early_successor_releases: usize = 0;
    var completion_checks: usize = 0;
    var completion_waits: usize = 0;
    var worker_backpressure_events: usize = 0;
    var maximum_deferred_cpu_tasks: usize = 0;
    var completion_hub = try Metal.CompletionHub.init();
    defer completion_hub.deinit();
    var observed_completion_epoch = completion_hub.snapshot();
    const execution_start = std.Io.Clock.Timestamp.now(io, .awake);

    var active_cpu = try std.ArrayList(ActiveCpu).initCapacity(worker_allocator, worker_capacity);
    var pending_gpu = try std.ArrayList(PendingGpu).initCapacity(worker_allocator, pipeline.tasks.len);
    defer for (pending_gpu.items) |*pending| pending.command.deinit();

    while (!queue.isFinished()) {
        completion_checks += 1;
        var completed_any = false;

        // Publish CPU completions one at a time. Each publication can make a
        // successor ready before unrelated CPU or GPU work has finished.
        var cpu_index: usize = 0;
        while (cpu_index < active_cpu.items.len) {
            const active = active_cpu.items[cpu_index];
            if (!worker_pool.slots[active.slot_index].isCompleted()) {
                cpu_index += 1;
                continue;
            }
            const context = active.context;
            if (context.failure) |failure| return failure;
            const output_index: usize = @intCast(context.operation.output);
            if (states[output_index].gpu) |*old_buffer| old_buffer.deinit();
            states[output_index].gpu = null;
            states[output_index].host = values[output_index];
            states[output_index].element_count = valueElementCount(values[output_index] orelse return error.MissingValue);
            states[output_index].residency = .host_only;
            serial_task_ns +|= context.nanoseconds;
            cpu_tasks += 1;
            try timings.append(worker_allocator, .{
                .task = context.task.name,
                .device = .cpu,
                .nanoseconds = context.nanoseconds,
                .dispatch_epoch = active.dispatch_epoch,
            });
            const ready_before = queue.readyCount();
            try queue.complete(context.task.id);
            if (queue.readyCount() > ready_before and active_cpu.items.len - 1 + pending_gpu.items.len > 0)
                early_successor_releases += 1;
            _ = active_cpu.swapRemove(cpu_index);
            completed_any = true;
        }

        // Query Metal without blocking. `wait` is called only after status says
        // completed, so it validates errors and collects device timing without
        // imposing a wave barrier on CPU successor release.
        var gpu_index: usize = 0;
        while (gpu_index < pending_gpu.items.len) {
            const pending = &pending_gpu.items[gpu_index];
            if (!pending.command.isCompleted()) {
                gpu_index += 1;
                continue;
            }
            const completion = try pending.command.wait();
            pending.command.deinit();
            metal_completion_wait_ns +|= completion.wait_ns;
            const task_ns = pending.submission_ns +| completion.gpu_ns;
            serial_task_ns +|= task_ns;
            gpu_tasks += 1;
            try timings.append(worker_allocator, .{
                .task = pending.task.name,
                .device = .gpu,
                .nanoseconds = task_ns,
                .dispatch_epoch = pending.dispatch_epoch,
            });
            const ready_before = queue.readyCount();
            try queue.complete(pending.task.id);
            if (queue.readyCount() > ready_before and active_cpu.items.len + pending_gpu.items.len - 1 > 0)
                early_successor_releases += 1;
            _ = pending_gpu.swapRemove(gpu_index);
            completed_any = true;
        }

        try queue.validateProgress();
        const ready_before_launch = queue.readyCount();
        maximum_wave_width = @max(maximum_wave_width, ready_before_launch);
        if (ready_before_launch > 1) concurrent_waves += 1;
        var launched: usize = 0;
        var deferred_cpu_tasks: usize = 0;
        for (pipeline.tasks) |task_id| {
            if (!try queue.isReady(task_id)) continue;
            const task = graph.taskById(task_id);
            const device = deviceFor(plan, task_id);
            const slot_index = if (device == .cpu and task.operations.len != 0)
                findFreeWorker(worker_pool, active_cpu.items)
            else
                null;
            if (device == .cpu and task.operations.len != 0 and slot_index == null) {
                deferred_cpu_tasks += 1;
                continue;
            }
            if (!try queue.tryTakeReady(task_id)) continue;
            if (task.operations.len == 0) {
                if (task.output != null) return error.UnsupportedSourceTask;
                try queue.complete(task_id);
                completed_any = true;
                continue;
            }
            if (task.operations.len != 1) return error.UnsupportedMultipleOperations;
            const operation = task.operations[0];
            if (device == .cpu) {
                for (operation.inputs) |buffer_id| try ensureHost(
                    worker_allocator,
                    io,
                    graph,
                    buffer_id,
                    states,
                    values,
                    metal_session,
                    &residency_metrics,
                );
                const context = try worker_allocator.create(WorkerContext);
                context.* = .{
                    .allocator = worker_allocator,
                    .session = llvm_session,
                    .task = task,
                    .operation = operation,
                    .values = values,
                    .completion_hub = &completion_hub,
                };
                worker_pool.slots[slot_index.?].dispatch(context);
                try active_cpu.append(worker_allocator, .{
                    .slot_index = slot_index.?,
                    .context = context,
                    .dispatch_epoch = dispatch_epoch,
                });
                cpu_jobs_dispatched += 1;
            } else {
                var pending = try submitGpuTask(
                    worker_allocator,
                    io,
                    task,
                    operation,
                    dispatch_epoch,
                    states,
                    values,
                    metal_session,
                    &completion_hub,
                    &residency_metrics,
                );
                errdefer pending.command.deinit();
                try pending_gpu.append(worker_allocator, pending);
                metal_commands_submitted += 1;
            }
            launched += 1;
        }
        if (deferred_cpu_tasks != 0) worker_backpressure_events += 1;
        maximum_deferred_cpu_tasks = @max(maximum_deferred_cpu_tasks, deferred_cpu_tasks);
        if (launched != 0) dispatch_epoch += 1;
        if (!completed_any and launched == 0) {
            observed_completion_epoch = completion_hub.waitForChange(observed_completion_epoch);
            completion_waits += 1;
        } else {
            observed_completion_epoch = completion_hub.snapshot();
        }
    }

    // Global work-minus-wall time is a conservative observed-overlap measure:
    // orchestration overhead may legitimately reduce it to zero.
    const elapsed_before_result: u64 = @intCast(execution_start.untilNow(io).raw.nanoseconds);
    observed_overlap_ns = serial_task_ns -| elapsed_before_result;

    const end_to_end_ns: u64 = @intCast(execution_start.untilNow(io).raw.nanoseconds);
    const result_buffer = try findResultBuffer(graph, pipeline);
    try ensureHost(
        worker_allocator,
        io,
        graph,
        result_buffer,
        states,
        values,
        metal_session,
        &residency_metrics,
    );
    const result_value = try cloneValue(allocator, values[@intCast(result_buffer)] orelse return error.MissingValue);
    const copied_timings = try allocator.dupe(TaskTiming, timings.items);
    return .{
        .result = .{ .name = graph.bufferById(result_buffer).name, .value = result_value },
        .metrics = .{
            .end_to_end_ns = end_to_end_ns,
            .serial_task_ns = serial_task_ns,
            .overlap_ns = observed_overlap_ns,
            .speedup_over_serial_work = if (end_to_end_ns == 0) 0 else @as(f64, @floatFromInt(serial_task_ns)) / @as(f64, @floatFromInt(end_to_end_ns)),
            .concurrent_waves = concurrent_waves,
            .maximum_wave_width = maximum_wave_width,
            .cpu_tasks = cpu_tasks,
            .gpu_tasks = gpu_tasks,
            .metal_commands_submitted = metal_commands_submitted,
            .metal_completion_wait_ns = metal_completion_wait_ns,
            .worker_pool_size = worker_pool.slots.len,
            .cpu_jobs_dispatched = cpu_jobs_dispatched,
            .early_successor_releases = early_successor_releases,
            .completion_checks = completion_checks,
            .completion_waits = completion_waits,
            .worker_backpressure_events = worker_backpressure_events,
            .maximum_deferred_cpu_tasks = maximum_deferred_cpu_tasks,
            .residency = residency_metrics,
        },
        .task_timings = copied_timings,
    };
}

fn deviceFor(plan: Scheduler.Plan, task_id: GraphIR.TaskId) Scheduler.Device {
    for (plan.assignments) |assignment| if (assignment.task_id == task_id) return assignment.device;
    return .cpu;
}

pub fn cpuAssignmentCount(graph: GraphIR.ProgramIR, plan: Scheduler.Plan) usize {
    var count: usize = 0;
    for (plan.assignments) |assignment| if (assignment.device == .cpu) {
        if (graph.taskById(assignment.task_id).operations.len != 0) count += 1;
    };
    return count;
}

pub fn recommendedWorkerCount(graph: GraphIR.ProgramIR, plan: Scheduler.Plan, requested: ?usize) usize {
    const executable = cpuAssignmentCount(graph, plan);
    if (executable == 0) return 0;
    const limit = requested orelse @max(@as(usize, 1), std.Thread.getCpuCount() catch 1);
    return @min(executable, @max(@as(usize, 1), limit));
}

fn findFreeWorker(worker_pool: *WorkerPool, active: []const ActiveCpu) ?usize {
    for (worker_pool.slots, 0..) |_, slot_index| {
        var reserved = false;
        for (active) |entry| if (entry.slot_index == slot_index) {
            reserved = true;
            break;
        };
        if (!reserved) return slot_index;
    }
    return null;
}

fn submitGpuTask(
    allocator: std.mem.Allocator,
    io: std.Io,
    task: GraphIR.TaskIR,
    operation: GraphIR.OperationIR,
    dispatch_epoch: usize,
    states: []BufferState,
    values: []?Cpu.Value,
    metal_session: *Metal.Session,
    completion_hub: *Metal.CompletionHub,
    residency_metrics: *Scheduled.ResidencyMetrics,
) !PendingGpu {
    const symbol = try allocator.dupeZ(u8, task.name);
    const start = std.Io.Clock.Timestamp.now(io, .awake);
    const input_buffers = try allocator.alloc(Metal.Buffer, operation.inputs.len);
    for (operation.inputs, input_buffers) |buffer_id, *input_buffer| input_buffer.* = try ensureGpu(
        io,
        buffer_id,
        states,
        metal_session,
        residency_metrics,
    );
    const input_length = states[@intCast(operation.inputs[0])].element_count;
    const dimensions = if (operation.kind == .matmul)
        try Cpu.resolveMatmulDimensionsForLengths(
            operation,
            input_length,
            states[@intCast(operation.inputs[1])].element_count,
        )
    else
        null;
    const stencil_dimensions = if (operation.kind == .stencil)
        try Cpu.resolveStencilDimensions(operation, input_length)
    else
        null;
    const output_length: usize = if (operation.kind == .reduce)
        1
    else if (dimensions) |resolved|
        try resolved.outputElementCount()
    else
        input_length;
    const output_index: usize = @intCast(operation.output);
    if (states[output_index].gpu) |*old_buffer| old_buffer.deinit();
    const allocation_start = std.Io.Clock.Timestamp.now(io, .awake);
    states[output_index].gpu = try metal_session.createTypedBuffer(input_buffers[0].scalar, output_length);
    residency_metrics.buffer_allocation_ns +|= elapsed(allocation_start, io);
    residency_metrics.metal_buffer_allocations += 1;
    states[output_index].host = null;
    states[output_index].element_count = output_length;
    states[output_index].residency = .gpu_only;
    values[output_index] = null;
    const command = if (dimensions) |resolved|
        try metal_session.submitMatmulBuffers(
            symbol,
            input_buffers[0],
            input_buffers[1],
            states[output_index].gpu.?,
            resolved,
            completion_hub,
        )
    else if (stencil_dimensions) |resolved|
        try metal_session.submitStencilBuffer(
            symbol,
            input_buffers[0],
            states[output_index].gpu.?,
            resolved,
            completion_hub,
        )
    else
        try metal_session.submitBuffers(
            allocator,
            symbol,
            input_buffers,
            states[output_index].gpu.?,
            input_length,
            operation.kind == .reduce,
            completion_hub,
        );
    return .{
        .command = command,
        .task = task,
        .dispatch_epoch = dispatch_epoch,
        .submission_ns = @intCast(start.untilNow(io).raw.nanoseconds),
    };
}

fn bindInputs(
    allocator: std.mem.Allocator,
    graph: GraphIR.ProgramIR,
    pipeline: GraphIR.PipelineIR,
    states: []BufferState,
    values: []?Cpu.Value,
    inputs: []const Cpu.Input,
) !void {
    const required = try allocator.alloc(bool, graph.buffers.len);
    @memset(required, false);
    for (pipeline.tasks) |task_id| {
        for (graph.taskById(task_id).inputs) |buffer_id| required[@intCast(buffer_id)] = true;
    }
    for (inputs) |input| {
        var matched = false;
        for (graph.buffers) |buffer| {
            const index: usize = @intCast(buffer.id);
            if (buffer.producer != null or !required[index] or !std.mem.eql(u8, buffer.name, input.name)) continue;
            if (values[index] != null) return error.DuplicateInput;
            values[index] = input.value;
            states[index].host = input.value;
            states[index].element_count = valueElementCount(input.value);
            states[index].residency = .host_only;
            matched = true;
        }
        if (!matched) return error.UnknownInput;
    }
    for (graph.buffers) |buffer| {
        const index: usize = @intCast(buffer.id);
        if (buffer.producer == null and required[index] and values[index] == null) return error.MissingInput;
    }
}

fn ensureGpu(
    io: std.Io,
    buffer_id: GraphIR.BufferId,
    states: []BufferState,
    metal_session: *Metal.Session,
    metrics: *Scheduled.ResidencyMetrics,
) !Metal.Buffer {
    const state = &states[@intCast(buffer_id)];
    if (state.gpu) |buffer| switch (state.residency) {
        .gpu_only, .synchronized => {
            metrics.resident_gpu_input_reuses += 1;
            return buffer;
        },
        .host_only, .uninitialized => {},
    };
    const host_value = state.host orelse return error.MissingValue;
    if (state.gpu) |*old_buffer| old_buffer.deinit();
    const start = std.Io.Clock.Timestamp.now(io, .awake);
    state.gpu = try metal_session.createValueBuffer(host_value);
    metrics.host_to_gpu_ns +|= elapsed(start, io);
    metrics.metal_buffer_allocations += 1;
    metrics.host_to_gpu_synchronizations += 1;
    state.element_count = valueElementCount(host_value);
    state.residency = .synchronized;
    return state.gpu.?;
}

fn ensureHost(
    allocator: std.mem.Allocator,
    io: std.Io,
    graph: GraphIR.ProgramIR,
    buffer_id: GraphIR.BufferId,
    states: []BufferState,
    values: []?Cpu.Value,
    metal_session: *Metal.Session,
    metrics: *Scheduled.ResidencyMetrics,
) !void {
    const index: usize = @intCast(buffer_id);
    const state = &states[index];
    switch (state.residency) {
        .host_only, .synchronized => {
            values[index] = state.host;
            return;
        },
        .gpu_only => {},
        .uninitialized => return error.MissingValue,
    }
    const scalar_result = switch (graph.bufferById(buffer_id).type_expr) {
        .scalar => true,
        .array, .matrix => false,
    };
    const start = std.Io.Clock.Timestamp.now(io, .awake);
    const host_value = try metal_session.readValue(allocator, state.gpu orelse return error.MissingValue, scalar_result);
    metrics.gpu_to_host_ns +|= elapsed(start, io);
    metrics.gpu_to_host_synchronizations += 1;
    state.host = host_value;
    state.residency = .synchronized;
    values[index] = host_value;
}

fn releaseMetalBuffers(states: []BufferState) void {
    for (states) |*state| if (state.gpu) |*buffer| {
        buffer.deinit();
        state.gpu = null;
    };
}

fn valueElementCount(value: Cpu.Value) usize {
    return switch (value) {
        .f32_array => |values| values.len,
        .i32_array => |values| values.len,
        .u32_array => |values| values.len,
        .i64_array => |values| values.len,
        .u64_array => |values| values.len,
        .f64_array => |values| values.len,
        .f32_scalar, .i32_scalar, .u32_scalar, .i64_scalar, .u64_scalar, .f64_scalar => 1,
    };
}

fn elapsed(start: std.Io.Clock.Timestamp, io: std.Io) u64 {
    return @intCast(start.untilNow(io).raw.nanoseconds);
}

fn findResultBuffer(graph: GraphIR.ProgramIR, pipeline: GraphIR.PipelineIR) !GraphIR.BufferId {
    const last = graph.taskById(pipeline.tasks[pipeline.tasks.len - 1]);
    return last.output orelse if (last.inputs.len != 0) last.inputs[0] else error.MissingValue;
}

fn cloneValue(allocator: std.mem.Allocator, value: Cpu.Value) !Cpu.Value {
    return switch (value) {
        .f32_array => |items| .{ .f32_array = try allocator.dupe(f32, items) },
        .i32_array => |items| .{ .i32_array = try allocator.dupe(i32, items) },
        .u32_array => |items| .{ .u32_array = try allocator.dupe(u32, items) },
        .i64_array => |items| .{ .i64_array = try allocator.dupe(i64, items) },
        .u64_array => |items| .{ .u64_array = try allocator.dupe(u64, items) },
        .f64_array => |items| .{ .f64_array = try allocator.dupe(f64, items) },
        .f32_scalar => |item| .{ .f32_scalar = item },
        .i32_scalar => |item| .{ .i32_scalar = item },
        .u32_scalar => |item| .{ .u32_scalar = item },
        .i64_scalar => |item| .{ .i64_scalar = item },
        .u64_scalar => |item| .{ .u64_scalar = item },
        .f64_scalar => |item| .{ .f64_scalar = item },
    };
}
