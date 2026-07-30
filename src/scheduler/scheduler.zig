const std = @import("std");
const Ast = @import("../ast/ast.zig");
const GraphIR = @import("../ir/tir.zig");

pub const Device = enum { cpu, gpu, fgpa, tpu };

pub const Policy = enum {
    cpu_only,
    gpu_only,
    threshold,
    cost_based,
    guarded_cost,
    locality_aware,
    /// Heterogeneous Earliest Finish Time: rank the DAG by upward rank, then
    /// place each task in the earliest CPU or GPU timeline slot.
    heft,
    /// Critical Path on a Processor: pin the critical path to its cheapest
    /// legal device and schedule remaining tasks by earliest finish time.
    cpop,
};

pub const TaskCost = struct {
    task_id: GraphIR.TaskId,
    element_count: u64,
    cpu_ns: u64,
    gpu_ns: u64,
    transition_ns: u64 = 0,
    cpu_to_gpu_ns: ?u64 = null,
    gpu_to_cpu_ns: ?u64 = null,
    final_readback_ns: ?u64 = null,
    calibrated: bool = false,
    resident_gpu_threshold_elements: ?u64 = null,
    cold_gpu_threshold_elements: ?u64 = null,
};

pub const Options = struct {
    gpu_available: bool = true,
    gpu_threshold_elements: u64 = 65_536,
    /// Locality scheduling requires a device switch to earn back more than its
    /// raw transition estimate, protecting against noisy marginal decisions.
    locality_switch_multiplier: f64 = 1.25,
    /// Guarded cost scheduling avoids GPU launch for fine-grained work and
    /// requires a non-marginal predicted win above that granularity.
    guarded_gpu_minimum_elements: u64 = 65_536,
    guarded_required_speedup: f64 = 1.25,
};

/// Transparent analytical coefficients used before empirical calibration is
/// available. They are deliberately exposed and serialized by benchmarks so
/// experiments can reproduce, replace, or fit them for another machine.
pub const CostModel = struct {
    cpu_ns_per_operation: f64 = 1.0,
    gpu_ns_per_operation: f64 = 0.10,
    gpu_launch_ns: f64 = 20_000.0,
    transition_fixed_ns: f64 = 5_000.0,
    transition_bytes_per_ns: f64 = 20.0,
};

pub const Assignment = struct {
    task_id: GraphIR.TaskId,
    device: Device,
    /// Effective scheduling granularity used by threshold and guarded policies.
    element_count: u64,
    estimated_execution_ns: u64,
    estimated_transition_ns: u64,
    /// Algorithm evidence used by the CLI, JSON exports, and compiler studio.
    /// Greedy policies leave these fields null because they do not construct a
    /// static resource timeline.
    priority_rank_ns: ?u64 = null,
    estimated_start_ns: ?u64 = null,
    estimated_finish_ns: ?u64 = null,
    critical_path: bool = false,
};

pub const Plan = struct {
    policy: Policy,
    assignments: []const Assignment,
    estimated_total_ns: u64,
    device_switches: usize,
};

pub fn estimateCosts(
    allocator: std.mem.Allocator,
    graph: GraphIR.ProgramIR,
    element_count: u64,
    model: CostModel,
) ![]TaskCost {
    if (model.transition_bytes_per_ns <= 0) return error.InvalidCostModel;
    const costs = try allocator.alloc(TaskCost, graph.tasks.len);
    for (graph.tasks, costs) |task, *cost| {
        var operations: u64 = 0;
        for (task.operations) |operation| operations +|= operationWorkUnits(operation, element_count);
        if (task.structured_body) |body| operations +|= structuredWorkUnits(body, element_count);
        const task_elements = taskElementCount(graph, task, element_count);
        var bytes: u64 = 0;
        for (task.inputs) |buffer_id| bytes +|= if (bufferByIdSafe(graph, buffer_id)) |buffer|
            bufferBytes(buffer, element_count)
        else
            element_count *| 4;
        if (task.output) |buffer_id| bytes +|= if (bufferByIdSafe(graph, buffer_id)) |buffer|
            bufferBytes(buffer, task_elements)
        else
            task_elements *| 4;
        cost.* = .{
            .task_id = task.id,
            .element_count = task_elements,
            .cpu_ns = estimateNanoseconds(@as(f64, @floatFromInt(operations)) * model.cpu_ns_per_operation),
            .gpu_ns = if (task.operations.len == 0 and task.structured_body == null) 0 else estimateNanoseconds(
                model.gpu_launch_ns + @as(f64, @floatFromInt(operations)) * model.gpu_ns_per_operation,
            ),
            .transition_ns = estimateNanoseconds(
                model.transition_fixed_ns + @as(f64, @floatFromInt(bytes)) / model.transition_bytes_per_ns,
            ),
        };
    }
    return costs;
}

/// Estimates target-independent work from the programmable AST. The model is
/// intentionally transparent: arithmetic, comparisons, indexed memory access,
/// and assignments each contribute one unit; a top-level parallel loop scales
/// its body by the runtime element count. Empirical calibration may replace
/// these analytical coefficients without changing HEFT/CPOP semantics.
fn structuredWorkUnits(block: Ast.Block, element_count: u64) u64 {
    var units: u64 = 0;
    for (block.statements) |statement| units +|= structuredStatementWork(statement.*, element_count);
    return @max(units, 1);
}

fn structuredStatementWork(statement: Ast.Statement, element_count: u64) u64 {
    return switch (statement) {
        .variable => |variable| 1 +| structuredExpressionWork(variable.initializer.*),
        .assignment => |assignment| 1 +| structuredExpressionWork(assignment.target.*) +| structuredExpressionWork(assignment.value.*),
        .conditional => |conditional| structuredExpressionWork(conditional.condition.*) +|
            @max(structuredWorkUnits(conditional.then_block, 1), if (conditional.else_block) |body| structuredWorkUnits(body, 1) else 0),
        .loop => |loop| loop_work: {
            const iterations = if (loop.parallel)
                element_count
            else
                constantLoopIterations(loop.start.*, loop.end.*) orelse element_count;
            break :loop_work structuredWorkUnits(loop.body, 1) *| iterations;
        },
        .return_value => |expression| if (expression) |value| 1 +| structuredExpressionWork(value.*) else 1,
        .expression => |expression| structuredExpressionWork(expression.*),
    };
}

fn structuredExpressionWork(expression: Ast.Expression) u64 {
    return switch (expression) {
        .integer, .floating, .boolean, .name => 0,
        .index => |index| work: {
            var units: u64 = 1;
            for (index.indices) |item| units +|= structuredExpressionWork(item.*);
            break :work units;
        },
        .unary => |unary| 1 +| structuredExpressionWork(unary.operand.*),
        .binary => |binary| 1 +| structuredExpressionWork(binary.left.*) +| structuredExpressionWork(binary.right.*),
        .call => |call| work: {
            var units: u64 = 1;
            for (call.arguments) |argument| units +|= structuredExpressionWork(argument.*);
            break :work units;
        },
    };
}

fn constantLoopIterations(start: Ast.Expression, end: Ast.Expression) ?u64 {
    const first = switch (start) {
        .integer => |literal| std.fmt.parseInt(u64, literal.value, 10) catch return null,
        else => return null,
    };
    const last = switch (end) {
        .integer => |literal| std.fmt.parseInt(u64, literal.value, 10) catch return null,
        else => return null,
    };
    return if (last >= first) last - first else 0;
}

fn taskElementCount(graph: GraphIR.ProgramIR, task: GraphIR.TaskIR, fallback: u64) u64 {
    if (task.output) |output| if (bufferByIdSafe(graph, output)) |buffer|
        return shapeElementCount(buffer.shape) orelse fallback;
    if (task.inputs.len != 0) if (bufferByIdSafe(graph, task.inputs[0])) |buffer|
        return shapeElementCount(buffer.shape) orelse fallback;
    return fallback;
}

fn bufferByIdSafe(graph: GraphIR.ProgramIR, id: GraphIR.BufferId) ?GraphIR.BufferIR {
    const index: usize = @intCast(id);
    return if (index < graph.buffers.len) graph.buffers[index] else null;
}

fn bufferBytes(buffer: GraphIR.BufferIR, fallback_elements: u64) u64 {
    const elements = shapeElementCount(buffer.shape) orelse fallback_elements;
    return elements *| scalarByteWidth(buffer.type_expr);
}

fn shapeElementCount(shape: Ast.Shape) ?u64 {
    return switch (shape) {
        .scalar => 1,
        .dynamic_array, .dynamic_matrix => null,
        .array => |dimension| constantValue(dimension),
        .matrix => |matrix| if (constantValue(matrix.rows)) |rows|
            if (constantValue(matrix.columns)) |columns| rows *| columns else null
        else
            null,
    };
}

fn scalarByteWidth(type_expr: Ast.TypeExpression) u64 {
    const scalar = switch (type_expr) {
        .scalar => |value| value,
        .array => |child| switch (child.*) {
            .scalar => |value| value,
            else => return 4,
        },
        .matrix => |child| switch (child.*) {
            .scalar => |value| value,
            else => return 4,
        },
    };
    return switch (scalar) {
        .bool, .i8, .u8 => 1,
        .i16, .u16, .f16 => 2,
        .i32, .u32, .f32 => 4,
        .i64, .u64, .f64 => 8,
        .string => 8,
    };
}

pub fn operationWorkUnits(operation: GraphIR.OperationIR, element_count: u64) u64 {
    return switch (operation.opcode) {
        .identity, .sum => element_count,
        .square, .add, .multiply => element_count *| 2,
        .matmul => estimateMatmulOperations(operation, element_count),
        .box_blur_3x3 => element_count *| 10,
        .fused => fused: {
            const fused_map = operation.fused_map orelse break :fused 0;
            var units: u64 = 0;
            for (fused_map.steps) |step| units +|= switch (step.opcode) {
                .identity => element_count,
                .square, .add, .multiply => element_count *| 2,
                else => 0,
            };
            break :fused units;
        },
    };
}

fn estimateMatmulOperations(operation: GraphIR.OperationIR, element_count: u64) u64 {
    const shape = operation.matmul_shape orelse return element_count *| 2;
    const rows = constantValue(shape.rows);
    const inner = constantValue(shape.inner);
    const columns = constantValue(shape.columns);
    if (rows != null and inner != null and columns != null)
        return rows.? *| inner.? *| columns.? *| 2;
    if (dimensionEql(shape.rows, shape.inner) and dimensionEql(shape.inner, shape.columns)) {
        const dimension = integerSquareRoot(element_count);
        if (dimension *| dimension == element_count) return dimension *| dimension *| dimension *| 2;
    }
    return element_count *| 2;
}

fn constantValue(dimension: Ast.Dimension) ?u64 {
    return switch (dimension) {
        .constant => |value| value,
        .symbolic => null,
    };
}

fn dimensionEql(left: Ast.Dimension, right: Ast.Dimension) bool {
    return switch (left) {
        .constant => |value| switch (right) {
            .constant => |other| value == other,
            else => false,
        },
        .symbolic => |value| switch (right) {
            .symbolic => |other| std.mem.eql(u8, value, other),
            else => false,
        },
    };
}

fn integerSquareRoot(value: u64) u64 {
    if (value == 0) return 0;
    var root: u64 = @intFromFloat(@sqrt(@as(f64, @floatFromInt(value))));
    while (root > value / root) root -= 1;
    while (root + 1 <= value / (root + 1)) root += 1;
    return root;
}

fn estimateNanoseconds(value: f64) u64 {
    if (!std.math.isFinite(value) or value <= 0) return 0;
    if (value >= @as(f64, @floatFromInt(std.math.maxInt(u64)))) return std.math.maxInt(u64);
    return @intFromFloat(@ceil(value));
}

pub fn schedule(
    allocator: std.mem.Allocator,
    graph: GraphIR.ProgramIR,
    pipeline: GraphIR.PipelineIR,
    policy: Policy,
    costs: []const TaskCost,
    options: Options,
) !Plan {
    if (policy == .heft or policy == .cpop)
        return scheduleRankedDag(allocator, graph, pipeline, policy, costs, options);

    var assignments = try std.ArrayList(Assignment).initCapacity(allocator, pipeline.tasks.len);
    var previous_device: ?Device = null;
    var estimated_total_ns: u64 = 0;
    var device_switches: usize = 0;

    for (pipeline.tasks, 0..) |task_id, task_index| {
        const task = graph.taskById(task_id);
        const cost = findCost(costs, task_id) orelse return error.MissingTaskCost;
        const is_final = task_index + 1 == pipeline.tasks.len;
        const device = chooseDevice(task, policy, cost, previous_device, is_final, options);
        const transition = if (previous_device) |previous|
            if (previous != device) transitionCost(cost, previous, device) else 0
        else if (device == .gpu)
            transitionCost(cost, .cpu, .gpu)
        else
            0;
        if (previous_device != null and previous_device.? != device) device_switches += 1;
        const execution = if (device == .cpu) cost.cpu_ns else cost.gpu_ns;
        estimated_total_ns = std.math.add(u64, estimated_total_ns, execution) catch return error.CostOverflow;
        estimated_total_ns = std.math.add(u64, estimated_total_ns, transition) catch return error.CostOverflow;
        try assignments.append(allocator, .{
            .task_id = task_id,
            .device = device,
            .element_count = cost.element_count,
            .estimated_execution_ns = execution,
            .estimated_transition_ns = transition,
        });
        previous_device = device;
    }

    // Pipeline results are materialized on the host. Charge the final lazy
    // readback separately from task-to-task device switches.
    if (previous_device == .gpu and assignments.items.len != 0) {
        const last_cost = findCost(costs, assignments.items[assignments.items.len - 1].task_id) orelse
            return error.MissingTaskCost;
        const final_readback = last_cost.final_readback_ns orelse transitionCost(last_cost, .gpu, .cpu);
        estimated_total_ns = std.math.add(u64, estimated_total_ns, final_readback) catch return error.CostOverflow;
        assignments.items[assignments.items.len - 1].estimated_transition_ns = std.math.add(
            u64,
            assignments.items[assignments.items.len - 1].estimated_transition_ns,
            final_readback,
        ) catch return error.CostOverflow;
    }

    return .{
        .policy = policy,
        .assignments = try assignments.toOwnedSlice(allocator),
        .estimated_total_ns = estimated_total_ns,
        .device_switches = device_switches,
    };
}

fn chooseDevice(
    task: GraphIR.TaskIR,
    policy: Policy,
    cost: TaskCost,
    previous_device: ?Device,
    is_final: bool,
    options: Options,
) Device {
    if (policy == .cpu_only) return .cpu;
    if (policy == .gpu_only) return if (options.gpu_available and task.gpu_legal) .gpu else .cpu;

    switch (task.placement) {
        .explicit => |device| switch (device) {
            .cpu => return .cpu,
            .gpu => return if (options.gpu_available and task.gpu_legal) .gpu else .cpu,
        },
        .automatic => {},
    }
    if (!options.gpu_available or !task.gpu_legal) return .cpu;

    return switch (policy) {
        .threshold => thresholdDevice(cost, previous_device, is_final, options.gpu_threshold_elements),
        .cost_based => lowerEstimatedCost(cost, previous_device, is_final, 1.0, 1.0),
        .guarded_cost => if (cost.element_count < options.guarded_gpu_minimum_elements)
            .cpu
        else
            lowerEstimatedCost(cost, previous_device, is_final, 1.0, options.guarded_required_speedup),
        .locality_aware => lowerEstimatedCost(cost, previous_device, is_final, options.locality_switch_multiplier, 1.0),
        .cpu_only, .gpu_only, .heft, .cpop => unreachable,
    };
}

const RankedTask = struct {
    task_id: GraphIR.TaskId,
    priority_ns: u64,
};

const TimelineSlot = struct {
    start_ns: u64,
    finish_ns: u64,
};

const Candidate = struct {
    device: Device,
    start_ns: u64,
    finish_ns: u64,
    transition_ns: u64,
};

/// Implements the canonical two-resource forms of HEFT and CPOP. CPU and GPU
/// are modelled as one logical execution resource each; an edge pays a
/// directional residency/synchronization cost only when its endpoints use
/// different devices. Explicit placement and GPU availability remain hard
/// legality constraints.
fn scheduleRankedDag(
    allocator: std.mem.Allocator,
    graph: GraphIR.ProgramIR,
    pipeline: GraphIR.PipelineIR,
    policy: Policy,
    costs: []const TaskCost,
    options: Options,
) !Plan {
    const count = pipeline.tasks.len;
    if (count == 0) return .{ .policy = policy, .assignments = &.{}, .estimated_total_ns = 0, .device_switches = 0 };

    const upward = try allocator.alloc(u64, graph.tasks.len);
    @memset(upward, 0);
    const upward_done = try allocator.alloc(bool, graph.tasks.len);
    @memset(upward_done, false);
    for (pipeline.tasks) |task_id| _ = try computeUpwardRank(graph, pipeline, costs, task_id, upward, upward_done, options);

    const downward = try allocator.alloc(u64, graph.tasks.len);
    @memset(downward, 0);
    try computeDownwardRanks(graph, pipeline, costs, downward, options);

    const critical = try allocator.alloc(bool, graph.tasks.len);
    @memset(critical, false);
    if (policy == .cpop) try markCriticalPath(graph, pipeline, costs, upward, critical, options);
    const critical_device = if (policy == .cpop)
        chooseCriticalPathDevice(graph, pipeline, costs, critical, options)
    else
        null;

    var ranked = try std.ArrayList(RankedTask).initCapacity(allocator, count);
    for (pipeline.tasks) |task_id| try ranked.append(allocator, .{
        .task_id = task_id,
        .priority_ns = if (policy == .heft) upward[@intCast(task_id)] else std.math.add(u64, upward[@intCast(task_id)], downward[@intCast(task_id)]) catch std.math.maxInt(u64),
    });
    std.mem.sort(RankedTask, ranked.items, {}, struct {
        fn lessThan(_: void, left: RankedTask, right: RankedTask) bool {
            if (left.priority_ns != right.priority_ns) return left.priority_ns > right.priority_ns;
            return left.task_id < right.task_id;
        }
    }.lessThan);

    const scheduled = try allocator.alloc(bool, graph.tasks.len);
    @memset(scheduled, false);
    const devices = try allocator.alloc(Device, graph.tasks.len);
    const starts = try allocator.alloc(u64, graph.tasks.len);
    @memset(starts, 0);
    const finishes = try allocator.alloc(u64, graph.tasks.len);
    @memset(finishes, 0);
    const transitions = try allocator.alloc(u64, graph.tasks.len);
    @memset(transitions, 0);
    var cpu_slots = try std.ArrayList(TimelineSlot).initCapacity(allocator, count);
    var gpu_slots = try std.ArrayList(TimelineSlot).initCapacity(allocator, count);

    // Rank order is precedence-compatible for positive computation costs. The
    // readiness loop also handles zero-cost source/sink tasks deterministically.
    var remaining = count;
    while (remaining != 0) {
        var made_progress = false;
        for (ranked.items) |item| {
            const index: usize = @intCast(item.task_id);
            if (scheduled[index] or !predecessorsScheduled(pipeline, item.task_id, scheduled)) continue;
            const task = graph.taskById(item.task_id);
            const cost = findCost(costs, item.task_id) orelse return error.MissingTaskCost;
            const forced = if (critical[index]) critical_device else null;
            const candidate = try bestCandidate(
                pipeline,
                task,
                cost,
                forced,
                devices,
                finishes,
                &cpu_slots,
                &gpu_slots,
                options,
            );
            devices[index] = candidate.device;
            starts[index] = candidate.start_ns;
            finishes[index] = candidate.finish_ns;
            transitions[index] = candidate.transition_ns;
            try insertSlot(allocator, if (candidate.device == .cpu) &cpu_slots else &gpu_slots, .{
                .start_ns = candidate.start_ns,
                .finish_ns = candidate.finish_ns,
            });
            scheduled[index] = true;
            remaining -= 1;
            made_progress = true;
        }
        if (!made_progress) return error.CyclicPipeline;
    }

    var assignments = try std.ArrayList(Assignment).initCapacity(allocator, count);
    var switches: usize = 0;
    for (pipeline.tasks) |task_id| {
        const index: usize = @intCast(task_id);
        const cost = findCost(costs, task_id) orelse return error.MissingTaskCost;
        for (pipeline.dependencies) |edge| if (edge.successor == task_id and devices[@intCast(edge.predecessor)] != devices[index]) {
            switches += 1;
        };
        try assignments.append(allocator, .{
            .task_id = task_id,
            .device = devices[index],
            .element_count = cost.element_count,
            .estimated_execution_ns = if (devices[index] == .cpu) cost.cpu_ns else cost.gpu_ns,
            .estimated_transition_ns = transitions[index],
            .priority_rank_ns = if (policy == .heft) upward[index] else std.math.add(u64, upward[index], downward[index]) catch std.math.maxInt(u64),
            .estimated_start_ns = starts[index],
            .estimated_finish_ns = finishes[index],
            .critical_path = critical[index],
        });
    }
    var makespan: u64 = 0;
    for (pipeline.tasks) |task_id| makespan = @max(makespan, finishes[@intCast(task_id)]);
    return .{
        .policy = policy,
        .assignments = try assignments.toOwnedSlice(allocator),
        .estimated_total_ns = makespan,
        .device_switches = switches,
    };
}

fn averageExecutionCost(cost: TaskCost, task: GraphIR.TaskIR, options: Options) u64 {
    const cpu_legal = placementAllows(task, .cpu, options);
    const gpu_legal = placementAllows(task, .gpu, options);
    if (!gpu_legal) return cost.cpu_ns;
    if (!cpu_legal) return cost.gpu_ns;
    return cost.cpu_ns / 2 + cost.gpu_ns / 2 + (cost.cpu_ns % 2 + cost.gpu_ns % 2) / 2;
}

fn averageCommunicationCost(cost: TaskCost, options: Options) u64 {
    if (!options.gpu_available) return 0;
    const forward = transitionCost(cost, .cpu, .gpu);
    const backward = transitionCost(cost, .gpu, .cpu);
    return forward / 2 + backward / 2 + (forward % 2 + backward % 2) / 2;
}

fn computeUpwardRank(graph: GraphIR.ProgramIR, pipeline: GraphIR.PipelineIR, costs: []const TaskCost, task_id: GraphIR.TaskId, ranks: []u64, done: []bool, options: Options) !u64 {
    const index: usize = @intCast(task_id);
    if (done[index]) return ranks[index];
    const task = graph.taskById(task_id);
    const cost = findCost(costs, task_id) orelse return error.MissingTaskCost;
    var successor_max: u64 = 0;
    for (pipeline.dependencies) |edge| if (edge.predecessor == task_id) {
        const successor_cost = findCost(costs, edge.successor) orelse return error.MissingTaskCost;
        const child_rank = try computeUpwardRank(graph, pipeline, costs, edge.successor, ranks, done, options);
        successor_max = @max(successor_max, std.math.add(u64, averageCommunicationCost(successor_cost, options), child_rank) catch std.math.maxInt(u64));
    };
    ranks[index] = std.math.add(u64, averageExecutionCost(cost, task, options), successor_max) catch std.math.maxInt(u64);
    done[index] = true;
    return ranks[index];
}

fn computeDownwardRanks(graph: GraphIR.ProgramIR, pipeline: GraphIR.PipelineIR, costs: []const TaskCost, ranks: []u64, options: Options) !void {
    var processed = try std.ArrayList(GraphIR.TaskId).initCapacity(std.heap.page_allocator, pipeline.tasks.len);
    defer processed.deinit(std.heap.page_allocator);
    while (processed.items.len != pipeline.tasks.len) {
        var progress = false;
        for (pipeline.tasks) |task_id| {
            if (containsTask(processed.items, task_id) or !allPredecessorsIn(pipeline, task_id, processed.items)) continue;
            var best: u64 = 0;
            for (pipeline.dependencies) |edge| if (edge.successor == task_id) {
                const predecessor = graph.taskById(edge.predecessor);
                const predecessor_cost = findCost(costs, edge.predecessor) orelse return error.MissingTaskCost;
                const edge_cost = findCost(costs, task_id) orelse return error.MissingTaskCost;
                const value = std.math.add(u64, ranks[@intCast(edge.predecessor)], averageExecutionCost(predecessor_cost, predecessor, options)) catch std.math.maxInt(u64);
                best = @max(best, std.math.add(u64, value, averageCommunicationCost(edge_cost, options)) catch std.math.maxInt(u64));
            };
            ranks[@intCast(task_id)] = best;
            try processed.append(std.heap.page_allocator, task_id);
            progress = true;
        }
        if (!progress) return error.CyclicPipeline;
    }
}

fn markCriticalPath(graph: GraphIR.ProgramIR, pipeline: GraphIR.PipelineIR, costs: []const TaskCost, upward: []const u64, critical: []bool, options: Options) !void {
    var current: ?GraphIR.TaskId = null;
    for (pipeline.tasks) |task_id| {
        if (!hasPredecessor(pipeline, task_id) and
            (current == null or upward[@intCast(task_id)] > upward[@intCast(current.?)]))
            current = task_id;
    }
    while (current) |task_id| {
        critical[@intCast(task_id)] = true;
        var next: ?GraphIR.TaskId = null;
        var best: u64 = 0;
        for (pipeline.dependencies) |edge| if (edge.predecessor == task_id) {
            const successor_cost = findCost(costs, edge.successor) orelse return error.MissingTaskCost;
            const score = std.math.add(u64, averageCommunicationCost(successor_cost, options), upward[@intCast(edge.successor)]) catch std.math.maxInt(u64);
            if (next == null or score > best) {
                next = edge.successor;
                best = score;
            }
        };
        current = next;
    }
    _ = graph;
}

fn chooseCriticalPathDevice(graph: GraphIR.ProgramIR, pipeline: GraphIR.PipelineIR, costs: []const TaskCost, critical: []const bool, options: Options) ?Device {
    var cpu_total: u64 = 0;
    var gpu_total: u64 = 0;
    var cpu_legal = true;
    var gpu_legal = options.gpu_available;
    for (pipeline.tasks) |task_id| if (critical[@intCast(task_id)]) {
        const task = graph.taskById(task_id);
        const cost = findCost(costs, task_id) orelse return .cpu;
        cpu_legal = cpu_legal and placementAllows(task, .cpu, options);
        gpu_legal = gpu_legal and placementAllows(task, .gpu, options);
        cpu_total +|= cost.cpu_ns;
        gpu_total +|= cost.gpu_ns;
    };
    if (!gpu_legal) return .cpu;
    if (!cpu_legal) return .gpu;
    return if (gpu_total < cpu_total) .gpu else .cpu;
}

fn bestCandidate(pipeline: GraphIR.PipelineIR, task: GraphIR.TaskIR, cost: TaskCost, forced: ?Device, devices: []const Device, finishes: []const u64, cpu_slots: *const std.ArrayList(TimelineSlot), gpu_slots: *const std.ArrayList(TimelineSlot), options: Options) !Candidate {
    var best: ?Candidate = null;
    for ([_]Device{ .cpu, .gpu }) |device| {
        if (forced != null and forced.? != device) continue;
        if (!placementAllows(task, device, options)) continue;
        var ready: u64 = 0;
        var transition: u64 = 0;
        for (pipeline.dependencies) |edge| if (edge.successor == task.id) {
            const predecessor_device = devices[@intCast(edge.predecessor)];
            const edge_transition = if (predecessor_device == device) 0 else transitionCost(cost, predecessor_device, device);
            transition +|= edge_transition;
            ready = @max(ready, std.math.add(u64, finishes[@intCast(edge.predecessor)], edge_transition) catch std.math.maxInt(u64));
        };
        // External inputs begin host-valid; charge the initial GPU transition.
        if (!hasPredecessor(pipeline, task.id) and device == .gpu) {
            const initial = transitionCost(cost, .cpu, .gpu);
            transition +|= initial;
            ready = @max(ready, initial);
        }
        const duration = if (device == .cpu) cost.cpu_ns else cost.gpu_ns;
        const start = earliestSlot(if (device == .cpu) cpu_slots.items else gpu_slots.items, ready, duration);
        var finish = std.math.add(u64, start, duration) catch std.math.maxInt(u64);
        if (!hasSuccessor(pipeline, task.id) and device == .gpu) {
            const readback = cost.final_readback_ns orelse transitionCost(cost, .gpu, .cpu);
            transition +|= readback;
            finish = std.math.add(u64, finish, readback) catch std.math.maxInt(u64);
        }
        const candidate: Candidate = .{ .device = device, .start_ns = start, .finish_ns = finish, .transition_ns = transition };
        if (best == null or candidate.finish_ns < best.?.finish_ns or (candidate.finish_ns == best.?.finish_ns and device == .cpu)) best = candidate;
    }
    return best orelse error.NoLegalDevice;
}

fn placementAllows(task: GraphIR.TaskIR, device: Device, options: Options) bool {
    if (device == .gpu and (!options.gpu_available or !task.gpu_legal)) return false;
    return switch (task.placement) {
        .automatic => true,
        .explicit => |requested| switch (requested) {
            .cpu => device == .cpu,
            .gpu => device == .gpu,
        },
    };
}

fn earliestSlot(slots: []const TimelineSlot, ready: u64, duration: u64) u64 {
    var start = ready;
    for (slots) |slot| {
        if (std.math.add(u64, start, duration) catch std.math.maxInt(u64) <= slot.start_ns) return start;
        if (start < slot.finish_ns) start = slot.finish_ns;
    }
    return start;
}

fn insertSlot(allocator: std.mem.Allocator, slots: *std.ArrayList(TimelineSlot), slot: TimelineSlot) !void {
    var index: usize = 0;
    while (index < slots.items.len and slots.items[index].start_ns <= slot.start_ns) : (index += 1) {}
    try slots.insert(allocator, index, slot);
}

fn predecessorsScheduled(pipeline: GraphIR.PipelineIR, task_id: GraphIR.TaskId, scheduled: []const bool) bool {
    for (pipeline.dependencies) |edge| if (edge.successor == task_id and !scheduled[@intCast(edge.predecessor)]) return false;
    return true;
}
fn hasPredecessor(pipeline: GraphIR.PipelineIR, task_id: GraphIR.TaskId) bool {
    for (pipeline.dependencies) |edge| if (edge.successor == task_id) return true;
    return false;
}
fn hasSuccessor(pipeline: GraphIR.PipelineIR, task_id: GraphIR.TaskId) bool {
    for (pipeline.dependencies) |edge| if (edge.predecessor == task_id) return true;
    return false;
}
fn containsTask(tasks: []const GraphIR.TaskId, task_id: GraphIR.TaskId) bool {
    for (tasks) |value| if (value == task_id) return true;
    return false;
}
fn allPredecessorsIn(pipeline: GraphIR.PipelineIR, task_id: GraphIR.TaskId, tasks: []const GraphIR.TaskId) bool {
    for (pipeline.dependencies) |edge| if (edge.successor == task_id and !containsTask(tasks, edge.predecessor)) return false;
    return true;
}

fn lowerEstimatedCost(cost: TaskCost, previous_device: ?Device, is_final: bool, switch_multiplier: f64, required_gpu_speedup: f64) Device {
    var cpu_cost: f64 = @floatFromInt(cost.cpu_ns);
    var gpu_cost: f64 = @floatFromInt(cost.gpu_ns);
    if (previous_device) |previous| switch (previous) {
        .cpu => gpu_cost += @as(f64, @floatFromInt(transitionCost(cost, .cpu, .gpu))) * switch_multiplier,
        .gpu => cpu_cost += @as(f64, @floatFromInt(transitionCost(cost, .gpu, .cpu))) * switch_multiplier,
    } else gpu_cost += @as(f64, @floatFromInt(transitionCost(cost, .cpu, .gpu))) * switch_multiplier;
    if (is_final) gpu_cost += @as(f64, @floatFromInt(transitionCost(cost, .gpu, .cpu))) * switch_multiplier;
    return if (gpu_cost * required_gpu_speedup < cpu_cost) .gpu else .cpu;
}

fn thresholdDevice(cost: TaskCost, previous_device: ?Device, is_final: bool, fallback_threshold: u64) Device {
    if (!cost.calibrated)
        return if (cost.element_count >= fallback_threshold) .gpu else .cpu;
    const threshold = if (previous_device == .gpu and !is_final)
        cost.resident_gpu_threshold_elements
    else
        cost.cold_gpu_threshold_elements;
    return if (threshold) |value|
        if (cost.element_count >= value) .gpu else .cpu
    else
        .cpu;
}

fn transitionCost(cost: TaskCost, from: Device, to: Device) u64 {
    if (from == to) return 0;
    return switch (from) {
        .cpu => cost.cpu_to_gpu_ns orelse cost.transition_ns,
        .gpu => cost.gpu_to_cpu_ns orelse cost.transition_ns,
    };
}

fn findCost(costs: []const TaskCost, task_id: GraphIR.TaskId) ?TaskCost {
    for (costs) |cost| if (cost.task_id == task_id) return cost;
    return null;
}

const testing = std.testing;

test "scheduler policies produce distinct CPU GPU plans" {
    const task_type = @import("../ast/ast.zig").TypeExpression{ .scalar = .f32 };
    const tasks = [_]GraphIR.TaskIR{
        .{ .id = 0, .name = "small", .placement = .automatic, .inputs = &.{}, .output = null, .operations = &.{} },
        .{ .id = 1, .name = "large", .placement = .automatic, .inputs = &.{}, .output = null, .operations = &.{} },
    };
    const graph = GraphIR.ProgramIR{ .tasks = @constCast(&tasks), .buffers = &.{}, .pipelines = &.{} };
    _ = task_type;
    const pipeline = GraphIR.PipelineIR{ .name = "p", .tasks = &.{ 0, 1 }, .dependencies = &.{} };
    const costs = [_]TaskCost{
        .{ .task_id = 0, .element_count = 100, .cpu_ns = 100, .gpu_ns = 200, .transition_ns = 50 },
        .{ .task_id = 1, .element_count = 1_000_000, .cpu_ns = 1000, .gpu_ns = 200, .transition_ns = 50 },
    };
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const threshold = try schedule(arena.allocator(), graph, pipeline, .threshold, &costs, .{});
    try testing.expectEqual(Device.cpu, threshold.assignments[0].device);
    try testing.expectEqual(Device.gpu, threshold.assignments[1].device);
    const guarded = try schedule(arena.allocator(), graph, pipeline, .guarded_cost, &costs, .{});
    try testing.expectEqual(Device.cpu, guarded.assignments[0].device);
    try testing.expectEqual(Device.gpu, guarded.assignments[1].device);
    const cpu = try schedule(arena.allocator(), graph, pipeline, .cpu_only, &costs, .{});
    try testing.expectEqual(@as(usize, 0), cpu.device_switches);
    try testing.expectEqual(Device.cpu, cpu.assignments[1].device);
}

test "unavailable GPU falls back to CPU without changing research baselines" {
    const tasks = [_]GraphIR.TaskIR{
        .{ .id = 0, .name = "automatic", .placement = .automatic, .inputs = &.{}, .output = null, .operations = &.{} },
        .{ .id = 1, .name = "requested_gpu", .placement = .{ .explicit = .gpu }, .inputs = &.{}, .output = null, .operations = &.{} },
    };
    const graph = GraphIR.ProgramIR{ .tasks = @constCast(&tasks), .buffers = &.{}, .pipelines = &.{} };
    const pipeline = GraphIR.PipelineIR{ .name = "p", .tasks = &.{ 0, 1 }, .dependencies = &.{} };
    const costs = [_]TaskCost{
        .{ .task_id = 0, .element_count = 1_000_000, .cpu_ns = 1000, .gpu_ns = 10, .transition_ns = 10 },
        .{ .task_id = 1, .element_count = 1_000_000, .cpu_ns = 1000, .gpu_ns = 10, .transition_ns = 10 },
    };
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const unavailable = Options{ .gpu_available = false };
    const adaptive = try schedule(arena.allocator(), graph, pipeline, .cost_based, &costs, unavailable);
    try testing.expectEqual(Device.cpu, adaptive.assignments[0].device);
    try testing.expectEqual(Device.cpu, adaptive.assignments[1].device);
    const gpu_baseline = try schedule(arena.allocator(), graph, pipeline, .gpu_only, &costs, unavailable);
    try testing.expectEqual(Device.cpu, gpu_baseline.assignments[0].device);
}

test "locality-aware policy avoids a marginal device switch" {
    const tasks = [_]GraphIR.TaskIR{
        .{ .id = 0, .name = "first", .placement = .automatic, .inputs = &.{}, .output = null, .operations = &.{} },
        .{ .id = 1, .name = "second", .placement = .automatic, .inputs = &.{}, .output = null, .operations = &.{} },
    };
    const graph = GraphIR.ProgramIR{ .tasks = @constCast(&tasks), .buffers = &.{}, .pipelines = &.{} };
    const pipeline = GraphIR.PipelineIR{ .name = "p", .tasks = &.{ 0, 1 }, .dependencies = &.{} };
    const costs = [_]TaskCost{
        .{ .task_id = 0, .element_count = 1000, .cpu_ns = 100, .gpu_ns = 200, .transition_ns = 50 },
        .{ .task_id = 1, .element_count = 1000, .cpu_ns = 105, .gpu_ns = 100, .transition_ns = 10 },
    };
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const plan = try schedule(arena.allocator(), graph, pipeline, .locality_aware, &costs, .{});
    try testing.expectEqual(Device.cpu, plan.assignments[0].device);
    try testing.expectEqual(Device.cpu, plan.assignments[1].device);
}

test "analytical cost estimates expose launch and transition costs" {
    const tasks = [_]GraphIR.TaskIR{.{
        .id = 0,
        .name = "map",
        .placement = .automatic,
        .inputs = @constCast(&[_]GraphIR.BufferId{0}),
        .output = 1,
        .operations = @constCast(&[_]GraphIR.OperationIR{.{
            .kind = .map,
            .opcode = .square,
            .inputs = @constCast(&[_]GraphIR.BufferId{0}),
            .output = 1,
        }}),
    }};
    const graph = GraphIR.ProgramIR{ .tasks = @constCast(&tasks), .buffers = &.{}, .pipelines = &.{} };
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const costs = try estimateCosts(arena.allocator(), graph, 100_000, .{});
    try testing.expect(costs[0].gpu_ns >= 20_000);
    try testing.expect(costs[0].transition_ns > 5_000);
    try testing.expectEqual(@as(u64, 100_000), costs[0].element_count);
}

test "calibrated threshold and directional transitions affect placement" {
    const tasks = [_]GraphIR.TaskIR{
        .{ .id = 0, .name = "first", .placement = .automatic, .inputs = &.{}, .output = null, .operations = &.{} },
        .{ .id = 1, .name = "second", .placement = .automatic, .inputs = &.{}, .output = null, .operations = &.{} },
        .{ .id = 2, .name = "sink", .placement = .{ .explicit = .cpu }, .inputs = &.{}, .output = null, .operations = &.{} },
    };
    const graph = GraphIR.ProgramIR{ .tasks = @constCast(&tasks), .buffers = &.{}, .pipelines = &.{} };
    const pipeline = GraphIR.PipelineIR{ .name = "p", .tasks = &.{ 0, 1, 2 }, .dependencies = &.{} };
    const costs = [_]TaskCost{
        .{
            .task_id = 0,
            .element_count = 100_000,
            .cpu_ns = 200,
            .gpu_ns = 100,
            .calibrated = true,
            .cold_gpu_threshold_elements = 80_000,
            .resident_gpu_threshold_elements = 40_000,
            .cpu_to_gpu_ns = 25,
            .gpu_to_cpu_ns = 75,
        },
        .{
            .task_id = 1,
            .element_count = 50_000,
            .cpu_ns = 200,
            .gpu_ns = 100,
            .calibrated = true,
            .cold_gpu_threshold_elements = 80_000,
            .resident_gpu_threshold_elements = 40_000,
            .cpu_to_gpu_ns = 25,
            .gpu_to_cpu_ns = 75,
        },
        .{
            .task_id = 2,
            .element_count = 1,
            .cpu_ns = 0,
            .gpu_ns = 0,
            .calibrated = true,
            .gpu_to_cpu_ns = 75,
        },
    };
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const plan = try schedule(arena.allocator(), graph, pipeline, .threshold, &costs, .{});
    try testing.expectEqual(Device.gpu, plan.assignments[0].device);
    try testing.expectEqual(Device.gpu, plan.assignments[1].device);
    try testing.expectEqual(@as(u64, 0), plan.assignments[1].estimated_transition_ns);
}

test "analytical cost model counts matrix multiply work as two MNK operations" {
    const inputs = @constCast(&[_]GraphIR.BufferId{ 0, 1 });
    const operations = @constCast(&[_]GraphIR.OperationIR{.{
        .kind = .matmul,
        .opcode = .matmul,
        .inputs = inputs,
        .output = 2,
        .matmul_shape = .{
            .rows = .{ .constant = 4 },
            .inner = .{ .constant = 8 },
            .columns = .{ .constant = 2 },
        },
    }});
    const tasks = [_]GraphIR.TaskIR{.{
        .id = 0,
        .name = "multiply",
        .placement = .automatic,
        .inputs = inputs,
        .output = 2,
        .operations = operations,
    }};
    const graph = GraphIR.ProgramIR{ .tasks = @constCast(&tasks), .buffers = &.{}, .pipelines = &.{} };
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const costs = try estimateCosts(arena.allocator(), graph, 32, .{
        .cpu_ns_per_operation = 1,
        .gpu_ns_per_operation = 1,
        .gpu_launch_ns = 0,
    });
    try testing.expectEqual(@as(u64, 128), costs[0].cpu_ns);
}

test "HEFT uses upward ranks and earliest-finish resource timelines" {
    const tasks = [_]GraphIR.TaskIR{
        .{ .id = 0, .name = "source", .placement = .automatic, .inputs = &.{}, .output = null, .operations = &.{} },
        .{ .id = 1, .name = "left", .placement = .automatic, .inputs = &.{}, .output = null, .operations = &.{} },
        .{ .id = 2, .name = "right", .placement = .automatic, .inputs = &.{}, .output = null, .operations = &.{} },
        .{ .id = 3, .name = "sink", .placement = .automatic, .inputs = &.{}, .output = null, .operations = &.{} },
    };
    const dependencies = [_]GraphIR.Dependency{
        .{ .predecessor = 0, .successor = 1, .buffer = 0 },
        .{ .predecessor = 0, .successor = 2, .buffer = 1 },
        .{ .predecessor = 1, .successor = 3, .buffer = 2 },
        .{ .predecessor = 2, .successor = 3, .buffer = 3 },
    };
    const graph = GraphIR.ProgramIR{ .tasks = @constCast(&tasks), .buffers = &.{}, .pipelines = &.{} };
    const pipeline = GraphIR.PipelineIR{ .name = "fork_join", .tasks = &.{ 0, 1, 2, 3 }, .dependencies = @constCast(&dependencies) };
    const costs = [_]TaskCost{
        .{ .task_id = 0, .element_count = 1, .cpu_ns = 10, .gpu_ns = 100, .transition_ns = 5 },
        .{ .task_id = 1, .element_count = 1, .cpu_ns = 100, .gpu_ns = 10, .transition_ns = 5 },
        .{ .task_id = 2, .element_count = 1, .cpu_ns = 100, .gpu_ns = 10, .transition_ns = 5 },
        .{ .task_id = 3, .element_count = 1, .cpu_ns = 10, .gpu_ns = 100, .transition_ns = 5 },
    };
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const plan = try schedule(arena.allocator(), graph, pipeline, .heft, &costs, .{});
    try testing.expectEqual(Device.cpu, plan.assignments[0].device);
    try testing.expectEqual(Device.gpu, plan.assignments[1].device);
    try testing.expectEqual(Device.gpu, plan.assignments[2].device);
    try testing.expectEqual(Device.cpu, plan.assignments[3].device);
    try testing.expect(plan.assignments[0].priority_rank_ns.? > plan.assignments[3].priority_rank_ns.?);
    try testing.expect(plan.assignments[3].estimated_start_ns.? >= plan.assignments[1].estimated_finish_ns.?);
}

test "CPOP pins a complete critical path to one processor" {
    const tasks = [_]GraphIR.TaskIR{
        .{ .id = 0, .name = "source", .placement = .automatic, .inputs = &.{}, .output = null, .operations = &.{} },
        .{ .id = 1, .name = "critical_work", .placement = .automatic, .inputs = &.{}, .output = null, .operations = &.{} },
        .{ .id = 2, .name = "parallel_work", .placement = .automatic, .inputs = &.{}, .output = null, .operations = &.{} },
        .{ .id = 3, .name = "sink", .placement = .automatic, .inputs = &.{}, .output = null, .operations = &.{} },
    };
    const dependencies = [_]GraphIR.Dependency{
        .{ .predecessor = 0, .successor = 1, .buffer = 0 },
        .{ .predecessor = 0, .successor = 2, .buffer = 1 },
        .{ .predecessor = 1, .successor = 3, .buffer = 2 },
        .{ .predecessor = 2, .successor = 3, .buffer = 3 },
    };
    const graph = GraphIR.ProgramIR{ .tasks = @constCast(&tasks), .buffers = &.{}, .pipelines = &.{} };
    const pipeline = GraphIR.PipelineIR{ .name = "fork_join", .tasks = &.{ 0, 1, 2, 3 }, .dependencies = @constCast(&dependencies) };
    const costs = [_]TaskCost{
        .{ .task_id = 0, .element_count = 1, .cpu_ns = 10, .gpu_ns = 100, .transition_ns = 5 },
        .{ .task_id = 1, .element_count = 1, .cpu_ns = 100, .gpu_ns = 10, .transition_ns = 5 },
        .{ .task_id = 2, .element_count = 1, .cpu_ns = 80, .gpu_ns = 20, .transition_ns = 5 },
        .{ .task_id = 3, .element_count = 1, .cpu_ns = 10, .gpu_ns = 100, .transition_ns = 5 },
    };
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const plan = try schedule(arena.allocator(), graph, pipeline, .cpop, &costs, .{});
    var critical_device: ?Device = null;
    var critical_count: usize = 0;
    for (plan.assignments) |assignment| if (assignment.critical_path) {
        critical_count += 1;
        if (critical_device) |device| try testing.expectEqual(device, assignment.device) else critical_device = assignment.device;
    };
    try testing.expectEqual(@as(usize, 3), critical_count);
    try testing.expectEqual(Device.cpu, critical_device.?);
}

test "analytical costs use resolved rectangular shapes for elements and bytes" {
    const scalar_type = Ast.TypeExpression{ .scalar = .f32 };
    const matrix_type = Ast.TypeExpression{ .matrix = @constCast(&scalar_type) };
    const buffers = [_]GraphIR.BufferIR{
        .{ .id = 0, .name = "a", .type_expr = matrix_type, .shape = .{ .matrix = .{ .rows = .{ .constant = 2 }, .columns = .{ .constant = 3 } } }, .producer = null, .consumers = &.{} },
        .{ .id = 1, .name = "b", .type_expr = matrix_type, .shape = .{ .matrix = .{ .rows = .{ .constant = 3 }, .columns = .{ .constant = 4 } } }, .producer = null, .consumers = &.{} },
        .{ .id = 2, .name = "out", .type_expr = matrix_type, .shape = .{ .matrix = .{ .rows = .{ .constant = 2 }, .columns = .{ .constant = 4 } } }, .producer = 0, .consumers = &.{} },
    };
    const operation = GraphIR.OperationIR{
        .kind = .matmul,
        .opcode = .matmul,
        .inputs = @constCast(&[_]GraphIR.BufferId{ 0, 1 }),
        .output = 2,
        .matmul_shape = .{ .rows = .{ .constant = 2 }, .inner = .{ .constant = 3 }, .columns = .{ .constant = 4 } },
    };
    const tasks = [_]GraphIR.TaskIR{.{
        .id = 0,
        .name = "multiply",
        .placement = .automatic,
        .inputs = operation.inputs,
        .output = 2,
        .operations = @constCast(&[_]GraphIR.OperationIR{operation}),
    }};
    const graph = GraphIR.ProgramIR{ .tasks = @constCast(&tasks), .buffers = @constCast(&buffers), .pipelines = &.{} };
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const costs = try estimateCosts(arena.allocator(), graph, 999, .{
        .transition_fixed_ns = 0,
        .transition_bytes_per_ns = 1,
    });
    try testing.expectEqual(@as(u64, 8), costs[0].element_count);
    try testing.expectEqual(@as(u64, (6 + 12 + 8) * 4), costs[0].transition_ns);
}

test "all scheduling policies cost and place structured kernels" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const Lexer = @import("../lexer/lexer.zig").Lexer;
    const Parser = @import("../parser/parser.zig").Parser;
    const source =
        "task saxpy(x: array<f32>[n], y: array<f32>[n], scale: f32) -> output: array<f32>[n] { " ++
        "parallel for i in 0..n { let scaled: f32 = scale * x[i]; " ++
        "if scaled > 0.0 { output[i] = scaled + y[i]; } else { output[i] = y[i]; } } } " ++
        "task save(value: array<f32>[n]) {} pipeline p { saxpy -> save }";
    const lexer = try Lexer.init(allocator, source);
    const parser = try Parser.init(allocator, lexer);
    const program = try parser.parse();
    var builder = GraphIR.Builder.init(allocator);
    const graph = try builder.lowerProgram(program);
    const costs = try estimateCosts(allocator, graph, 3, .{});
    try testing.expectEqual(@as(u64, 24), costs[0].cpu_ns);
    try testing.expect(costs[0].gpu_ns >= 20_000);

    const policies = [_]Policy{ .cpu_only, .gpu_only, .threshold, .cost_based, .guarded_cost, .locality_aware, .heft, .cpop };
    for (policies) |policy| {
        const plan = try schedule(allocator, graph, graph.pipelines[0], policy, costs, .{});
        try testing.expectEqual(graph.pipelines[0].tasks.len, plan.assignments.len);
        try testing.expectEqual(@as(u64, 3), plan.assignments[0].element_count);
        if (policy == .heft) try testing.expect(plan.assignments[0].priority_rank_ns != null);
        if (policy == .cpop) try testing.expect(plan.assignments[0].critical_path);
    }
}

test "every automatic policy falls back to CPU for Metal-illegal wide kernels" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const Lexer = @import("../lexer/lexer.zig").Lexer;
    const Parser = @import("../parser/parser.zig").Parser;
    const lexer = try Lexer.init(
        allocator,
        "task measure(input: array<f64>[n], offset: f64) -> output: array<f64>[n] @auto { parallel for i in 0..n { output[i] = input[i] + offset; } } " ++
            "task save(value: array<f64>[n]) {} pipeline p { measure -> save }",
    );
    const parser = try Parser.init(allocator, lexer);
    const program = try parser.parse();
    var builder = GraphIR.Builder.init(allocator);
    const graph = try builder.lowerProgram(program);
    try testing.expect(!graph.tasks[0].gpu_legal);

    const costs = try estimateCosts(allocator, graph, 1_000_000, .{
        .cpu_ns_per_operation = 100,
        .gpu_ns_per_operation = 1,
        .gpu_launch_ns = 0,
        .transition_fixed_ns = 0,
    });
    const policies = [_]Policy{ .gpu_only, .threshold, .cost_based, .guarded_cost, .locality_aware, .heft, .cpop };
    for (policies) |policy| {
        const plan = try schedule(allocator, graph, graph.pipelines[0], policy, costs, .{ .gpu_available = true });
        try testing.expectEqual(Device.cpu, plan.assignments[0].device);
    }
}
