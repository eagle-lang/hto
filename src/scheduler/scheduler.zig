const std = @import("std");
const Ast = @import("../ast/ast.zig");
const GraphIR = @import("../ir/tir.zig");

pub const Device = enum { cpu, gpu };

pub const Policy = enum {
    cpu_only,
    gpu_only,
    threshold,
    cost_based,
    locality_aware,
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
    estimated_execution_ns: u64,
    estimated_transition_ns: u64,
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
        const bytes = element_count *| 4 *| @as(u64, @intCast(task.inputs.len + @intFromBool(task.output != null)));
        cost.* = .{
            .task_id = task.id,
            .element_count = element_count,
            .cpu_ns = estimateNanoseconds(@as(f64, @floatFromInt(operations)) * model.cpu_ns_per_operation),
            .gpu_ns = if (task.operations.len == 0) 0 else estimateNanoseconds(
                model.gpu_launch_ns + @as(f64, @floatFromInt(operations)) * model.gpu_ns_per_operation,
            ),
            .transition_ns = estimateNanoseconds(
                model.transition_fixed_ns + @as(f64, @floatFromInt(bytes)) / model.transition_bytes_per_ns,
            ),
        };
    }
    return costs;
}

pub fn operationWorkUnits(operation: GraphIR.OperationIR, element_count: u64) u64 {
    return switch (operation.opcode) {
        .identity, .sum => element_count,
        .square, .add, .multiply => element_count *| 2,
        .matmul => estimateMatmulOperations(operation, element_count),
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
    var assignments = try std.ArrayList(Assignment).initCapacity(allocator, pipeline.tasks.len);
    var previous_device: ?Device = null;
    var estimated_total_ns: u64 = 0;
    var device_switches: usize = 0;

    for (pipeline.tasks, 0..) |task_id, task_index| {
        const task = graph.taskById(task_id);
        const cost = findCost(costs, task_id) orelse return error.MissingTaskCost;
        const is_final = task_index + 1 == pipeline.tasks.len;
        const device = chooseDevice(task.placement, policy, cost, previous_device, is_final, options);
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
    placement: Ast.Placement,
    policy: Policy,
    cost: TaskCost,
    previous_device: ?Device,
    is_final: bool,
    options: Options,
) Device {
    if (policy == .cpu_only) return .cpu;
    if (policy == .gpu_only) return if (options.gpu_available) .gpu else .cpu;

    switch (placement) {
        .explicit => |device| switch (device) {
            .cpu => return .cpu,
            .gpu => return if (options.gpu_available) .gpu else .cpu,
        },
        .automatic => {},
    }
    if (!options.gpu_available) return .cpu;

    return switch (policy) {
        .threshold => thresholdDevice(cost, previous_device, is_final, options.gpu_threshold_elements),
        .cost_based => lowerEstimatedCost(cost, previous_device, is_final, 1.0),
        .locality_aware => lowerEstimatedCost(cost, previous_device, is_final, options.locality_switch_multiplier),
        .cpu_only, .gpu_only => unreachable,
    };
}

fn lowerEstimatedCost(cost: TaskCost, previous_device: ?Device, is_final: bool, switch_multiplier: f64) Device {
    var cpu_cost: f64 = @floatFromInt(cost.cpu_ns);
    var gpu_cost: f64 = @floatFromInt(cost.gpu_ns);
    if (previous_device) |previous| switch (previous) {
        .cpu => gpu_cost += @as(f64, @floatFromInt(transitionCost(cost, .cpu, .gpu))) * switch_multiplier,
        .gpu => cpu_cost += @as(f64, @floatFromInt(transitionCost(cost, .gpu, .cpu))) * switch_multiplier,
    } else gpu_cost += @as(f64, @floatFromInt(transitionCost(cost, .cpu, .gpu))) * switch_multiplier;
    if (is_final) gpu_cost += @as(f64, @floatFromInt(transitionCost(cost, .gpu, .cpu))) * switch_multiplier;
    return if (gpu_cost < cpu_cost) .gpu else .cpu;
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
    const cpu = try schedule(arena.allocator(), graph, pipeline, .cpu_only, &costs, .{});
    try testing.expectEqual(@as(usize, 0), cpu.device_switches);
    try testing.expectEqual(Device.cpu, cpu.assignments[1].device);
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
