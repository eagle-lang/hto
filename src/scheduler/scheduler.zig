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
    transition_ns: u64,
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
        var operation_weight: u64 = 0;
        for (task.operations) |operation| operation_weight += switch (operation.opcode) {
            .identity => 1,
            .square, .add, .multiply => 2,
            .sum => 1,
        };
        const operations = element_count *| operation_weight;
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

    for (pipeline.tasks) |task_id| {
        const task = graph.taskById(task_id);
        const cost = findCost(costs, task_id) orelse return error.MissingTaskCost;
        const device = chooseDevice(task.placement, policy, cost, previous_device, options);
        const transition = if (previous_device != null and previous_device.? != device)
            cost.transition_ns
        else
            0;
        if (transition != 0) device_switches += 1;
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
        .threshold => if (cost.element_count >= options.gpu_threshold_elements) .gpu else .cpu,
        .cost_based => lowerEstimatedCost(cost, previous_device, 1.0),
        .locality_aware => lowerEstimatedCost(cost, previous_device, options.locality_switch_multiplier),
        .cpu_only, .gpu_only => unreachable,
    };
}

fn lowerEstimatedCost(cost: TaskCost, previous_device: ?Device, switch_multiplier: f64) Device {
    var cpu_cost: f64 = @floatFromInt(cost.cpu_ns);
    var gpu_cost: f64 = @floatFromInt(cost.gpu_ns);
    if (previous_device) |previous| switch (previous) {
        .cpu => gpu_cost += @as(f64, @floatFromInt(cost.transition_ns)) * switch_multiplier,
        .gpu => cpu_cost += @as(f64, @floatFromInt(cost.transition_ns)) * switch_multiplier,
    };
    return if (gpu_cost < cpu_cost) .gpu else .cpu;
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
