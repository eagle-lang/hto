const std = @import("std");
const Ast = @import("../ast/ast.zig");
const GraphIR = @import("tir.zig");

pub const Result = struct {
    program: GraphIR.ProgramIR,
    fused_groups: usize,
    eliminated_intermediate_buffers: usize,
};

pub const Error = error{
    ExpectedSinglePipeline,
    InvalidGraph,
    TooManyTasks,
    OutOfMemory,
};

/// Fuses legal map chains in a linear pipeline. The first implementation keeps
/// the runtime ABI deliberately bounded to two external input buffers; wider
/// expression trees remain unfused instead of silently changing semantics.
pub fn run(allocator: std.mem.Allocator, graph: GraphIR.ProgramIR) Error!Result {
    if (graph.pipelines.len != 1) return Error.ExpectedSinglePipeline;
    const old_pipeline = graph.pipelines[0];
    var tasks = try std.ArrayList(GraphIR.TaskIR).initCapacity(allocator, old_pipeline.tasks.len);
    var fused_groups: usize = 0;
    var eliminated_intermediates: usize = 0;

    var start: usize = 0;
    while (start < old_pipeline.tasks.len) {
        var end = start + 1;
        while (end < old_pipeline.tasks.len and
            try canFuseRange(allocator, graph, old_pipeline.tasks[start .. end + 1]))
        {
            end += 1;
        }
        if (end - start >= 2) {
            const ids = old_pipeline.tasks[start..end];
            try tasks.append(allocator, try buildFusedTask(allocator, graph, ids, @intCast(tasks.items.len)));
            fused_groups += 1;
            eliminated_intermediates += ids.len - 1;
            start = end;
        } else {
            if (tasks.items.len >= std.math.maxInt(GraphIR.TaskId)) return Error.TooManyTasks;
            var task = try cloneTask(allocator, graph.taskById(old_pipeline.tasks[start]));
            task.id = @intCast(tasks.items.len);
            try tasks.append(allocator, task);
            start += 1;
        }
    }

    const compacted = try compactBuffers(allocator, graph, tasks.items);
    const pipeline = try rebuildPipeline(allocator, old_pipeline.name, compacted.tasks);
    return .{
        .program = .{
            .tasks = compacted.tasks,
            .buffers = compacted.buffers,
            .pipelines = try allocator.dupe(GraphIR.PipelineIR, &.{pipeline}),
        },
        .fused_groups = fused_groups,
        .eliminated_intermediate_buffers = eliminated_intermediates,
    };
}

fn cloneTask(allocator: std.mem.Allocator, original: GraphIR.TaskIR) Error!GraphIR.TaskIR {
    var clone = original;
    clone.inputs = try allocator.dupe(GraphIR.BufferId, original.inputs);
    const operations = try allocator.alloc(GraphIR.OperationIR, original.operations.len);
    for (original.operations, operations) |operation, *copy| {
        copy.* = operation;
        copy.inputs = try allocator.dupe(GraphIR.BufferId, operation.inputs);
    }
    clone.operations = operations;
    return clone;
}

fn canFuseRange(
    allocator: std.mem.Allocator,
    graph: GraphIR.ProgramIR,
    task_ids: []const GraphIR.TaskId,
) Error!bool {
    if (task_ids.len < 2) return false;
    const first = graph.taskById(task_ids[0]);
    if (!isFusibleMap(first)) return false;
    for (task_ids[1..], 1..) |task_id, index| {
        const task = graph.taskById(task_id);
        const previous = graph.taskById(task_ids[index - 1]);
        if (!isFusibleMap(task) or !placementsEqual(first.placement, task.placement)) return false;
        const intermediate = previous.output orelse return false;
        if (task.inputs.len == 0 or task.inputs[0] != intermediate) return false;
        const buffer = graph.bufferById(intermediate);
        if (buffer.consumers.len != 1 or buffer.consumers[0] != task_id) return false;
    }
    const external = try collectExternalInputs(allocator, graph, task_ids);
    return external.len != 0 and external.len <= 2;
}

fn isFusibleMap(task: GraphIR.TaskIR) bool {
    if (task.operations.len != 1 or task.output == null) return false;
    const operation = task.operations[0];
    return operation.kind == .map and switch (operation.opcode) {
        .identity, .square, .add, .multiply => true,
        else => false,
    };
}

fn placementsEqual(left: Ast.Placement, right: Ast.Placement) bool {
    return switch (left) {
        .automatic => right == .automatic,
        .explicit => |left_device| switch (right) {
            .explicit => |right_device| left_device == right_device,
            .automatic => false,
        },
    };
}

fn collectExternalInputs(
    allocator: std.mem.Allocator,
    graph: GraphIR.ProgramIR,
    task_ids: []const GraphIR.TaskId,
) Error![]GraphIR.BufferId {
    var external = try std.ArrayList(GraphIR.BufferId).initCapacity(allocator, 2);
    for (task_ids) |task_id| {
        const operation = graph.taskById(task_id).operations[0];
        for (operation.inputs) |buffer_id| {
            if (producerStep(graph, task_ids, buffer_id) != null) continue;
            if (!containsBuffer(external.items, buffer_id)) try external.append(allocator, buffer_id);
        }
    }
    return external.toOwnedSlice(allocator);
}

fn buildFusedTask(
    allocator: std.mem.Allocator,
    graph: GraphIR.ProgramIR,
    task_ids: []const GraphIR.TaskId,
    new_id: GraphIR.TaskId,
) Error!GraphIR.TaskIR {
    const inputs = try collectExternalInputs(allocator, graph, task_ids);
    if (inputs.len == 0 or inputs.len > 2) return Error.InvalidGraph;
    const steps = try allocator.alloc(GraphIR.FusedMapStep, task_ids.len);
    for (task_ids, steps) |task_id, *step| {
        const operation = graph.taskById(task_id).operations[0];
        const sources = try allocator.alloc(GraphIR.FusedValueSource, operation.inputs.len);
        for (operation.inputs, sources) |buffer_id, *source| {
            if (producerStep(graph, task_ids, buffer_id)) |step_index| {
                source.* = .{ .step = @intCast(step_index) };
            } else {
                source.* = .{ .input = @intCast(bufferIndex(inputs, buffer_id) orelse return Error.InvalidGraph) };
            }
        }
        step.* = .{ .opcode = operation.opcode, .sources = sources };
    }
    const first = graph.taskById(task_ids[0]);
    const last = graph.taskById(task_ids[task_ids.len - 1]);
    const name = try std.fmt.allocPrint(allocator, "{s}__{s}__fused", .{ first.name, last.name });
    const output = last.output orelse return Error.InvalidGraph;
    const operation = try allocator.dupe(GraphIR.OperationIR, &.{.{
        .kind = .fused_map,
        .opcode = .fused,
        .inputs = try allocator.dupe(GraphIR.BufferId, inputs),
        .output = output,
        .fused_map = .{ .steps = steps },
    }});
    return .{
        .id = new_id,
        .name = name,
        .placement = first.placement,
        .inputs = inputs,
        .output = output,
        .operations = operation,
    };
}

fn producerStep(graph: GraphIR.ProgramIR, task_ids: []const GraphIR.TaskId, buffer_id: GraphIR.BufferId) ?usize {
    const producer = graph.bufferById(buffer_id).producer orelse return null;
    for (task_ids, 0..) |task_id, index| if (task_id == producer) return index;
    return null;
}

fn containsBuffer(buffers: []const GraphIR.BufferId, target: GraphIR.BufferId) bool {
    return bufferIndex(buffers, target) != null;
}

fn bufferIndex(buffers: []const GraphIR.BufferId, target: GraphIR.BufferId) ?usize {
    for (buffers, 0..) |buffer, index| if (buffer == target) return index;
    return null;
}

const Compacted = struct {
    tasks: []GraphIR.TaskIR,
    buffers: []GraphIR.BufferIR,
};

fn compactBuffers(
    allocator: std.mem.Allocator,
    graph: GraphIR.ProgramIR,
    tasks: []GraphIR.TaskIR,
) Error!Compacted {
    const retained = try allocator.alloc(bool, graph.buffers.len);
    @memset(retained, false);
    for (tasks) |task| {
        for (task.inputs) |buffer| retained[@intCast(buffer)] = true;
        if (task.output) |buffer| retained[@intCast(buffer)] = true;
    }
    const remap = try allocator.alloc(GraphIR.BufferId, graph.buffers.len);
    @memset(remap, std.math.maxInt(GraphIR.BufferId));
    var buffers = try std.ArrayList(GraphIR.BufferIR).initCapacity(allocator, graph.buffers.len);
    for (graph.buffers, retained) |buffer, keep| {
        if (!keep) continue;
        const new_id: GraphIR.BufferId = @intCast(buffers.items.len);
        remap[@intCast(buffer.id)] = new_id;
        var clone = buffer;
        clone.id = new_id;
        clone.producer = null;
        clone.consumers = &.{};
        try buffers.append(allocator, clone);
    }
    for (tasks) |*task| {
        for (task.inputs) |*buffer| buffer.* = remapBuffer(remap, buffer.*) orelse return Error.InvalidGraph;
        if (task.output) |buffer| task.output = remapBuffer(remap, buffer) orelse return Error.InvalidGraph;
        for (task.operations) |*operation| {
            for (operation.inputs) |*buffer| buffer.* = remapBuffer(remap, buffer.*) orelse return Error.InvalidGraph;
            operation.output = remapBuffer(remap, operation.output) orelse return Error.InvalidGraph;
        }
    }

    var consumers = try std.ArrayList(std.ArrayList(GraphIR.TaskId)).initCapacity(allocator, buffers.items.len);
    for (buffers.items) |_| try consumers.append(allocator, try std.ArrayList(GraphIR.TaskId).initCapacity(allocator, 0));
    for (tasks) |task| {
        if (task.output) |output| buffers.items[@intCast(output)].producer = task.id;
        for (task.inputs) |input| {
            var list = &consumers.items[@intCast(input)];
            if (!containsTask(list.items, task.id)) try list.append(allocator, task.id);
        }
    }
    for (buffers.items, consumers.items) |*buffer, *list| buffer.consumers = try list.toOwnedSlice(allocator);
    return .{ .tasks = tasks, .buffers = try buffers.toOwnedSlice(allocator) };
}

fn remapBuffer(remap: []const GraphIR.BufferId, old: GraphIR.BufferId) ?GraphIR.BufferId {
    const mapped = remap[@intCast(old)];
    return if (mapped == std.math.maxInt(GraphIR.BufferId)) null else mapped;
}

fn containsTask(tasks: []const GraphIR.TaskId, target: GraphIR.TaskId) bool {
    for (tasks) |task| if (task == target) return true;
    return false;
}

fn rebuildPipeline(
    allocator: std.mem.Allocator,
    name: []const u8,
    tasks: []const GraphIR.TaskIR,
) Error!GraphIR.PipelineIR {
    const ids = try allocator.alloc(GraphIR.TaskId, tasks.len);
    for (tasks, ids) |task, *id| id.* = task.id;
    var dependencies = try std.ArrayList(GraphIR.Dependency).initCapacity(allocator, if (tasks.len == 0) 0 else tasks.len - 1);
    if (tasks.len >= 2) for (tasks[0 .. tasks.len - 1], tasks[1..]) |predecessor, successor| {
        const output = predecessor.output orelse continue;
        if (!containsBuffer(successor.inputs, output)) continue;
        try dependencies.append(allocator, .{
            .predecessor = predecessor.id,
            .successor = successor.id,
            .buffer = output,
        });
    };
    return .{
        .name = name,
        .tasks = ids,
        .dependencies = try dependencies.toOwnedSlice(allocator),
    };
}

const testing = std.testing;

test "fusion combines a legal map chain and removes its intermediate buffer" {
    const Lexer = @import("../lexer/lexer.zig").Lexer;
    const Parser = @import("../parser/parser.zig").Parser;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const source =
        "task add(a: array<f32>[n], b: array<f32>[n]) -> sum: array<f32>[n] { map add(a,b) -> sum; } " ++
        "task square(sum: array<f32>[n]) -> out: array<f32>[n] { map square(sum) -> out; } " ++
        "task save(out: array<f32>[n]) {} pipeline p { add -> square -> save }";
    const lexer = try Lexer.init(allocator, source);
    const parser = try Parser.init(allocator, lexer);
    const ast = try parser.parse();
    var builder = GraphIR.Builder.init(allocator);
    const graph = try builder.lowerProgram(ast);
    const fused = try run(allocator, graph);
    try testing.expectEqual(@as(usize, 1), fused.fused_groups);
    try testing.expectEqual(@as(usize, 2), fused.program.tasks.len);
    try testing.expectEqual(@as(usize, 3), fused.program.buffers.len);
    const operation = fused.program.tasks[0].operations[0];
    try testing.expectEqual(GraphIR.OperationKind.fused_map, operation.kind);
    try testing.expectEqual(@as(usize, 2), operation.fused_map.?.steps.len);
    try testing.expectEqual(GraphIR.Opcode.add, operation.fused_map.?.steps[0].opcode);
    try testing.expectEqual(GraphIR.Opcode.square, operation.fused_map.?.steps[1].opcode);

    const Cpu = @import("../runtime/cpu.zig");
    const inputs = [_]Cpu.Input{
        try Cpu.parseInputForGraph(allocator, fused.program, "a=1,2,3"),
        try Cpu.parseInputForGraph(allocator, fused.program, "b=4,5,6"),
    };
    var interpreter = Cpu.Interpreter.init(allocator);
    const result = try interpreter.execute(fused.program, &inputs);
    try testing.expectEqualSlices(f32, &.{ 25, 49, 81 }, result.value.f32_array);
    const oracle = try interpreter.execute(graph, &inputs);
    try testing.expectEqualSlices(f32, &.{ 25, 49, 81 }, oracle.value.f32_array);
}

test "fusion leaves chains with incompatible placement unchanged" {
    const Lexer = @import("../lexer/lexer.zig").Lexer;
    const Parser = @import("../parser/parser.zig").Parser;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const source =
        "task first(a: array<f32>[n]) -> x: array<f32>[n] @cpu { map square(a) -> x; } " ++
        "task second(x: array<f32>[n]) -> out: array<f32>[n] @gpu { map square(x) -> out; } " ++
        "task save(out: array<f32>[n]) {} pipeline p { first -> second -> save }";
    const lexer = try Lexer.init(allocator, source);
    const parser = try Parser.init(allocator, lexer);
    const ast = try parser.parse();
    var builder = GraphIR.Builder.init(allocator);
    const graph = try builder.lowerProgram(ast);
    const fused = try run(allocator, graph);
    try testing.expectEqual(@as(usize, 0), fused.fused_groups);
    try testing.expectEqual(@as(usize, 3), fused.program.tasks.len);
}
