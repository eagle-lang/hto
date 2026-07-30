const std = @import("std");
const Ast = @import("../ast/ast.zig");
const GraphIR = @import("tir.zig");

pub const Binding = struct {
    name: []const u8,
    value: u64,
};

pub const PreparedArguments = struct {
    bindings: []const Binding,
    values: []const []const u8,
};

pub const Error = error{
    InvalidDimensionBinding,
    DuplicateDimensionBinding,
    UnknownDimension,
    DimensionValueConflict,
    OutOfMemory,
};

/// Separates runtime shape metadata from ordinary `buffer=values` arguments.
/// A binding uses `--dim=name=value`, for example `--dim=rows=1080`.
pub fn prepareArguments(
    allocator: std.mem.Allocator,
    arguments: []const []const u8,
) Error!PreparedArguments {
    var bindings = try std.ArrayList(Binding).initCapacity(allocator, 0);
    var values = try std.ArrayList([]const u8).initCapacity(allocator, 0);
    for (arguments) |argument| {
        if (!std.mem.startsWith(u8, argument, "--dim=")) {
            try values.append(allocator, argument);
            continue;
        }
        const assignment = argument["--dim=".len..];
        const separator = std.mem.indexOfScalar(u8, assignment, '=') orelse
            return Error.InvalidDimensionBinding;
        const name = assignment[0..separator];
        const text = assignment[separator + 1 ..];
        if (name.len == 0 or text.len == 0 or !validIdentifier(name))
            return Error.InvalidDimensionBinding;
        const value = std.fmt.parseInt(u64, text, 10) catch
            return Error.InvalidDimensionBinding;
        if (value == 0) return Error.InvalidDimensionBinding;
        for (bindings.items) |binding| {
            if (!std.mem.eql(u8, binding.name, name)) continue;
            if (binding.value != value) return Error.DimensionValueConflict;
            return Error.DuplicateDimensionBinding;
        }
        try bindings.append(allocator, .{ .name = name, .value = value });
    }
    return .{
        .bindings = try bindings.toOwnedSlice(allocator),
        .values = try values.toOwnedSlice(allocator),
    };
}

/// Resolves symbols in-place in the arena-owned Graph IR. Replacing symbolic
/// dimensions with constants lets all existing backends share one validated
/// execution contract without adding target-specific shape logic.
pub fn bindProgram(allocator: std.mem.Allocator, graph: *GraphIR.ProgramIR, bindings: []const Binding) Error!void {
    for (bindings) |binding| {
        var matched = false;
        for (graph.buffers) |*buffer| bindShape(&buffer.shape, binding, &matched);
        for (graph.tasks) |*task| for (task.operations) |*operation| {
            if (operation.matmul_shape) |*shape| {
                bindDimension(&shape.rows, binding, &matched);
                bindDimension(&shape.inner, binding, &matched);
                bindDimension(&shape.columns, binding, &matched);
            }
            if (operation.stencil_shape) |*shape| {
                bindDimension(&shape.rows, binding, &matched);
                bindDimension(&shape.columns, binding, &matched);
            }
        };
        for (graph.tasks) |*task| if (task.structured_body) |*body|
            try bindBlock(allocator, body, binding, false);
        if (!matched) return Error.UnknownDimension;
    }
}

fn bindBlock(
    allocator: std.mem.Allocator,
    block: *Ast.Block,
    binding: Binding,
    shadowed: bool,
) Error!void {
    for (block.statements) |statement| switch (statement.*) {
        .variable => |*variable| try bindExpression(allocator, variable.initializer, binding, shadowed),
        .assignment => |*assignment| {
            try bindExpression(allocator, assignment.target, binding, shadowed);
            try bindExpression(allocator, assignment.value, binding, shadowed);
        },
        .conditional => |*conditional| {
            try bindExpression(allocator, conditional.condition, binding, shadowed);
            try bindBlock(allocator, &conditional.then_block, binding, shadowed);
            if (conditional.else_block) |*alternative| try bindBlock(allocator, alternative, binding, shadowed);
        },
        .loop => |*loop| {
            try bindExpression(allocator, loop.start, binding, shadowed);
            try bindExpression(allocator, loop.end, binding, shadowed);
            const loop_shadows_binding = shadowed or std.mem.eql(u8, loop.index.name, binding.name);
            try bindBlock(allocator, &loop.body, binding, loop_shadows_binding);
        },
        .return_value => |expression| if (expression) |value| try bindExpression(allocator, value, binding, shadowed),
        .expression => |expression| try bindExpression(allocator, expression, binding, shadowed),
    };
}

fn bindExpression(
    allocator: std.mem.Allocator,
    expression: *Ast.Expression,
    binding: Binding,
    shadowed: bool,
) Error!void {
    switch (expression.*) {
        .name => |name| if (!shadowed and std.mem.eql(u8, name.name, binding.name)) {
            expression.* = .{ .integer = .{
                .value = try std.fmt.allocPrint(allocator, "{d}", .{binding.value}),
                .span = name.span,
            } };
        },
        .index => |index| {
            try bindExpression(allocator, index.base, binding, shadowed);
            for (index.indices) |value| try bindExpression(allocator, value, binding, shadowed);
        },
        .unary => |unary| try bindExpression(allocator, unary.operand, binding, shadowed),
        .binary => |binary| {
            try bindExpression(allocator, binary.left, binding, shadowed);
            try bindExpression(allocator, binary.right, binding, shadowed);
        },
        .call => |call| for (call.arguments) |argument| try bindExpression(allocator, argument, binding, shadowed),
        .integer, .floating, .boolean => {},
    }
}

/// Makes a mutable Graph IR snapshot for experiments that bind the same source
/// to several independent shape configurations in one process.
pub fn cloneProgram(allocator: std.mem.Allocator, source: GraphIR.ProgramIR) Error!GraphIR.ProgramIR {
    const buffers = try allocator.dupe(GraphIR.BufferIR, source.buffers);
    const tasks = try allocator.dupe(GraphIR.TaskIR, source.tasks);
    for (tasks) |*task| task.operations = try allocator.dupe(GraphIR.OperationIR, task.operations);
    return .{
        .tasks = tasks,
        .buffers = buffers,
        .pipelines = source.pipelines,
    };
}

fn bindShape(shape: *Ast.Shape, binding: Binding, matched: *bool) void {
    switch (shape.*) {
        .array => |*dimension| bindDimension(dimension, binding, matched),
        .matrix => |*matrix| {
            bindDimension(&matrix.rows, binding, matched);
            bindDimension(&matrix.columns, binding, matched);
        },
        .scalar, .dynamic_array, .dynamic_matrix => {},
    }
}

fn bindDimension(dimension: *Ast.Dimension, binding: Binding, matched: *bool) void {
    switch (dimension.*) {
        .constant => {},
        .symbolic => |name| if (std.mem.eql(u8, name, binding.name)) {
            dimension.* = .{ .constant = binding.value };
            matched.* = true;
        },
    }
}

fn validIdentifier(value: []const u8) bool {
    if (value.len == 0 or !(std.ascii.isAlphabetic(value[0]) or value[0] == '_')) return false;
    for (value[1..]) |character| if (!(std.ascii.isAlphanumeric(character) or character == '_')) return false;
    return true;
}

const testing = std.testing;

test "runtime dimension arguments are separated from buffer values" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const prepared = try prepareArguments(arena.allocator(), &.{
        "--dim=m=2",
        "a=1,2,3,4,5,6",
        "--dim=k=3",
    });
    try testing.expectEqual(@as(usize, 2), prepared.bindings.len);
    try testing.expectEqualStrings("m", prepared.bindings[0].name);
    try testing.expectEqual(@as(u64, 2), prepared.bindings[0].value);
    try testing.expectEqualStrings("a=1,2,3,4,5,6", prepared.values[0]);
}

test "runtime dimension arguments reject invalid and conflicting bindings" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    try testing.expectError(Error.InvalidDimensionBinding, prepareArguments(allocator, &.{"--dim=m=0"}));
    try testing.expectError(Error.InvalidDimensionBinding, prepareArguments(allocator, &.{"--dim=2m=4"}));
    try testing.expectError(Error.DuplicateDimensionBinding, prepareArguments(allocator, &.{ "--dim=m=2", "--dim=m=2" }));
    try testing.expectError(Error.DimensionValueConflict, prepareArguments(allocator, &.{ "--dim=m=2", "--dim=m=3" }));
}
