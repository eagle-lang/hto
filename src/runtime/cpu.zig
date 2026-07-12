const std = @import("std");
const GraphIR = @import("../ir/tir.zig");

/// Runtime values supported by the first CPU correctness backend. Extending
/// this union alongside typed kernels is preferable to erasing values to bytes.
pub const Value = union(enum) {
    f32_array: []f32,
    f32_scalar: f32,
    i32_array: []i32,
    i32_scalar: i32,
    u32_array: []u32,
    u32_scalar: u32,
};

pub const Input = struct {
    name: []const u8,
    value: Value,
};

pub const Result = struct {
    name: []const u8,
    value: Value,
};

pub const ExecuteError = error{
    ExpectedSinglePipeline,
    DuplicateInput,
    MissingInput,
    UnknownInput,
    InvalidInput,
    UnsupportedType,
    UnsupportedSourceTask,
    MissingValue,
    MismatchedLengths,
    OutOfMemory,
};

/// Executes a pipeline sequentially on the CPU regardless of placement hints.
/// This intentional behavior makes it the reference baseline for scheduler and
/// Metal correctness comparisons.
pub const Interpreter = struct {
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator) Interpreter {
        return .{ .allocator = allocator };
    }

    pub fn execute(self: *Interpreter, graph: GraphIR.ProgramIR, inputs: []const Input) ExecuteError!Result {
        if (graph.pipelines.len != 1) return ExecuteError.ExpectedSinglePipeline;
        const values = try self.allocator.alloc(?Value, graph.buffers.len);
        @memset(values, null);
        const bound = try self.allocator.alloc(bool, graph.buffers.len);
        @memset(bound, false);
        const required = try self.allocator.alloc(bool, graph.buffers.len);
        @memset(required, false);

        const pipeline = graph.pipelines[0];
        for (pipeline.tasks) |task_id| {
            for (graph.taskById(task_id).inputs) |buffer_id| required[@intCast(buffer_id)] = true;
        }

        for (inputs) |input| {
            var matched = false;
            for (graph.buffers) |buffer| {
                if (buffer.producer != null or !required[@intCast(buffer.id)] or
                    !std.mem.eql(u8, buffer.name, input.name)) continue;
                if (bound[@intCast(buffer.id)]) return ExecuteError.DuplicateInput;
                try ensureValueMatchesType(input.value, buffer.type_expr);
                values[@intCast(buffer.id)] = input.value;
                bound[@intCast(buffer.id)] = true;
                matched = true;
            }
            if (!matched) return ExecuteError.UnknownInput;
        }
        for (graph.buffers) |buffer| {
            if (buffer.producer == null and required[@intCast(buffer.id)] and
                !bound[@intCast(buffer.id)]) return ExecuteError.MissingInput;
        }

        for (pipeline.tasks) |task_id| {
            const task = graph.taskById(task_id);
            if (task.operations.len == 0) {
                if (task.output != null) return ExecuteError.UnsupportedSourceTask;
                continue;
            }
            for (task.operations) |operation| try self.executeOperation(operation, values);
        }

        const last_task = graph.taskById(pipeline.tasks[pipeline.tasks.len - 1]);
        const result_buffer = last_task.output orelse if (last_task.inputs.len != 0)
            last_task.inputs[0]
        else
            return ExecuteError.MissingValue;
        return .{
            .name = graph.bufferById(result_buffer).name,
            .value = values[@intCast(result_buffer)] orelse return ExecuteError.MissingValue,
        };
    }

    fn executeOperation(
        self: *Interpreter,
        operation: GraphIR.OperationIR,
        values: []?Value,
    ) ExecuteError!void {
        switch (operation.kind) {
            .map => {
                const first = values[@intCast(operation.inputs[0])] orelse return ExecuteError.MissingValue;
                values[@intCast(operation.output)] = switch (first) {
                    .f32_array => |array| .{ .f32_array = try self.mapF32(operation, values, array) },
                    .i32_array => |array| .{ .i32_array = try self.mapI32(operation, values, array) },
                    .u32_array => |array| .{ .u32_array = try self.mapU32(operation, values, array) },
                    else => return ExecuteError.UnsupportedType,
                };
            },
            .reduce => {
                if (operation.opcode != .sum) return ExecuteError.UnsupportedType;
                const input = values[@intCast(operation.inputs[0])] orelse return ExecuteError.MissingValue;
                values[@intCast(operation.output)] = switch (input) {
                    .f32_array => |array| .{ .f32_scalar = stableSum(array) },
                    .i32_array => |array| .{ .i32_scalar = sumI32(array) },
                    .u32_array => |array| .{ .u32_scalar = sumU32(array) },
                    else => return ExecuteError.UnsupportedType,
                };
            },
        }
    }

    fn mapF32(self: *Interpreter, operation: GraphIR.OperationIR, values: []?Value, first: []const f32) ExecuteError![]f32 {
        const output = try self.allocator.alloc(f32, first.len);
        switch (operation.opcode) {
            .identity => @memcpy(output, first),
            .square => {
                for (first, output) |value, *result| result.* = value * value;
            },
            .add, .multiply => {
                const second = try requireF32Array(values, operation.inputs[1]);
                if (first.len != second.len) return ExecuteError.MismatchedLengths;
                for (first, second, output) |left, right, *result|
                    result.* = if (operation.opcode == .add) left + right else left * right;
            },
            .sum => return ExecuteError.UnsupportedType,
        }
        return output;
    }

    fn mapI32(self: *Interpreter, operation: GraphIR.OperationIR, values: []?Value, first: []const i32) ExecuteError![]i32 {
        const output = try self.allocator.alloc(i32, first.len);
        switch (operation.opcode) {
            .identity => @memcpy(output, first),
            .square => {
                for (first, output) |value, *result| result.* = value *% value;
            },
            .add, .multiply => {
                const second = try requireI32Array(values, operation.inputs[1]);
                if (first.len != second.len) return ExecuteError.MismatchedLengths;
                for (first, second, output) |left, right, *result|
                    result.* = if (operation.opcode == .add) left +% right else left *% right;
            },
            .sum => return ExecuteError.UnsupportedType,
        }
        return output;
    }

    fn mapU32(self: *Interpreter, operation: GraphIR.OperationIR, values: []?Value, first: []const u32) ExecuteError![]u32 {
        const output = try self.allocator.alloc(u32, first.len);
        switch (operation.opcode) {
            .identity => @memcpy(output, first),
            .square => {
                for (first, output) |value, *result| result.* = value *% value;
            },
            .add, .multiply => {
                const second = try requireU32Array(values, operation.inputs[1]);
                if (first.len != second.len) return ExecuteError.MismatchedLengths;
                for (first, second, output) |left, right, *result|
                    result.* = if (operation.opcode == .add) left +% right else left *% right;
            },
            .sum => return ExecuteError.UnsupportedType,
        }
        return output;
    }
};

fn stableSum(input: []const f32) f32 {
    var total: f64 = 0;
    for (input) |value| total += @as(f64, value);
    return @floatCast(total);
}

fn sumI32(input: []const i32) i32 {
    var total: i64 = 0;
    for (input) |value| total +%= @as(i64, value);
    return @truncate(total);
}

fn sumU32(input: []const u32) u32 {
    var total: u64 = 0;
    for (input) |value| total +%= @as(u64, value);
    return @truncate(total);
}

fn containerScalar(type_expr: @import("../ast/ast.zig").TypeExpression) ?@import("../ast/ast.zig").ScalarType {
    return switch (type_expr) {
        .scalar => |scalar| scalar,
        .array => |child| switch (child.*) {
            .scalar => |scalar| scalar,
            else => null,
        },
        .matrix => |child| switch (child.*) {
            .scalar => |scalar| scalar,
            else => null,
        },
    };
}

fn validateElementCount(shape: @import("../ast/ast.zig").Shape, actual: usize) ExecuteError!void {
    const expected: ?u64 = switch (shape) {
        .scalar => 1,
        .array => |dimension| switch (dimension) {
            .constant => |value| value,
            .symbolic => null,
        },
        .matrix => |matrix| matrix_size: {
            const rows = switch (matrix.rows) {
                .constant => |value| value,
                .symbolic => break :matrix_size null,
            };
            const columns = switch (matrix.columns) {
                .constant => |value| value,
                .symbolic => break :matrix_size null,
            };
            break :matrix_size std.math.mul(u64, rows, columns) catch return ExecuteError.InvalidInput;
        },
        .dynamic_array, .dynamic_matrix => null,
    };
    if (actual == 0 or (expected != null and expected.? != actual)) return ExecuteError.InvalidInput;
}

pub fn parseInput(allocator: std.mem.Allocator, assignment: []const u8) ExecuteError!Input {
    return parseInputTyped(allocator, assignment, .f32, .dynamic_array);
}

pub fn parseInputForGraph(
    allocator: std.mem.Allocator,
    graph: GraphIR.ProgramIR,
    assignment: []const u8,
) ExecuteError!Input {
    const equals = std.mem.indexOfScalar(u8, assignment, '=') orelse return ExecuteError.InvalidInput;
    if (equals == 0 or equals + 1 >= assignment.len) return ExecuteError.InvalidInput;
    const name = assignment[0..equals];
    for (graph.buffers) |buffer| {
        if (buffer.producer != null or !std.mem.eql(u8, buffer.name, name)) continue;
        const scalar = containerScalar(buffer.type_expr) orelse return ExecuteError.UnsupportedType;
        return parseInputTyped(allocator, assignment, scalar, buffer.shape);
    }
    return ExecuteError.UnknownInput;
}

fn parseInputTyped(
    allocator: std.mem.Allocator,
    assignment: []const u8,
    scalar: @import("../ast/ast.zig").ScalarType,
    shape: @import("../ast/ast.zig").Shape,
) ExecuteError!Input {
    const equals = std.mem.indexOfScalar(u8, assignment, '=') orelse return ExecuteError.InvalidInput;
    const name = assignment[0..equals];
    var items = std.mem.splitScalar(u8, assignment[equals + 1 ..], ',');
    const value: Value = switch (scalar) {
        .f32 => value: {
            var values = try std.ArrayList(f32).initCapacity(allocator, 0);
            while (items.next()) |item| try values.append(
                allocator,
                std.fmt.parseFloat(f32, item) catch return ExecuteError.InvalidInput,
            );
            const slice = try values.toOwnedSlice(allocator);
            try validateElementCount(shape, slice.len);
            break :value if (shape == .scalar) .{ .f32_scalar = slice[0] } else .{ .f32_array = slice };
        },
        .i32 => value: {
            var values = try std.ArrayList(i32).initCapacity(allocator, 0);
            while (items.next()) |item| try values.append(
                allocator,
                std.fmt.parseInt(i32, item, 10) catch return ExecuteError.InvalidInput,
            );
            const slice = try values.toOwnedSlice(allocator);
            try validateElementCount(shape, slice.len);
            break :value if (shape == .scalar) .{ .i32_scalar = slice[0] } else .{ .i32_array = slice };
        },
        .u32 => value: {
            var values = try std.ArrayList(u32).initCapacity(allocator, 0);
            while (items.next()) |item| try values.append(
                allocator,
                std.fmt.parseUnsigned(u32, item, 10) catch return ExecuteError.InvalidInput,
            );
            const slice = try values.toOwnedSlice(allocator);
            try validateElementCount(shape, slice.len);
            break :value if (shape == .scalar) .{ .u32_scalar = slice[0] } else .{ .u32_array = slice };
        },
        else => return ExecuteError.UnsupportedType,
    };
    return .{ .name = name, .value = value };
}

pub fn writeResult(result: Result, writer: *std.Io.Writer) std.Io.Writer.Error!void {
    try writer.print("Result {s}: ", .{result.name});
    switch (result.value) {
        .f32_scalar => |value| try writer.print("{d}\n", .{value}),
        .i32_scalar => |value| try writer.print("{d}\n", .{value}),
        .u32_scalar => |value| try writer.print("{d}\n", .{value}),
        .f32_array => |values| {
            try writer.writeAll("[");
            for (values, 0..) |value, index| {
                if (index != 0) try writer.writeAll(", ");
                try writer.print("{d}", .{value});
            }
            try writer.writeAll("]\n");
        },
        .i32_array => |values| try writeArray(i32, values, writer),
        .u32_array => |values| try writeArray(u32, values, writer),
    }
}

fn writeArray(comptime T: type, values: []const T, writer: *std.Io.Writer) std.Io.Writer.Error!void {
    try writer.writeAll("[");
    for (values, 0..) |value, index| {
        if (index != 0) try writer.writeAll(", ");
        try writer.print("{d}", .{value});
    }
    try writer.writeAll("]\n");
}

fn requireF32Array(values: []?Value, id: GraphIR.BufferId) ExecuteError![]const f32 {
    const value = values[@intCast(id)] orelse return ExecuteError.MissingValue;
    return switch (value) {
        .f32_array => |array| array,
        else => ExecuteError.UnsupportedType,
    };
}

fn requireI32Array(values: []?Value, id: GraphIR.BufferId) ExecuteError![]const i32 {
    const value = values[@intCast(id)] orelse return ExecuteError.MissingValue;
    return switch (value) {
        .i32_array => |array| array,
        else => ExecuteError.UnsupportedType,
    };
}

fn requireU32Array(values: []?Value, id: GraphIR.BufferId) ExecuteError![]const u32 {
    const value = values[@intCast(id)] orelse return ExecuteError.MissingValue;
    return switch (value) {
        .u32_array => |array| array,
        else => ExecuteError.UnsupportedType,
    };
}

fn ensureValueMatchesType(value: Value, type_expr: @import("../ast/ast.zig").TypeExpression) ExecuteError!void {
    const expected = containerScalar(type_expr) orelse return ExecuteError.UnsupportedType;
    const matches = switch (value) {
        .f32_array => expected == .f32 and type_expr != .scalar,
        .f32_scalar => expected == .f32 and type_expr == .scalar,
        .i32_array => expected == .i32 and type_expr != .scalar,
        .i32_scalar => expected == .i32 and type_expr == .scalar,
        .u32_array => expected == .u32 and type_expr != .scalar,
        .u32_scalar => expected == .u32 and type_expr == .scalar,
    };
    if (!matches) return ExecuteError.UnsupportedType;
}

const testing = std.testing;

test "CPU backend parses inputs and formats arrays" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const input = try parseInput(arena.allocator(), "a=1,2.5,-3");
    try testing.expectEqualStrings("a", input.name);
    try testing.expectEqualSlices(f32, &.{ 1, 2.5, -3 }, input.value.f32_array);
}

test "CPU backend executes vector addition end to end" {
    const Lexer = @import("../lexer/lexer.zig").Lexer;
    const Parser = @import("../parser/parser.zig").Parser;

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const source =
        "task add(a: array<f32>, b: array<f32>) -> out: array<f32> { map add(a, b) -> out; } " ++
        "task save(value: array<f32>) {} pipeline p { add -> save }";
    const lexer = try Lexer.init(allocator, source);
    const parser = try Parser.init(allocator, lexer);
    const program = try parser.parse();
    var builder = GraphIR.Builder.init(allocator);
    const graph = try builder.lowerProgram(program);
    const inputs = [_]Input{
        try parseInput(allocator, "a=1,2,3"),
        try parseInput(allocator, "b=4,5,6"),
    };
    var interpreter = Interpreter.init(allocator);
    const result = try interpreter.execute(graph, &inputs);
    try testing.expectEqualSlices(f32, &.{ 5, 7, 9 }, result.value.f32_array);
}

test "CPU reduction oracle accumulates long f32 inputs in f64" {
    const values = try testing.allocator.alloc(f32, 1024 * 1024);
    defer testing.allocator.free(values);
    for (values, 0..) |*value, index| {
        const input: f32 = @floatFromInt(index % 1024);
        value.* = (input / 1024.0) * (input / 1024.0);
    }
    try testing.expectApproxEqAbs(@as(f32, 349_013.5), stableSum(values), 0.001);
}

test "CPU backend preserves typed i32 shapes and wrapping arithmetic" {
    const Lexer = @import("../lexer/lexer.zig").Lexer;
    const Parser = @import("../parser/parser.zig").Parser;

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const source =
        "task add(a: array<i32>[n], b: array<i32>[n]) -> out: array<i32>[n] { map add(a, b) -> out; } " ++
        "task save(value: array<i32>[n]) {} pipeline p { add -> save }";
    const lexer = try Lexer.init(allocator, source);
    const parser = try Parser.init(allocator, lexer);
    const program = try parser.parse();
    var builder = GraphIR.Builder.init(allocator);
    const graph = try builder.lowerProgram(program);
    const inputs = [_]Input{
        try parseInputForGraph(allocator, graph, "a=2147483647,2,-4"),
        try parseInputForGraph(allocator, graph, "b=1,3,-8"),
    };
    var interpreter = Interpreter.init(allocator);
    const result = try interpreter.execute(graph, &inputs);
    try testing.expectEqualSlices(i32, &.{ -2147483648, 5, -12 }, result.value.i32_array);
}
