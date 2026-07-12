const std = @import("std");
const GraphIR = @import("../ir/tir.zig");

/// Runtime values supported by the first CPU correctness backend. Extending
/// this union alongside typed kernels is preferable to erasing values to bytes.
pub const Value = union(enum) {
    f32_array: []f32,
    f32_scalar: f32,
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
                const first = try requireArray(values, operation.inputs[0]);
                const output = try self.allocator.alloc(f32, first.len);
                switch (operation.opcode) {
                    .identity => @memcpy(output, first),
                    .square => for (first, output) |value, *result| {
                        result.* = value * value;
                    },
                    .add, .multiply => {
                        const second = try requireArray(values, operation.inputs[1]);
                        if (first.len != second.len) return ExecuteError.MismatchedLengths;
                        for (first, second, output) |left, right, *result| {
                            result.* = if (operation.opcode == .add) left + right else left * right;
                        }
                    },
                    .sum => return ExecuteError.UnsupportedType,
                }
                values[@intCast(operation.output)] = .{ .f32_array = output };
            },
            .reduce => {
                if (operation.opcode != .sum) return ExecuteError.UnsupportedType;
                const input = try requireArray(values, operation.inputs[0]);
                // The language defines f32 sum with an f64 accumulator. This
                // avoids making a long, left-to-right f32 sum the numerical
                // oracle for the parallel GPU tree reduction.
                values[@intCast(operation.output)] = .{ .f32_scalar = stableSum(input) };
            },
        }
    }
};

fn stableSum(input: []const f32) f32 {
    var total: f64 = 0;
    for (input) |value| total += @as(f64, value);
    return @floatCast(total);
}

pub fn parseInput(allocator: std.mem.Allocator, assignment: []const u8) ExecuteError!Input {
    const equals = std.mem.indexOfScalar(u8, assignment, '=') orelse return ExecuteError.InvalidInput;
    if (equals == 0 or equals + 1 >= assignment.len) return ExecuteError.InvalidInput;
    const name = assignment[0..equals];
    var items = std.mem.splitScalar(u8, assignment[equals + 1 ..], ',');
    var values = try std.ArrayList(f32).initCapacity(allocator, 0);
    while (items.next()) |item| {
        if (item.len == 0) return ExecuteError.InvalidInput;
        try values.append(allocator, std.fmt.parseFloat(f32, item) catch return ExecuteError.InvalidInput);
    }
    return .{ .name = name, .value = .{ .f32_array = try values.toOwnedSlice(allocator) } };
}

pub fn writeResult(result: Result, writer: *std.Io.Writer) std.Io.Writer.Error!void {
    try writer.print("Result {s}: ", .{result.name});
    switch (result.value) {
        .f32_scalar => |value| try writer.print("{d}\n", .{value}),
        .f32_array => |values| {
            try writer.writeAll("[");
            for (values, 0..) |value, index| {
                if (index != 0) try writer.writeAll(", ");
                try writer.print("{d}", .{value});
            }
            try writer.writeAll("]\n");
        },
    }
}

fn requireArray(values: []?Value, id: GraphIR.BufferId) ExecuteError![]const f32 {
    const value = values[@intCast(id)] orelse return ExecuteError.MissingValue;
    return switch (value) {
        .f32_array => |array| array,
        .f32_scalar => ExecuteError.UnsupportedType,
    };
}

fn ensureValueMatchesType(value: Value, type_expr: @import("../ast/ast.zig").TypeExpression) ExecuteError!void {
    switch (value) {
        .f32_array => switch (type_expr) {
            .array => |child| switch (child.*) {
                .scalar => |scalar| if (scalar != .f32) return ExecuteError.UnsupportedType,
                else => return ExecuteError.UnsupportedType,
            },
            else => return ExecuteError.UnsupportedType,
        },
        .f32_scalar => switch (type_expr) {
            .scalar => |scalar| if (scalar != .f32) return ExecuteError.UnsupportedType,
            else => return ExecuteError.UnsupportedType,
        },
    }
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
        "task add(a: array<f32>, b: array<f32>) -> out: array<f32> { map(a, b) using add -> out; } " ++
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
