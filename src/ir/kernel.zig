const std = @import("std");
const Ast = @import("../ast/ast.zig");
const GraphIR = @import("tir.zig");

pub const Type = enum {
    f32_array,
    f32_scalar,
};

pub const Parameter = struct {
    name: []const u8,
    type: Type,
};

/// Kernel IR removes pipeline scheduling details while retaining the portable
/// computation required by both LLVM and Metal backends.
pub const Kernel = struct {
    name: []const u8,
    kind: GraphIR.OperationKind,
    opcode: GraphIR.Opcode,
    inputs: []const Parameter,
    output: Parameter,
};

pub const Program = struct {
    kernels: []const Kernel,
};

pub const LowerError = error{ UnsupportedType, InvalidOperation, OutOfMemory };

pub fn lower(allocator: std.mem.Allocator, graph: GraphIR.ProgramIR) LowerError!Program {
    var kernels = try std.ArrayList(Kernel).initCapacity(allocator, 0);
    for (graph.tasks) |task| {
        for (task.operations) |operation| {
            var inputs = try std.ArrayList(Parameter).initCapacity(allocator, operation.inputs.len);
            for (operation.inputs) |buffer_id| {
                const buffer = graph.bufferById(buffer_id);
                try inputs.append(allocator, .{
                    .name = buffer.name,
                    .type = try lowerType(buffer.type_expr),
                });
            }
            const output_buffer = graph.bufferById(operation.output);
            try kernels.append(allocator, .{
                .name = task.name,
                .kind = operation.kind,
                .opcode = operation.opcode,
                .inputs = try inputs.toOwnedSlice(allocator),
                .output = .{
                    .name = output_buffer.name,
                    .type = try lowerType(output_buffer.type_expr),
                },
            });
        }
    }
    return .{ .kernels = try kernels.toOwnedSlice(allocator) };
}

fn lowerType(type_expr: Ast.TypeExpression) LowerError!Type {
    return switch (type_expr) {
        .array => |child| switch (child.*) {
            .scalar => |scalar| if (scalar == .f32) .f32_array else LowerError.UnsupportedType,
            else => LowerError.UnsupportedType,
        },
        .scalar => |scalar| if (scalar == .f32) .f32_scalar else LowerError.UnsupportedType,
        .matrix => LowerError.UnsupportedType,
    };
}

const testing = std.testing;

test "Kernel IR lowers executable Graph IR tasks" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const Lexer = @import("../lexer/lexer.zig").Lexer;
    const Parser = @import("../parser/parser.zig").Parser;
    const source = "task add(a: array<f32>, b: array<f32>) -> out: array<f32> { map(a, b) using add -> out; }";
    const lexer = try Lexer.init(allocator, source);
    const parser = try Parser.init(allocator, lexer);
    const ast = try parser.parse();
    var graph_builder = GraphIR.Builder.init(allocator);
    const graph = try graph_builder.lowerProgram(ast);
    const program = try lower(allocator, graph);
    try testing.expectEqual(@as(usize, 1), program.kernels.len);
    try testing.expectEqual(GraphIR.Opcode.add, program.kernels[0].opcode);
    try testing.expectEqual(Type.f32_array, program.kernels[0].output.type);
}
