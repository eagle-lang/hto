const std = @import("std");
const Ast = @import("../ast/ast.zig");
const GraphIR = @import("tir.zig");

pub const Container = enum { scalar, array, matrix };

pub const Type = struct {
    scalar: Ast.ScalarType,
    container: Container,

    pub fn isContainer(self: Type) bool {
        return self.container != .scalar;
    }
};

pub const Parameter = struct {
    name: []const u8,
    type: Type,
    shape: Ast.Shape,
};

/// Kernel IR removes pipeline scheduling details while retaining the portable
/// computation required by both LLVM and Metal backends.
pub const Kernel = struct {
    name: []const u8,
    kind: GraphIR.OperationKind,
    opcode: GraphIR.Opcode,
    inputs: []const Parameter,
    output: Parameter,
    fused_map: ?GraphIR.FusedMap = null,
    structured_body: ?Ast.Block = null,
    functions: []const Ast.FunctionDeclaration = &.{},
};

pub const Program = struct {
    kernels: []const Kernel,
    functions: []const Ast.FunctionDeclaration = &.{},
};

pub const LowerError = error{ UnsupportedType, InvalidOperation, OutOfMemory };

pub fn lower(allocator: std.mem.Allocator, graph: GraphIR.ProgramIR) LowerError!Program {
    var kernels = try std.ArrayList(Kernel).initCapacity(allocator, 0);
    for (graph.tasks) |task| {
        if (task.structured_body) |body| {
            const output_buffer = graph.bufferById(task.output orelse return LowerError.InvalidOperation);
            var structured_inputs = try std.ArrayList(Parameter).initCapacity(allocator, task.inputs.len);
            for (task.inputs, 0..) |buffer_id, index| {
                const buffer = graph.bufferById(buffer_id);
                try structured_inputs.append(allocator, .{
                    .name = if (index < task.input_names.len) task.input_names[index] else buffer.name,
                    .type = try lowerType(buffer.type_expr),
                    .shape = buffer.shape,
                });
            }
            try kernels.append(allocator, .{
                .name = task.name,
                .kind = .structured,
                .opcode = .identity,
                .inputs = try structured_inputs.toOwnedSlice(allocator),
                .output = .{ .name = output_buffer.name, .type = try lowerType(output_buffer.type_expr), .shape = output_buffer.shape },
                .structured_body = body,
                .functions = graph.functions,
            });
            continue;
        }
        for (task.operations) |operation| {
            var inputs = try std.ArrayList(Parameter).initCapacity(allocator, operation.inputs.len);
            for (operation.inputs) |buffer_id| {
                const buffer = graph.bufferById(buffer_id);
                try inputs.append(allocator, .{
                    .name = buffer.name,
                    .type = try lowerType(buffer.type_expr),
                    .shape = buffer.shape,
                });
            }
            const output_buffer = graph.bufferById(operation.output);
            try kernels.append(allocator, .{
                .name = task.name,
                .kind = operation.kind,
                .opcode = operation.opcode,
                .fused_map = operation.fused_map,
                .inputs = try inputs.toOwnedSlice(allocator),
                .output = .{
                    .name = output_buffer.name,
                    .type = try lowerType(output_buffer.type_expr),
                    .shape = output_buffer.shape,
                },
            });
        }
    }
    return .{ .kernels = try kernels.toOwnedSlice(allocator), .functions = graph.functions };
}

fn lowerType(type_expr: Ast.TypeExpression) LowerError!Type {
    return switch (type_expr) {
        .array => |child| switch (child.*) {
            .scalar => |scalar| .{ .scalar = try lowerScalar(scalar), .container = .array },
            else => LowerError.UnsupportedType,
        },
        .scalar => |scalar| .{ .scalar = try lowerScalar(scalar), .container = .scalar },
        .matrix => |child| switch (child.*) {
            .scalar => |scalar| .{ .scalar = try lowerScalar(scalar), .container = .matrix },
            else => LowerError.UnsupportedType,
        },
    };
}

fn lowerScalar(scalar: Ast.ScalarType) LowerError!Ast.ScalarType {
    return switch (scalar) {
        .i32, .u32, .f32, .i64, .u64, .f64 => scalar,
        else => LowerError.UnsupportedType,
    };
}

const testing = std.testing;

test "Kernel IR lowers executable Graph IR tasks" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const Lexer = @import("../lexer/lexer.zig").Lexer;
    const Parser = @import("../parser/parser.zig").Parser;
    const source = "task add(a: array<f32>, b: array<f32>) -> out: array<f32> { map add(a, b) -> out; }";
    const lexer = try Lexer.init(allocator, source);
    const parser = try Parser.init(allocator, lexer);
    const ast = try parser.parse();
    var graph_builder = GraphIR.Builder.init(allocator);
    const graph = try graph_builder.lowerProgram(ast);
    const program = try lower(allocator, graph);
    try testing.expectEqual(@as(usize, 1), program.kernels.len);
    try testing.expectEqual(GraphIR.Opcode.add, program.kernels[0].opcode);
    try testing.expectEqual(Ast.ScalarType.f32, program.kernels[0].output.type.scalar);
    try testing.expectEqual(Container.array, program.kernels[0].output.type.container);
}

test "Kernel IR preserves integer scalar kinds and matrix shapes" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const Lexer = @import("../lexer/lexer.zig").Lexer;
    const Parser = @import("../parser/parser.zig").Parser;
    const lexer = try Lexer.init(
        allocator,
        "task add(a: matrix<i32>[m,n], b: matrix<i32>[m,n]) -> out: matrix<i32>[m,n] { map add(a,b) -> out; }",
    );
    const parser = try Parser.init(allocator, lexer);
    const ast_program = try parser.parse();
    var graph_builder = GraphIR.Builder.init(allocator);
    const graph = try graph_builder.lowerProgram(ast_program);
    const program = try lower(allocator, graph);
    try testing.expectEqual(Ast.ScalarType.i32, program.kernels[0].output.type.scalar);
    try testing.expectEqual(Container.matrix, program.kernels[0].output.type.container);
    try testing.expectEqualStrings("m", program.kernels[0].output.shape.matrix.rows.symbolic);
}

test "Kernel IR identifies structured kernels without pretending they are maps" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const Lexer = @import("../lexer/lexer.zig").Lexer;
    const Parser = @import("../parser/parser.zig").Parser;
    const lexer = try Lexer.init(
        allocator,
        "task copy(a: array<f32>[n]) -> out: array<f32>[n] { parallel for i in 0..n { out[i] = a[i]; } }",
    );
    const parser = try Parser.init(allocator, lexer);
    const ast_program = try parser.parse();
    var graph_builder = GraphIR.Builder.init(allocator);
    const graph = try graph_builder.lowerProgram(ast_program);
    const program = try lower(allocator, graph);
    try testing.expectEqual(GraphIR.OperationKind.structured, program.kernels[0].kind);
    try testing.expect(program.kernels[0].structured_body != null);
}

test "Kernel IR preserves wide executable scalar types" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const Lexer = @import("../lexer/lexer.zig").Lexer;
    const Parser = @import("../parser/parser.zig").Parser;
    const lexer = try Lexer.init(allocator, "task copy(a: array<f64>[n]) -> out: array<f64>[n] { parallel for i in 0..n { out[i] = a[i]; } }");
    const parser = try Parser.init(allocator, lexer);
    const ast_program = try parser.parse();
    var graph_builder = GraphIR.Builder.init(allocator);
    const graph = try graph_builder.lowerProgram(ast_program);
    const program = try lower(allocator, graph);
    try testing.expectEqual(Ast.ScalarType.f64, program.kernels[0].output.type.scalar);
    try testing.expect(!graph.tasks[0].gpu_legal);
}
