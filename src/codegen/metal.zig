const std = @import("std");
const KernelIR = @import("../ir/kernel.zig");
const Ast = @import("../ast/ast.zig");

/// Emits Metal Shading Language from the same Kernel IR consumed by LLVM.
/// Runtime compilation is used because Command Line Tools installations do not
/// ship the offline `metal`/`metallib` utilities.
pub fn render(program: KernelIR.Program, writer: *std.Io.Writer) !void {
    try writer.writeAll(
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\
    );
    for (program.functions) |function| {
        try renderFunction(function, writer);
        try writer.writeAll("\n");
    }
    for (program.kernels) |kernel| {
        switch (kernel.kind) {
            .structured => try renderStructured(kernel, writer),
            .map => try renderMap(kernel, writer),
            .reduce => try renderReduction(kernel, writer),
            .matmul => try renderMatmul(kernel, writer),
            .stencil => try renderStencil(kernel, writer),
            .fused_map => try renderFusedMap(kernel, writer),
        }
        try writer.writeAll("\n");
    }
}

fn renderFunction(function: Ast.FunctionDeclaration, writer: *std.Io.Writer) !void {
    const return_scalar = switch (function.return_type) {
        .scalar => |scalar| scalar,
        else => return error.InvalidMetalKernel,
    };
    try writer.print("inline {s} {s}(", .{ try metalScalarName(return_scalar), function.name });
    for (function.params, 0..) |parameter, index| {
        if (index != 0) try writer.writeAll(", ");
        const scalar = switch (parameter.type_expr) {
            .scalar => |scalar| scalar,
            else => return error.InvalidMetalKernel,
        };
        try writer.print("{s} {s}", .{ try metalScalarName(scalar), parameter.name });
    }
    try writer.writeAll(") {\n");
    try renderBlock(null, "", function.body, 1, writer);
    try writer.writeAll("}\n");
}

/// Maps one top-level parallel loop to Metal's one-thread-per-index execution
/// model. Nested ordinary loops remain serial within each GPU thread.
fn renderStructured(kernel: KernelIR.Kernel, writer: *std.Io.Writer) !void {
    const body = kernel.structured_body orelse return error.InvalidMetalKernel;
    if (body.statements.len != 1) return error.InvalidMetalKernel;
    const parallel_loop = switch (body.statements[0].*) {
        .loop => |loop| if (loop.parallel) loop else return error.InvalidMetalKernel,
        else => return error.InvalidMetalKernel,
    };
    if (!isZeroLiteral(parallel_loop.start.*)) return error.InvalidMetalKernel;
    const dimensions = try collectDimensions(kernel);
    try writer.print("kernel void {s}(\n", .{kernel.name});
    for (kernel.inputs, 0..) |input, index| {
        const type_name = try metalScalarName(input.type.scalar);
        if (input.type.isContainer())
            try writer.print("    device const {s}* {s} [[buffer({d})]],\n", .{ type_name, input.name, index })
        else
            try writer.print("    constant {s}& {s} [[buffer({d})]],\n", .{ type_name, input.name, index });
    }
    const output_type = try metalScalarName(kernel.output.type.scalar);
    try writer.print("    device {s}* {s} [[buffer({d})]],\n", .{ output_type, kernel.output.name, kernel.inputs.len });
    for (dimensions.items[0..dimensions.len], 0..) |dimension, index|
        try writer.print("    constant ulong& {s} [[buffer({d})]],\n", .{ dimension, kernel.inputs.len + 1 + index });
    try writer.writeAll("    uint thread_index [[thread_position_in_grid]]) {\n");
    try writer.print("    const ulong {s} = ulong(thread_index);\n", .{parallel_loop.index.name});
    try writer.writeAll("    if (");
    try renderExpression(kernel, parallel_loop.index.name, parallel_loop.end.*, writer);
    try writer.print(" <= {s}) return;\n", .{parallel_loop.index.name});
    try renderBlock(kernel, parallel_loop.index.name, parallel_loop.body, 1, writer);
    try writer.writeAll("}\n");
}

fn renderBlock(kernel: ?KernelIR.Kernel, parallel_index: []const u8, block: Ast.Block, indentation: usize, writer: *std.Io.Writer) anyerror!void {
    for (block.statements) |statement| try renderStatement(kernel, parallel_index, statement.*, indentation, writer);
}

fn renderStatement(kernel: ?KernelIR.Kernel, parallel_index: []const u8, statement: Ast.Statement, indentation: usize, writer: *std.Io.Writer) anyerror!void {
    switch (statement) {
        .variable => |variable| {
            try indent(indentation, writer);
            if (variable.declared_type) |declared| {
                const scalar = switch (declared) {
                    .scalar => |scalar| scalar,
                    else => return error.InvalidMetalKernel,
                };
                try writer.print("{s} {s} = ", .{ try metalScalarName(scalar), variable.name.name });
            } else try writer.print("auto {s} = ", .{variable.name.name});
            try renderExpression(kernel, parallel_index, variable.initializer.*, writer);
            try writer.writeAll(";\n");
        },
        .assignment => |assignment| {
            try indent(indentation, writer);
            try renderExpression(kernel, parallel_index, assignment.target.*, writer);
            try writer.writeAll(" = ");
            try renderExpression(kernel, parallel_index, assignment.value.*, writer);
            try writer.writeAll(";\n");
        },
        .conditional => |conditional| {
            try indent(indentation, writer);
            try writer.writeAll("if (");
            try renderExpression(kernel, parallel_index, conditional.condition.*, writer);
            try writer.writeAll(") {\n");
            try renderBlock(kernel, parallel_index, conditional.then_block, indentation + 1, writer);
            try indent(indentation, writer);
            if (conditional.else_block) |else_block| {
                try writer.writeAll("} else {\n");
                try renderBlock(kernel, parallel_index, else_block, indentation + 1, writer);
                try indent(indentation, writer);
            }
            try writer.writeAll("}\n");
        },
        .loop => |loop| {
            if (loop.parallel) return error.InvalidMetalKernel;
            try indent(indentation, writer);
            try writer.print("for (ulong {s} = ", .{loop.index.name});
            try renderExpression(kernel, parallel_index, loop.start.*, writer);
            try writer.print("; {s} < ", .{loop.index.name});
            try renderExpression(kernel, parallel_index, loop.end.*, writer);
            try writer.print("; ++{s}) {{\n", .{loop.index.name});
            try renderBlock(kernel, parallel_index, loop.body, indentation + 1, writer);
            try indent(indentation, writer);
            try writer.writeAll("}\n");
        },
        .return_value => |expression| {
            try indent(indentation, writer);
            try writer.writeAll("return");
            if (expression) |value| {
                try writer.writeAll(" ");
                try renderExpression(kernel, parallel_index, value.*, writer);
            }
            try writer.writeAll(";\n");
        },
        .expression => |expression| {
            try indent(indentation, writer);
            try renderExpression(kernel, parallel_index, expression.*, writer);
            try writer.writeAll(";\n");
        },
    }
}

fn renderExpression(kernel: ?KernelIR.Kernel, parallel_index: []const u8, expression: Ast.Expression, writer: *std.Io.Writer) anyerror!void {
    switch (expression) {
        .integer => |literal| try writer.writeAll(literal.value),
        .floating => |literal| try writer.print("{s}f", .{literal.value}),
        .boolean => |literal| try writer.writeAll(if (literal.value) "true" else "false"),
        .name => |name| try writer.writeAll(name.name),
        .index => |index| {
            const base_name = switch (index.base.*) {
                .name => |name| name.name,
                else => return error.InvalidMetalKernel,
            };
            try writer.print("{s}[", .{base_name});
            if (index.indices.len == 1) {
                try renderExpression(kernel, parallel_index, index.indices[0].*, writer);
            } else if (index.indices.len == 2) {
                const parameter = findParameter(kernel orelse return error.InvalidMetalKernel, base_name) orelse return error.InvalidMetalKernel;
                const shape = switch (parameter.shape) {
                    .matrix => |shape| shape,
                    else => return error.InvalidMetalKernel,
                };
                try renderExpression(kernel, parallel_index, index.indices[0].*, writer);
                try writer.writeAll(" * ");
                try renderDimension(shape.columns, writer);
                try writer.writeAll(" + ");
                try renderExpression(kernel, parallel_index, index.indices[1].*, writer);
            } else return error.InvalidMetalKernel;
            try writer.writeAll("]");
        },
        .unary => |unary| {
            try writer.writeAll(if (unary.operator == .negate) "(-" else "(!");
            try renderExpression(kernel, parallel_index, unary.operand.*, writer);
            try writer.writeAll(")");
        },
        .binary => |binary| {
            try writer.writeAll("(");
            try renderExpression(kernel, parallel_index, binary.left.*, writer);
            try writer.print(" {s} ", .{metalBinaryOperator(binary.operator)});
            try renderExpression(kernel, parallel_index, binary.right.*, writer);
            try writer.writeAll(")");
        },
        .call => |call| {
            try writer.print("{s}(", .{call.callee.name});
            for (call.arguments, 0..) |argument, index| {
                if (index != 0) try writer.writeAll(", ");
                try renderExpression(kernel, parallel_index, argument.*, writer);
            }
            try writer.writeAll(")");
        },
    }
}

fn findParameter(kernel: KernelIR.Kernel, name: []const u8) ?KernelIR.Parameter {
    for (kernel.inputs) |input| if (std.mem.eql(u8, input.name, name)) return input;
    if (std.mem.eql(u8, kernel.output.name, name)) return kernel.output;
    return null;
}

fn renderDimension(dimension: Ast.Dimension, writer: *std.Io.Writer) !void {
    switch (dimension) {
        .constant => |value| try writer.print("{d}", .{value}),
        .symbolic => |name| try writer.writeAll(name),
    }
}

fn metalBinaryOperator(operator: Ast.BinaryOperator) []const u8 {
    return switch (operator) {
        .add => "+",
        .subtract => "-",
        .multiply => "*",
        .divide => "/",
        .remainder => "%",
        .equal => "==",
        .not_equal => "!=",
        .less => "<",
        .less_equal => "<=",
        .greater => ">",
        .greater_equal => ">=",
    };
}

fn isZeroLiteral(expression: Ast.Expression) bool {
    return switch (expression) {
        .integer => |literal| std.mem.eql(u8, literal.value, "0"),
        else => false,
    };
}

fn indent(level: usize, writer: *std.Io.Writer) !void {
    for (0..level) |_| try writer.writeAll("    ");
}

const DimensionSet = struct { items: [8][]const u8 = undefined, len: usize = 0 };

fn collectDimensions(kernel: KernelIR.Kernel) !DimensionSet {
    var dimensions = DimensionSet{};
    for (kernel.inputs) |input| try appendShapeDimensions(&dimensions, input.shape);
    try appendShapeDimensions(&dimensions, kernel.output.shape);
    return dimensions;
}

fn appendShapeDimensions(dimensions: *DimensionSet, shape: Ast.Shape) !void {
    switch (shape) {
        .array => |dimension| try appendDimension(dimensions, dimension),
        .matrix => |matrix| {
            try appendDimension(dimensions, matrix.rows);
            try appendDimension(dimensions, matrix.columns);
        },
        else => {},
    }
}

fn appendDimension(dimensions: *DimensionSet, dimension: Ast.Dimension) !void {
    const name = switch (dimension) {
        .symbolic => |name| name,
        .constant => return,
    };
    for (dimensions.items[0..dimensions.len]) |existing| if (std.mem.eql(u8, existing, name)) return;
    if (dimensions.len == dimensions.items.len) return error.InvalidMetalKernel;
    dimensions.items[dimensions.len] = name;
    dimensions.len += 1;
}

fn renderMap(kernel: KernelIR.Kernel, writer: *std.Io.Writer) !void {
    const type_name = try metalScalarName(kernel.output.type.scalar);
    try writer.print("kernel void {s}(\n", .{kernel.name});
    for (kernel.inputs, 0..) |input, index| {
        if (input.type.scalar != kernel.output.type.scalar or !input.type.isContainer())
            return error.InvalidMetalKernel;
        try writer.print("    device const {s}* {s} [[buffer({d})]],\n", .{ type_name, input.name, index });
    }
    try writer.print("    device {s}* {s} [[buffer({d})]],\n", .{ type_name, kernel.output.name, kernel.inputs.len });
    try writer.print("    constant ulong& length [[buffer({d})]],\n", .{kernel.inputs.len + 1});
    try writer.writeAll("    uint index [[thread_position_in_grid]]) {\n");
    try writer.writeAll("    if (index >= length) return;\n");
    try writer.print("    {s}[index] = ", .{kernel.output.name});
    switch (kernel.opcode) {
        .identity => try writer.print("{s}[index]", .{kernel.inputs[0].name}),
        .square => try writer.print("{s}[index] * {s}[index]", .{ kernel.inputs[0].name, kernel.inputs[0].name }),
        .add => try writer.print("{s}[index] + {s}[index]", .{ kernel.inputs[0].name, kernel.inputs[1].name }),
        .multiply => try writer.print("{s}[index] * {s}[index]", .{ kernel.inputs[0].name, kernel.inputs[1].name }),
        .sum, .box_blur_3x3 => return error.InvalidMetalKernel,
        .matmul => return error.InvalidMetalKernel,
        .fused => return error.InvalidMetalKernel,
    }
    try writer.writeAll(";\n}\n");
}

fn renderStencil(kernel: KernelIR.Kernel, writer: *std.Io.Writer) !void {
    if (kernel.opcode != .box_blur_3x3 or kernel.inputs.len != 1 or
        kernel.inputs[0].type.container != .matrix or kernel.output.type.container != .matrix or
        kernel.inputs[0].type.scalar != .f32 or kernel.output.type.scalar != .f32)
        return error.InvalidMetalKernel;
    try writer.print(
        \\kernel void {s}(
        \\    device const float* {s} [[buffer(0)]],
        \\    device float* {s} [[buffer(1)]],
        \\    constant ulong& rows [[buffer(2)]],
        \\    constant ulong& columns [[buffer(3)]],
        \\    uint2 position [[thread_position_in_grid]]) {{
        \\    const long column = position.x;
        \\    const long row = position.y;
        \\    if (row >= long(rows) || column >= long(columns)) return;
        \\    float total = 0.0f;
        \\    for (long dy = -1; dy <= 1; ++dy) {{
        \\        for (long dx = -1; dx <= 1; ++dx) {{
        \\            const ulong y = ulong(clamp(row + dy, 0l, long(rows) - 1));
        \\            const ulong x = ulong(clamp(column + dx, 0l, long(columns) - 1));
        \\            total += {s}[y * columns + x];
        \\        }}
        \\    }}
        \\    {s}[ulong(row) * columns + ulong(column)] = total / 9.0f;
        \\}}
        \\
    , .{ kernel.name, kernel.inputs[0].name, kernel.output.name, kernel.inputs[0].name, kernel.output.name });
}

fn renderFusedMap(kernel: KernelIR.Kernel, writer: *std.Io.Writer) !void {
    const fused = kernel.fused_map orelse return error.InvalidMetalKernel;
    if (kernel.opcode != .fused or kernel.inputs.len == 0 or kernel.inputs.len > 2 or fused.steps.len < 2)
        return error.InvalidMetalKernel;
    const type_name = try metalScalarName(kernel.output.type.scalar);
    try writer.print("kernel void {s}(\n", .{kernel.name});
    for (kernel.inputs, 0..) |input, index| {
        if (!input.type.isContainer() or input.type.scalar != kernel.output.type.scalar)
            return error.InvalidMetalKernel;
        try writer.print("    device const {s}* {s} [[buffer({d})]],\n", .{ type_name, input.name, index });
    }
    try writer.print("    device {s}* {s} [[buffer({d})]],\n", .{ type_name, kernel.output.name, kernel.inputs.len });
    try writer.print("    constant ulong& length [[buffer({d})]],\n", .{kernel.inputs.len + 1});
    try writer.writeAll("    uint index [[thread_position_in_grid]]) {\n");
    try writer.writeAll("    if (index >= length) return;\n");
    for (fused.steps, 0..) |step, step_index| {
        if (step.sources.len == 0) return error.InvalidMetalKernel;
        try writer.print("    {s} fused_{d} = ", .{ type_name, step_index });
        try writeFusedSource(kernel, step.sources[0], step_index, writer);
        switch (step.opcode) {
            .identity => {},
            .square => {
                try writer.writeAll(" * ");
                try writeFusedSource(kernel, step.sources[0], step_index, writer);
            },
            .add, .multiply => {
                if (step.sources.len != 2) return error.InvalidMetalKernel;
                try writer.writeAll(if (step.opcode == .add) " + " else " * ");
                try writeFusedSource(kernel, step.sources[1], step_index, writer);
            },
            else => return error.InvalidMetalKernel,
        }
        try writer.writeAll(";\n");
    }
    try writer.print("    {s}[index] = fused_{d};\n", .{ kernel.output.name, fused.steps.len - 1 });
    try writer.writeAll("}\n");
}

fn writeFusedSource(
    kernel: KernelIR.Kernel,
    source: @import("../ir/tir.zig").FusedValueSource,
    completed_steps: usize,
    writer: *std.Io.Writer,
) !void {
    switch (source) {
        .input => |index| {
            if (index >= kernel.inputs.len) return error.InvalidMetalKernel;
            try writer.print("{s}[index]", .{kernel.inputs[index].name});
        },
        .step => |index| {
            if (index >= completed_steps) return error.InvalidMetalKernel;
            try writer.print("fused_{d}", .{index});
        },
    }
}

fn renderMatmul(kernel: KernelIR.Kernel, writer: *std.Io.Writer) !void {
    if (kernel.opcode != .matmul or kernel.inputs.len != 2 or
        kernel.inputs[0].type.container != .matrix or kernel.inputs[1].type.container != .matrix or
        kernel.output.type.container != .matrix or
        kernel.inputs[0].type.scalar != kernel.inputs[1].type.scalar or
        kernel.inputs[0].type.scalar != kernel.output.type.scalar)
        return error.InvalidMetalKernel;
    const type_name = try metalScalarName(kernel.output.type.scalar);
    try writer.print(
        \\kernel void {s}(
        \\    device const {s}* {s} [[buffer(0)]],
        \\    device const {s}* {s} [[buffer(1)]],
        \\    device {s}* {s} [[buffer(2)]],
        \\    constant ulong& rows [[buffer(3)]],
        \\    constant ulong& inner [[buffer(4)]],
        \\    constant ulong& columns [[buffer(5)]],
        \\    uint2 position [[thread_position_in_grid]]) {{
        \\    const ulong column = position.x;
        \\    const ulong row = position.y;
        \\    if (row >= rows || column >= columns) return;
        \\    {s} total = 0;
        \\    for (ulong k = 0; k < inner; ++k) {{
        \\        total += {s}[row * inner + k] * {s}[k * columns + column];
        \\    }}
        \\    {s}[row * columns + column] = total;
        \\}}
        \\
    , .{
        kernel.name,
        type_name,
        kernel.inputs[0].name,
        type_name,
        kernel.inputs[1].name,
        type_name,
        kernel.output.name,
        type_name,
        kernel.inputs[0].name,
        kernel.inputs[1].name,
        kernel.output.name,
    });
}

fn renderReduction(kernel: KernelIR.Kernel, writer: *std.Io.Writer) !void {
    if (kernel.opcode != .sum or kernel.inputs.len != 1) return error.InvalidMetalKernel;
    const type_name = try metalScalarName(kernel.output.type.scalar);
    const accumulator_type = try metalAccumulatorName(kernel.output.type.scalar);
    try writer.print(
        \\kernel void {s}(
        \\    device const {s}* {s} [[buffer(0)]],
        \\    device {s}* {s} [[buffer(1)]],
        \\    constant ulong& length [[buffer(2)]],
        \\    uint lane [[thread_index_in_threadgroup]],
        \\    uint3 group_shape [[threads_per_threadgroup]]) {{
        \\    threadgroup {s} partial_sums[256];
        \\    const uint group_width = group_shape.x;
        \\    {s} local_sum = 0;
        \\    for (ulong i = lane; i < length; i += group_width) {{
        \\        local_sum += {s}({s}[i]);
        \\    }}
        \\    partial_sums[lane] = local_sum;
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    for (uint offset = group_width >> 1; offset > 0; offset >>= 1) {{
        \\        if (lane < offset) partial_sums[lane] += partial_sums[lane + offset];
        \\        threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    }}
        \\    if (lane == 0) {s}[0] = {s}(partial_sums[0]);
        \\}}
        \\
    , .{
        kernel.name,
        type_name,
        kernel.inputs[0].name,
        type_name,
        kernel.output.name,
        accumulator_type,
        accumulator_type,
        accumulator_type,
        kernel.inputs[0].name,
        kernel.output.name,
        type_name,
    });
}

fn metalScalarName(scalar: @import("../ast/ast.zig").ScalarType) ![]const u8 {
    return switch (scalar) {
        .i32 => "int",
        .u32 => "uint",
        .f32 => "float",
        else => error.UnsupportedMetalScalar,
    };
}

fn metalAccumulatorName(scalar: @import("../ast/ast.zig").ScalarType) ![]const u8 {
    return switch (scalar) {
        .i32 => "long",
        .u32 => "ulong",
        .f32 => "float",
        else => error.UnsupportedMetalScalar,
    };
}

const testing = std.testing;

test "Metal backend emits vector addition MSL" {
    const inputs = [_]KernelIR.Parameter{
        .{ .name = "a", .type = .{ .scalar = .f32, .container = .array }, .shape = .dynamic_array },
        .{ .name = "b", .type = .{ .scalar = .f32, .container = .array }, .shape = .dynamic_array },
    };
    const kernels = [_]KernelIR.Kernel{.{
        .name = "vec_add",
        .kind = .map,
        .opcode = .add,
        .inputs = &inputs,
        .output = .{ .name = "output", .type = .{ .scalar = .f32, .container = .array }, .shape = .dynamic_array },
    }};
    var output: std.Io.Writer.Allocating = .init(testing.allocator);
    defer output.deinit();
    try render(.{ .kernels = &kernels }, &output.writer);
    try testing.expect(std.mem.indexOf(u8, output.written(), "kernel void vec_add") != null);
    try testing.expect(std.mem.indexOf(u8, output.written(), "a[index] + b[index]") != null);
    try testing.expect(std.mem.indexOf(u8, output.written(), "thread_position_in_grid") != null);
}

test "Metal backend maps a structured parallel SAXPY loop to GPU threads" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const Lexer = @import("../lexer/lexer.zig").Lexer;
    const Parser = @import("../parser/parser.zig").Parser;
    const GraphIR = @import("../ir/tir.zig");
    const source =
        "task saxpy(x: array<f32>[n], y: array<f32>[n], scale: f32) -> output: array<f32>[n] { " ++
        "parallel for i in 0..n { let scaled: f32 = scale * x[i]; " ++
        "if scaled > 0.0 { output[i] = scaled + y[i]; } else { output[i] = y[i]; } } }";
    const lexer = try Lexer.init(allocator, source);
    const parser = try Parser.init(allocator, lexer);
    const ast_program = try parser.parse();
    var graph_builder = GraphIR.Builder.init(allocator);
    const graph = try graph_builder.lowerProgram(ast_program);
    const program = try KernelIR.lower(allocator, graph);
    var output: std.Io.Writer.Allocating = .init(allocator);
    defer output.deinit();
    try render(program, &output.writer);
    const source_text = output.written();
    try testing.expect(std.mem.indexOf(u8, source_text, "constant float& scale [[buffer(2)]]") != null);
    try testing.expect(std.mem.indexOf(u8, source_text, "uint thread_index [[thread_position_in_grid]]") != null);
    try testing.expect(std.mem.indexOf(u8, source_text, "if (n <= i) return") != null);
    try testing.expect(std.mem.indexOf(u8, source_text, "output[i] = (scaled + y[i])") != null);
}

test "Metal backend emits a barrier-safe parallel sum reduction" {
    const inputs = [_]KernelIR.Parameter{.{
        .name = "values",
        .type = .{ .scalar = .f32, .container = .array },
        .shape = .dynamic_array,
    }};
    const kernels = [_]KernelIR.Kernel{.{
        .name = "sum_values",
        .kind = .reduce,
        .opcode = .sum,
        .inputs = &inputs,
        .output = .{ .name = "total", .type = .{ .scalar = .f32, .container = .scalar }, .shape = .scalar },
    }};
    var output: std.Io.Writer.Allocating = .init(testing.allocator);
    defer output.deinit();
    try render(.{ .kernels = &kernels }, &output.writer);
    const source = output.written();
    try testing.expect(std.mem.indexOf(u8, source, "threadgroup float partial_sums[256]") != null);
    try testing.expect(std.mem.indexOf(u8, source, "thread_index_in_threadgroup") != null);
    try testing.expect(std.mem.indexOf(u8, source, "threadgroup_barrier") != null);
    try testing.expect(std.mem.indexOf(u8, source, "lane == 0") != null);
}

test "Metal integer reduction uses a wide accumulator before truncation" {
    const inputs = [_]KernelIR.Parameter{.{
        .name = "values",
        .type = .{ .scalar = .i32, .container = .array },
        .shape = .dynamic_array,
    }};
    const kernels = [_]KernelIR.Kernel{.{
        .name = "sum_i32",
        .kind = .reduce,
        .opcode = .sum,
        .inputs = &inputs,
        .output = .{ .name = "total", .type = .{ .scalar = .i32, .container = .scalar }, .shape = .scalar },
    }};
    var output: std.Io.Writer.Allocating = .init(testing.allocator);
    defer output.deinit();
    try render(.{ .kernels = &kernels }, &output.writer);
    const source = output.written();
    try testing.expect(std.mem.indexOf(u8, source, "threadgroup long partial_sums[256]") != null);
    try testing.expect(std.mem.indexOf(u8, source, "local_sum += long(values[i])") != null);
    try testing.expect(std.mem.indexOf(u8, source, "total[0] = int(partial_sums[0])") != null);
}

test "Metal backend emits two-dimensional matrix multiplication" {
    const inputs = [_]KernelIR.Parameter{
        .{ .name = "a", .type = .{ .scalar = .f32, .container = .matrix }, .shape = .{ .matrix = .{ .rows = .{ .constant = 2 }, .columns = .{ .constant = 3 } } } },
        .{ .name = "b", .type = .{ .scalar = .f32, .container = .matrix }, .shape = .{ .matrix = .{ .rows = .{ .constant = 3 }, .columns = .{ .constant = 4 } } } },
    };
    const kernels = [_]KernelIR.Kernel{.{
        .name = "multiply",
        .kind = .matmul,
        .opcode = .matmul,
        .inputs = &inputs,
        .output = .{ .name = "out", .type = .{ .scalar = .f32, .container = .matrix }, .shape = .{ .matrix = .{ .rows = .{ .constant = 2 }, .columns = .{ .constant = 4 } } } },
    }};
    var output: std.Io.Writer.Allocating = .init(testing.allocator);
    defer output.deinit();
    try render(.{ .kernels = &kernels }, &output.writer);
    const source = output.written();
    try testing.expect(std.mem.indexOf(u8, source, "uint2 position [[thread_position_in_grid]]") != null);
    try testing.expect(std.mem.indexOf(u8, source, "row * inner + k") != null);
    try testing.expect(std.mem.indexOf(u8, source, "k * columns + column") != null);
}

test "Metal backend emits a fused add-square expression" {
    const inputs = [_]KernelIR.Parameter{
        .{ .name = "a", .type = .{ .scalar = .f32, .container = .array }, .shape = .dynamic_array },
        .{ .name = "b", .type = .{ .scalar = .f32, .container = .array }, .shape = .dynamic_array },
    };
    const add_sources = [_]@import("../ir/tir.zig").FusedValueSource{ .{ .input = 0 }, .{ .input = 1 } };
    const square_sources = [_]@import("../ir/tir.zig").FusedValueSource{.{ .step = 0 }};
    const steps = [_]@import("../ir/tir.zig").FusedMapStep{
        .{ .opcode = .add, .sources = &add_sources },
        .{ .opcode = .square, .sources = &square_sources },
    };
    const kernels = [_]KernelIR.Kernel{.{
        .name = "add__square__fused",
        .kind = .fused_map,
        .opcode = .fused,
        .inputs = &inputs,
        .output = .{ .name = "out", .type = .{ .scalar = .f32, .container = .array }, .shape = .dynamic_array },
        .fused_map = .{ .steps = &steps },
    }};
    var output: std.Io.Writer.Allocating = .init(testing.allocator);
    defer output.deinit();
    try render(.{ .kernels = &kernels }, &output.writer);
    const source = output.written();
    try testing.expect(std.mem.indexOf(u8, source, "float fused_0 = a[index] + b[index]") != null);
    try testing.expect(std.mem.indexOf(u8, source, "float fused_1 = fused_0 * fused_0") != null);
}
