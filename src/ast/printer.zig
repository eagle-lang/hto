//! Stable, human-readable AST inspection for diagnostics and teaching tools.
//! This printer intentionally exposes parsed structure before Graph IR lowering.

const Ast = @import("ast.zig");
const std = @import("std");

pub fn render(program: Ast.Program, writer: *std.Io.Writer) std.Io.Writer.Error!void {
    try writer.writeAll("Program\n");
    for (program.declarations) |declaration| switch (declaration) {
        .function => |function| {
            try writer.print("  Function {s}(", .{function.name});
            for (function.params, 0..) |parameter, index| {
                if (index != 0) try writer.writeAll(", ");
                try writer.print("{s}: ", .{parameter.name});
                try writeType(parameter.type_expr, writer);
            }
            try writer.writeAll(") -> ");
            try writeType(function.return_type, writer);
            try writer.writeByte('\n');
            try writeBlock(function.body, 2, writer);
        },
        .task => |task| {
            try writer.print("  Task {s} placement=", .{task.name});
            switch (task.placement) {
                .automatic => try writer.writeAll("@auto\n"),
                .explicit => |device| try writer.print("@{s}\n", .{@tagName(device)}),
            }
            for (task.params) |parameter| {
                try writer.print("    Parameter {s}: ", .{parameter.name});
                try writeType(parameter.type_expr, writer);
                try writeShape(parameter.shape, writer);
                try writer.writeByte('\n');
            }
            if (task.output) |output| {
                try writer.print("    Output {s}: ", .{output.name});
                try writeType(output.type_expr, writer);
                try writeShape(output.shape, writer);
                try writer.writeByte('\n');
            }
            for (task.operations) |operation| {
                const value = switch (operation) {
                    .map => |item| item,
                    .reduce => |item| item,
                    .matmul => |item| item,
                    .stencil => |item| item,
                };
                try writer.print("    Operation {s} {s} inputs=[", .{ @tagName(operation), value.operator.name });
                for (value.inputs, 0..) |input, index| {
                    if (index > 0) try writer.writeAll(", ");
                    try writer.writeAll(input.name);
                }
                try writer.print("] output={s}\n", .{value.output.name});
            }
            if (task.body) |body| try writeBlock(body, 2, writer);
        },
        .pipeline => |pipeline| {
            try writer.print("  Pipeline {s}\n", .{pipeline.name});
            for (pipeline.chains) |chain| {
                try writer.writeAll("    Chain ");
                for (chain.steps, 0..) |step, index| {
                    if (index > 0) try writer.writeAll(" -> ");
                    try writer.writeAll(step.name);
                }
                try writer.writeByte('\n');
            }
        },
    };
}

fn writeBlock(block: Ast.Block, depth: usize, writer: *std.Io.Writer) std.Io.Writer.Error!void {
    for (block.statements) |statement| {
        try writeIndent(depth, writer);
        switch (statement.*) {
            .variable => |value| {
                try writer.print("{s} {s}", .{ if (value.mutable) "Var" else "Let", value.name.name });
                if (value.declared_type) |declared| {
                    try writer.writeAll(": ");
                    try writeType(declared, writer);
                }
                try writer.writeAll(" = ");
                try writeExpression(value.initializer, writer);
                try writer.writeByte('\n');
            },
            .assignment => |value| {
                try writer.writeAll("Assign ");
                try writeExpression(value.target, writer);
                try writer.writeAll(" = ");
                try writeExpression(value.value, writer);
                try writer.writeByte('\n');
            },
            .conditional => |value| {
                try writer.writeAll("If ");
                try writeExpression(value.condition, writer);
                try writer.writeByte('\n');
                try writeBlock(value.then_block, depth + 1, writer);
                if (value.else_block) |alternative| {
                    try writeIndent(depth, writer);
                    try writer.writeAll("Else\n");
                    try writeBlock(alternative, depth + 1, writer);
                }
            },
            .loop => |value| {
                try writer.print("{s}For {s} in ", .{ if (value.parallel) "Parallel" else "", value.index.name });
                try writeExpression(value.start, writer);
                try writer.writeAll("..");
                try writeExpression(value.end, writer);
                try writer.writeByte('\n');
                try writeBlock(value.body, depth + 1, writer);
            },
            .return_value => |value| {
                try writer.writeAll("Return");
                if (value) |expression| {
                    try writer.writeByte(' ');
                    try writeExpression(expression, writer);
                }
                try writer.writeByte('\n');
            },
            .expression => |value| {
                try writer.writeAll("Expression ");
                try writeExpression(value, writer);
                try writer.writeByte('\n');
            },
        }
    }
}

fn writeExpression(expression: *const Ast.Expression, writer: *std.Io.Writer) std.Io.Writer.Error!void {
    switch (expression.*) {
        .integer => |value| try writer.writeAll(value.value),
        .floating => |value| try writer.writeAll(value.value),
        .boolean => |value| try writer.writeAll(if (value.value) "true" else "false"),
        .name => |value| try writer.writeAll(value.name),
        .index => |value| {
            try writeExpression(value.base, writer);
            try writer.writeByte('[');
            for (value.indices, 0..) |index, position| {
                if (position != 0) try writer.writeAll(", ");
                try writeExpression(index, writer);
            }
            try writer.writeByte(']');
        },
        .unary => |value| {
            try writer.writeAll(if (value.operator == .negate) "-" else "!");
            try writeExpression(value.operand, writer);
        },
        .binary => |value| {
            try writer.writeByte('(');
            try writeExpression(value.left, writer);
            try writer.print(" {s} ", .{binarySymbol(value.operator)});
            try writeExpression(value.right, writer);
            try writer.writeByte(')');
        },
        .call => |value| {
            try writer.print("{s}(", .{value.callee.name});
            for (value.arguments, 0..) |argument, position| {
                if (position != 0) try writer.writeAll(", ");
                try writeExpression(argument, writer);
            }
            try writer.writeByte(')');
        },
    }
}

fn binarySymbol(operator: Ast.BinaryOperator) []const u8 {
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

fn writeIndent(depth: usize, writer: *std.Io.Writer) std.Io.Writer.Error!void {
    for (0..depth) |_| try writer.writeAll("  ");
}

fn writeType(value: Ast.TypeExpression, writer: *std.Io.Writer) std.Io.Writer.Error!void {
    switch (value) {
        .scalar => |scalar| try writer.writeAll(@tagName(scalar)),
        .array => |child| {
            try writer.writeAll("array<");
            try writeType(child.*, writer);
            try writer.writeByte('>');
        },
        .matrix => |child| {
            try writer.writeAll("matrix<");
            try writeType(child.*, writer);
            try writer.writeByte('>');
        },
    }
}

fn writeShape(shape: Ast.Shape, writer: *std.Io.Writer) std.Io.Writer.Error!void {
    switch (shape) {
        .scalar => {},
        .dynamic_array => try writer.writeAll("[]"),
        .dynamic_matrix => try writer.writeAll("[,]"),
        .array => |dimension| {
            try writer.writeByte('[');
            try writeDimension(dimension, writer);
            try writer.writeByte(']');
        },
        .matrix => |matrix| {
            try writer.writeByte('[');
            try writeDimension(matrix.rows, writer);
            try writer.writeAll(", ");
            try writeDimension(matrix.columns, writer);
            try writer.writeByte(']');
        },
    }
}

fn writeDimension(dimension: Ast.Dimension, writer: *std.Io.Writer) std.Io.Writer.Error!void {
    switch (dimension) {
        .constant => |value| try writer.print("{d}", .{value}),
        .symbolic => |value| try writer.writeAll(value),
    }
}
