//! Stable, human-readable AST inspection for diagnostics and teaching tools.
//! This printer intentionally exposes parsed structure before Graph IR lowering.

const Ast = @import("ast.zig");
const std = @import("std");

pub fn render(program: Ast.Program, writer: *std.Io.Writer) std.Io.Writer.Error!void {
    try writer.writeAll("Program\n");
    for (program.declarations) |declaration| switch (declaration) {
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
