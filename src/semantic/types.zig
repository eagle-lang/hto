const Ast = @import("../ast/ast.zig");

pub fn eql(left: Ast.TypeExpression, right: Ast.TypeExpression) bool {
    return switch (left) {
        .scalar => |left_scalar| switch (right) {
            .scalar => |right_scalar| left_scalar == right_scalar,
            else => false,
        },
        .array => |left_child| switch (right) {
            .array => |right_child| eql(left_child.*, right_child.*),
            else => false,
        },
        .matrix => |left_child| switch (right) {
            .matrix => |right_child| eql(left_child.*, right_child.*),
            else => false,
        },
    };
}

pub fn parametersCompatible(left: Ast.Parameter, right: Ast.Parameter) bool {
    return eql(left.type_expr, right.type_expr) and shapesCompatible(left.shape, right.shape);
}

pub fn shapesCompatible(left: Ast.Shape, right: Ast.Shape) bool {
    return switch (left) {
        .scalar => right == .scalar,
        .dynamic_array => switch (right) {
            .dynamic_array, .array => true,
            else => false,
        },
        .dynamic_matrix => switch (right) {
            .dynamic_matrix, .matrix => true,
            else => false,
        },
        .array => |left_dimension| switch (right) {
            .dynamic_array => true,
            .array => |right_dimension| dimensionEql(left_dimension, right_dimension),
            else => false,
        },
        .matrix => |left_matrix| switch (right) {
            .dynamic_matrix => true,
            .matrix => |right_matrix| dimensionEql(left_matrix.rows, right_matrix.rows) and
                dimensionEql(left_matrix.columns, right_matrix.columns),
            else => false,
        },
    };
}

pub fn dimensionEql(left: Ast.Dimension, right: Ast.Dimension) bool {
    return switch (left) {
        .constant => |value| switch (right) {
            .constant => |other| value == other,
            else => false,
        },
        .symbolic => |value| switch (right) {
            .symbolic => |other| std.mem.eql(u8, value, other),
            else => false,
        },
    };
}

pub fn isNumericScalar(scalar: Ast.ScalarType) bool {
    return switch (scalar) {
        .string, .bool => false,
        else => true,
    };
}

pub fn containerScalar(type_expr: Ast.TypeExpression) ?Ast.ScalarType {
    const element = elementType(type_expr) orelse return null;
    return switch (element) {
        .scalar => |scalar| scalar,
        else => null,
    };
}

pub fn isContainer(type_expr: Ast.TypeExpression) bool {
    return switch (type_expr) {
        .array, .matrix => true,
        .scalar => false,
    };
}

pub fn elementType(type_expr: Ast.TypeExpression) ?Ast.TypeExpression {
    return switch (type_expr) {
        .array => |child| child.*,
        .matrix => |child| child.*,
        .scalar => null,
    };
}

const std = @import("std");
