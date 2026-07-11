const Ast = @import("../ast/ast.zig");

/// Structural type equality is sufficient while shapes are not yet part of the
/// language. Shape equality will extend this function in a later milestone.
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
