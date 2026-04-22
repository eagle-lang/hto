const std = @import("std");

const constants = @import("../tokens/constants.zig");
const tokens = @import("../tokens/tokens.zig");

pub const AST = @This();

const Devices = constants.Devices;
const Token = tokens.Token;
const TokenKind = tokens.TokenKind;

/// Expression represent a basic expression in HTO
pub const Expression = struct {
    _token: Token,
    _kind: TokenKind,

    // _allocator: std.mem.Allocator,

    // pub fn Init(allocator: std.mem.Allocator, token: Token, kind: TokenKind) !*Expression {
    //     const expression = try allocator.create(Expression);
    //     expression.* = .{ ._token = token, .kind = kind };
    // }

    pub fn Literal(self: Expression) []const u8 {
        return self._token.Raw;
    }

    pub fn Kind(self: Expression) TokenKind {
        return self._kind;
    }
};

/// PipelineExpression represent the pipeline ast
pub const PipelineExpression = struct {
    _name: Expression,
    _dependencies: std.SinglyLinkedList(Expression),

    pub fn Init() *PipelineExpression {}
};

/// TaskExpression represent the task ast
pub const TaskExpression = struct {
    _name: ?*Expression = null,
    _args: ?[]*Expression = null,
    _return: ?*Expression = null,
    _device_hint: ?*Devices = null,
    _fallback_device: ?*Devices = null,
    _depends_on: ?*Expression = null,

    // _allocator: std.mem.Allocator,

    // pub fn Init(allocator: std.mem.Allocator) !*TaskExpression {
    //     const task_expression = try allocator.create(TaskExpression);
    //     return task_expression;
    // }

};

const ASTNode = enum {
    MapExpression,
    TileExpression,
    PipelineExpression,
};
