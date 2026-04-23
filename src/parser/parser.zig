const std = @import("std");

const Lexer = @import("../lexer/lexer.zig").Lexer;
const TToken = @import("../tokens/tokens.zig").TToken;
const Ast = @import("../ast/ast.zig");

const log = std.log.scoped(.parser);

const TokenKind = TToken.TokenKind;
const Token = TToken.Token;

// expressions
const TaskExpression = Ast.TaskExpression;
const Expression = Ast.Expression;
const PipelineExpression = Ast.Expression;

pub const ParseErrors = error{UnexpectedToken};

pub const Parser = struct {
    _tokens: ?std.ArrayList(Token),
    _currToken: ?Token,
    _nextToken: ?Token,

    _currCursor: u8,
    _nextCursosr: u8,

    _allocator: std.mem.Allocator,

    pub fn Init(allocator: std.mem.Allocator, lexer: *Lexer) !*Parser {
        const parser = try allocator.create(Parser);
        const lexems = try lexer.scan();

        parser.* = .{
            ._tokens = lexems,
            ._nextToken = null,
            ._currToken = null,

            ._currCursor = 0,
            ._nextCursosr = 1,

            ._allocator = allocator,
        };

        // parser.next();
        // parser.next();

        return parser;
    }

    pub fn Parse(self: *Parser) !void {
        for (self._tokens.?.items) |token| {
            std.debug.print("token= {any}\n", .{token.Kind()});
        }
    }

    /// parse_task_expression parses a task expression and validates that
    /// the tokens make a complete task expression.
    ///
    /// It returns a `ParseErrors` on error or `void` on succesfful parsing.
    fn parse_task_expression(self: *Parser) ParseErrors!void {
        _ = self; // autofix
        // const taskExpr = TaskExpression{};
        // self.next();

        // self.next();

        // if (self._currToken.?.Kind() != .RightParenthesis) {
        //     log.err("unexpectedToken. expected={any} got={any}", .{ TokenKind.RightParenthesis, self._currToken.?.Kind() });
        //     return ParseErrors.UnexpectedToken;
        // }
        // self.next();

        // // parse task arguements
        // while (self._nextToken.?.Kind() != .LeftParenthesis) {
        //     self.next();
        // }
    }

    fn next(self: *Parser) void {
        // if the next token is EOF, then we are done just return
        // if (self._nextToken != null and self._nextToken.?.Kind() == .EOF) {
        //     return;
        // }

        // move the current token forward
        self._currToken = self._tokens.?.items[self._currCursor];
        self._nextToken = self._tokens.?.items[self._nextCursosr];

        // move the cursors forward
        self._currCursor = self._nextCursosr;
        self._nextCursosr += 1;
    }
};
