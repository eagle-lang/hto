const std = @import("std");
const Lexer = @import("../lexer/lexer.zig").Lexer;

pub const Parser = struct {
    _lexer: Lexer,

    _allocator: std.mem.Allocator,

    pub fn Init(allocator: std.mem.Allocator, lexer: *Lexer) !*Parser {
        const parser = try allocator.create(Parser);
        parser.* = .{
            ._allocator = allocator,
            ._lexer = lexer,
        };
        return parser;
    }

    pub fn parse(self: *const Parser) !void {
        const tokens = try self._lexer.Scan();

        for (tokens.items) |token| {
            std.debug.print("token={}", .{token.kind.Symbol()});
        }
    }
};
