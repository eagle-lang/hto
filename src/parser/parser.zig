const std = @import("std");
const Lexer = @import("../lexer/lexer.zig").Lexer;

pub const Parser = struct {
    _lexer: Lexer,

    _allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator, lexer: *const Lexer) Parser {
        return Parser{
            ._allocator = allocator,
            ._lexer = lexer,
        };
    }
};
