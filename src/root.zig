const std = @import("std");

const Lexer = @import("./lexer/lexer.zig").Lexer;
const Parser = @import("./parser/parser.zig").Parser;

const log = std.log.scoped(.root);

// Thoughts: I should use ArenaAllocator when initializing the Lexer,Parser, IR and other modules
// so that when we exit the program we can deinit at once

pub fn Run(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const source = try read_file(init.io, allocator);
    defer allocator.free(source);


    // create the lexer.
    const scanner = try Lexer.init(allocator, source);
    const parser = try Parser.Init(allocator, scanner);

    try parser.Parse();
}

//TODO: rework the file reading operation
fn read_file(io: std.Io, allocator: std.mem.Allocator) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, "../examples/vector_addition.hto", allocator, .unlimited);
}
