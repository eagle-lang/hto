const std = @import("std");
const log = std.log.scoped(.root);

const Lexer = @import("./lexer/lexer.zig").Lexer;
const Parser = @import("./parser/parser.zig").Parser;

// Thoughts: I should use ArenaAllocator when initializing the Lexer,Parser, IR and other modules
// so that when we exit the program we can deinit at once

pub fn Run() !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    const allocator = arena.allocator();
    defer arena.deinit();

    const source = try open_read_file(allocator);

    // create the lexer.
    const scanner = try Lexer.Init(allocator, source);
    // const parser = try Parser.Init(allocator, scanner);
    // _ = parser; // autofix

    // dump read text
    const tokens = try scanner.Scan();
    for (tokens.items) |token| {
        log.info("token={any}", .{token.kind});
    }
}

fn open_read_file(allocator: std.mem.Allocator) ![]u8 {
    // open the hto file
    const file = try std.fs.cwd().openFile("src/examples/first.hto", .{ .mode = .read_only });
    defer file.close();

    // read file contents into buffer
    const text = try file.readToEndAlloc(allocator, 1024 * 1024);

    return text;
}
