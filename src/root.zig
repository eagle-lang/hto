const std = @import("std");

const Lexer = @import("./lexer/lexer.zig").Lexer;

// Thoughts: I should use ArenaAllocator when initializing the Lexer,Parser, IR and other modules
// so that when we exit the program we can deinit at once

pub fn Run() !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    const allocator = arena.allocator();
    defer arena.deinit();

    const source = try open_read_file(allocator);

    // create the lexer.
    const scanner = try Lexer.Init(allocator, source);

    // dump read text
    const tokens = try scanner.Scan();
    _ = tokens; // autofix
    // for (tokens.items) |token| {
    //     std.debug.print("token={s}\n", .{token.kind.Symbol()});
    // }
}

fn open_read_file(allocator: std.mem.Allocator) ![]u8 {
    // open the hto file
    const file = try std.fs.cwd().openFile("src/examples/first.hto", .{ .mode = .read_only });
    defer file.close();

    // read file contents into buffer
    const text = try file.readToEndAlloc(allocator, 1024 * 1024);

    return text;
}
