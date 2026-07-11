const std = @import("std");

const Lexer = @import("./lexer/lexer.zig").Lexer;
const Parser = @import("./parser/parser.zig").Parser;
const GraphIR = @import("./ir/tir.zig");

const log = std.log.scoped(.root);

// Public module handles make the compiler phases available to embedders and
// ensure their unit tests are discovered by `zig build test`.
pub const diagnostics = @import("./diagnostics.zig");
pub const tokens = @import("./tokens/tokens.zig");
pub const lexer = @import("./lexer/lexer.zig");
pub const ast = @import("./ast/ast.zig");
pub const parser = @import("./parser/parser.zig");
pub const graph_ir = @import("./ir/tir.zig");

// Thoughts: I should use ArenaAllocator when initializing the Lexer,Parser, IR and other modules
// so that when we exit the program we can deinit at once

pub fn Run(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(allocator);
    if (args.len != 2) {
        std.debug.print("usage: hto <source.hto>\n", .{});
        return error.InvalidArguments;
    }

    const source = try readFile(init.io, allocator, args[1]);

    // create the lexer.
    const scanner = try Lexer.init(allocator, source);
    const syntax_parser = try Parser.init(allocator, scanner);
    var builder = GraphIR.Builder.init(allocator);

    const program = try syntax_parser.parse();
    const graph = try builder.lowerProgram(program);

    std.debug.print("checked {s}: {d} task(s), {d} pipeline(s)\n", .{
        args[1], graph.tasks.len, graph.pipelines.len,
    });
}

fn readFile(io: std.Io, allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
}

test {
    _ = diagnostics;
    _ = tokens;
    _ = lexer;
    _ = ast;
    _ = parser;
    _ = graph_ir;
}
