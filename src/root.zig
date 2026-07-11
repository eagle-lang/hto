const std = @import("std");

const Lexer = @import("./lexer/lexer.zig").Lexer;
const Parser = @import("./parser/parser.zig").Parser;
const GraphIR = @import("./ir/tir.zig");
const GraphPrinter = @import("./ir/printer.zig");
const Analyzer = @import("./semantic/analyzer.zig").Analyzer;
const Cli = @import("./cli.zig");

const log = std.log.scoped(.root);

// Public module handles make the compiler phases available to embedders and
// ensure their unit tests are discovered by `zig build test`.
pub const diagnostics = @import("./diagnostics.zig");
pub const tokens = @import("./tokens/tokens.zig");
pub const lexer = @import("./lexer/lexer.zig");
pub const ast = @import("./ast/ast.zig");
pub const parser = @import("./parser/parser.zig");
pub const graph_ir = @import("./ir/tir.zig");
pub const semantic = @import("./semantic/analyzer.zig");
pub const cli = @import("./cli.zig");
pub const graph_printer = @import("./ir/printer.zig");

pub fn Run(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(allocator);
    var stdout_buffer: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buffer);

    const invocation = Cli.parse(args) catch |err| {
        try Cli.writeUsage(&stdout.interface);
        try stdout.flush();
        return err;
    };
    if (invocation == .help) {
        try Cli.writeUsage(&stdout.interface);
        try stdout.flush();
        return;
    }

    const path = switch (invocation) {
        .check => |value| value,
        .inspect => |value| value,
        .help => unreachable,
    };
    const source = try readFile(init.io, allocator, path);

    // create the lexer.
    const scanner = try Lexer.init(allocator, source);
    const syntax_parser = try Parser.init(allocator, scanner);
    const program = try syntax_parser.parse();

    var reporter = try diagnostics.Reporter.init(allocator);
    var analyzer = Analyzer.init(allocator, &reporter);
    if (!try analyzer.analyze(program)) {
        reporter.render(path, source);
        return error.SemanticAnalysisFailed;
    }

    var builder = GraphIR.Builder.init(allocator);
    const graph = try builder.lowerProgram(program);

    switch (invocation) {
        .check => try stdout.interface.print("checked {s}: {d} task(s), {d} buffer(s), {d} pipeline(s)\n", .{
            path, graph.tasks.len, graph.buffers.len, graph.pipelines.len,
        }),
        .inspect => try GraphPrinter.render(graph, &stdout.interface),
        .help => unreachable,
    }
    try stdout.flush();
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
    _ = semantic;
    _ = cli;
    _ = graph_printer;
}
