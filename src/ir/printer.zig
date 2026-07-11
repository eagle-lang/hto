const std = @import("std");
const GraphIR = @import("tir.zig");

/// Prints Graph IR using source-level names instead of internal numeric IDs.
/// The output is deliberately plain text so it is useful in terminals, reports,
/// tests, and future compiler debugging scripts.
pub fn render(graph: GraphIR.ProgramIR, writer: *std.Io.Writer) std.Io.Writer.Error!void {
    try writer.writeAll("External buffers: ");
    var external_count: usize = 0;
    for (graph.buffers) |buffer| {
        if (buffer.producer != null) continue;
        if (external_count != 0) try writer.writeAll(", ");
        try writer.writeAll(buffer.name);
        external_count += 1;
    }
    if (external_count == 0) try writer.writeAll("none");
    try writer.writeAll("\n\n");

    for (graph.tasks, 0..) |task, index| {
        try writer.print("Task {s}\n", .{task.name});
        if (task.inputs.len == 1) {
            try writer.writeAll("  input:   ");
        } else {
            try writer.writeAll("  inputs:  ");
        }
        if (task.inputs.len == 0) {
            try writer.writeAll("none");
        } else {
            for (task.inputs, 0..) |buffer_id, input_index| {
                if (input_index != 0) try writer.writeAll(", ");
                try writer.writeAll(graph.bufferById(buffer_id).name);
            }
        }
        try writer.writeAll("\n");
        if (task.output) |buffer_id| {
            try writer.print("  output:  {s}\n", .{graph.bufferById(buffer_id).name});
        }
        if (index + 1 != graph.tasks.len) try writer.writeAll("\n");
    }

    var dependency_count: usize = 0;
    for (graph.pipelines) |pipeline| dependency_count += pipeline.dependencies.len;
    if (graph.tasks.len != 0) try writer.writeAll("\n");
    try writer.writeAll(if (dependency_count == 1) "Dependency\n" else "Dependencies\n");
    if (dependency_count == 0) {
        try writer.writeAll("  none\n");
        return;
    }
    for (graph.pipelines) |pipeline| {
        for (pipeline.dependencies) |dependency| {
            const predecessor = graph.taskById(dependency.predecessor);
            const successor = graph.taskById(dependency.successor);
            const buffer = graph.bufferById(dependency.buffer);
            try writer.print("  {s} --{s}--> {s}\n", .{ predecessor.name, buffer.name, successor.name });
        }
    }
}

const testing = std.testing;

test "Graph printer renders external buffers, tasks, and dependencies" {
    const Ast = @import("../ast/ast.zig");
    const Lexer = @import("../lexer/lexer.zig").Lexer;
    const Parser = @import("../parser/parser.zig").Parser;

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const source =
        "task vec_add(a: array<f32>, b: array<f32>) -> output: array<f32> @gpu { map(a, b) using add -> output; } " ++
        "task save(result: array<f32>) @cpu {} pipeline vector_addition { vec_add -> save }";
    const lexer = try Lexer.init(allocator, source);
    const parser = try Parser.init(allocator, lexer);
    const program: Ast.Program = try parser.parse();
    var builder = GraphIR.Builder.init(allocator);
    const graph = try builder.lowerProgram(program);

    var output: std.Io.Writer.Allocating = .init(testing.allocator);
    defer output.deinit();
    try render(graph, &output.writer);

    try testing.expectEqualStrings(
        \\External buffers: a, b
        \\
        \\Task vec_add
        \\  inputs:  a, b
        \\  output:  output
        \\
        \\Task save
        \\  input:   output
        \\
        \\Dependency
        \\  vec_add --output--> save
        \\
    , output.written());
}
