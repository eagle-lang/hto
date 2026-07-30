//! Stable, human-readable token stream inspection for compiler debugging and
//! teaching tools.

const std = @import("std");
const tokens = @import("tokens.zig");

pub fn render(stream: []const tokens.Token, writer: *std.Io.Writer) std.Io.Writer.Error!void {
    try writer.writeAll("Tokens\n");
    for (stream) |token| {
        const span = token.span();
        try writer.print("  {d}:{d} {s}", .{ span.line, span.column, @tagName(token.Kind()) });
        if (token.Literal().len != 0) try writer.print(" {s}", .{token.Literal()});
        try writer.writeByte('\n');
    }
}

test "token printer renders locations, kinds, and literals" {
    const testing = std.testing;
    const diagnostics = @import("../diagnostics.zig");
    const stream = [_]tokens.Token{
        tokens.Token.init(.Task, "task", diagnostics.Span{ .start = 0, .end = 4, .line = 1, .column = 1 }),
        tokens.Token.init(.{ .Identifier = "square" }, "square", diagnostics.Span{ .start = 5, .end = 11, .line = 1, .column = 6 }),
        tokens.Token.init(.EOF, "", diagnostics.Span{ .start = 11, .end = 11, .line = 1, .column = 12 }),
    };

    var output: std.Io.Writer.Allocating = .init(testing.allocator);
    defer output.deinit();
    try render(&stream, &output.writer);

    try testing.expectEqualStrings(
        \\Tokens
        \\  1:1 Task task
        \\  1:6 Identifier square
        \\  1:12 EOF
        \\
    , output.written());
}
