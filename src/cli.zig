const std = @import("std");

pub const Invocation = union(enum) {
    help,
    check: []const u8,
    inspect: []const u8,
};

pub const ParseError = error{InvalidArguments};

/// Parses the small stable command surface. A lone file path remains shorthand
/// for `hto check <file>` so existing development commands keep working.
pub fn parse(args: []const []const u8) ParseError!Invocation {
    if (args.len == 2) {
        if (std.mem.eql(u8, args[1], "--help") or std.mem.eql(u8, args[1], "-h")) return .help;
        return .{ .check = args[1] };
    }
    if (args.len == 3) {
        if (std.mem.eql(u8, args[1], "check")) return .{ .check = args[2] };
        if (std.mem.eql(u8, args[1], "inspect")) return .{ .inspect = args[2] };
    }
    return ParseError.InvalidArguments;
}

pub fn writeUsage(writer: *std.Io.Writer) std.Io.Writer.Error!void {
    try writer.writeAll(
        \\Usage:
        \\  hto check <source.hto>    Validate a program
        \\  hto inspect <source.hto>  Print its buffer-aware task graph
        \\  hto <source.hto>          Shorthand for `hto check`
        \\
    );
}

test "CLI parses check, inspect, and shorthand commands" {
    const testing = std.testing;
    const inspect = try parse(&.{ "hto", "inspect", "program.hto" });
    try testing.expectEqualStrings("program.hto", inspect.inspect);
    const shorthand = try parse(&.{ "hto", "program.hto" });
    try testing.expectEqualStrings("program.hto", shorthand.check);
    try testing.expectError(ParseError.InvalidArguments, parse(&.{"hto"}));
}
