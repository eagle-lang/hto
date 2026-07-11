const std = @import("std");

pub const Span = struct {
    /// Byte offsets are used when slicing source; line and column are for users.
    start: usize,
    end: usize,
    line: usize,
    column: usize,

    pub fn length(self: Span) usize {
        return self.end - self.start;
    }
};

pub const DiagnosticKind = enum {
    err,
    warning,
};

pub const Diagnostic = struct {
    kind: DiagnosticKind,
    message: []const u8,
    span: ?Span = null,
};

pub const Reporter = struct {
    allocator: std.mem.Allocator,
    diagnostics: std.ArrayList(Diagnostic),

    pub fn init(allocator: std.mem.Allocator) !Reporter {
        return .{
            .allocator = allocator,
            .diagnostics = try std.ArrayList(Diagnostic).initCapacity(allocator, 0),
        };
    }

    pub fn deinit(self: *Reporter) void {
        self.diagnostics.deinit(self.allocator);
    }

    pub fn report(self: *Reporter, diagnostic: Diagnostic) !void {
        try self.diagnostics.append(self.allocator, diagnostic);
    }

    /// Semantic phases collect diagnostics rather than printing immediately,
    /// allowing one compiler run to report multiple independent source errors.
    pub fn hasErrors(self: *const Reporter) bool {
        for (self.diagnostics.items) |diagnostic| {
            if (diagnostic.kind == .err) return true;
        }

        return false;
    }

    /// Renders compact compiler-style diagnostics with the relevant source line.
    pub fn render(self: *const Reporter, path: []const u8, source: []const u8) void {
        for (self.diagnostics.items) |diagnostic| {
            const label = switch (diagnostic.kind) {
                .err => "error",
                .warning => "warning",
            };
            if (diagnostic.span) |span| {
                std.debug.print("{s}:{d}:{d}: {s}: {s}\n", .{
                    path, span.line, span.column, label, diagnostic.message,
                });
                const bounds = lineBounds(source, span.start);
                std.debug.print("  {s}\n  ", .{source[bounds.start..bounds.end]});
                var column: usize = 1;
                while (column < span.column) : (column += 1) std.debug.print(" ", .{});
                const caret_count = @max(@as(usize, 1), span.length());
                for (0..caret_count) |_| std.debug.print("^", .{});
                std.debug.print("\n", .{});
            } else {
                std.debug.print("{s}: {s}\n", .{ label, diagnostic.message });
            }
        }
    }
};

fn lineBounds(source: []const u8, position: usize) struct { start: usize, end: usize } {
    var start = @min(position, source.len);
    while (start > 0 and source[start - 1] != '\n') start -= 1;
    var end = @min(position, source.len);
    while (end < source.len and source[end] != '\n') end += 1;
    return .{ .start = start, .end = end };
}
