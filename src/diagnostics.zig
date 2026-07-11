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
};
