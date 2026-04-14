const std = @import("std");
const hto = @import("hto");

pub fn main() !void {
    hto.Run() catch |err| {
        std.debug.print("error={}\n", .{err});
    };
}
