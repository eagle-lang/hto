const std = @import("std");
const hto = @import("hto");

pub fn main(init: std.process.Init) !void {
    hto.Run(init) catch |err| {
        var stderr_buffer: [1024]u8 = undefined;
        var stderr = std.Io.File.stderr().writer(init.io, &stderr_buffer);
        hto.cli.writeError(&stderr.interface, err) catch {};
        stderr.flush() catch {};
        std.process.exit(hto.cli.exitCode(err));
    };
}
