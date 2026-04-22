const std = @import("std");
const hto = @import("hto");

const log = std.log.scoped(.main);

pub fn main(init: std.process.Init) !void {
    hto.Run(init) catch |err| {
        log.err("error = {s}\n", .{@errorName(err)});
        std.process.exit(100);
    };
}
