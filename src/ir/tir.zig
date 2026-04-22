const std = @import("std");

pub const TaskIR = struct {
    pub fn Init(allocator: std.mem.Allocator) *TaskIR {
        const tir = try allocator.create(TaskIR);

        return tir;
    }
};
