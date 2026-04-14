const std = @import("std");

pub const TaskGeneratedIR = struct {
    pub fn Init(allocator: std.mem.Allocator) *TaskGeneratedIR {
        const tgir = try allocator.create(TaskGeneratedIR);

        return tgir;
    }
};
