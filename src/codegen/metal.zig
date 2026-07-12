const std = @import("std");
const KernelIR = @import("../ir/kernel.zig");

/// Emits Metal Shading Language from the same Kernel IR consumed by LLVM.
/// Runtime compilation is used because Command Line Tools installations do not
/// ship the offline `metal`/`metallib` utilities.
pub fn render(program: KernelIR.Program, writer: *std.Io.Writer) !void {
    try writer.writeAll(
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\
    );
    for (program.kernels) |kernel| {
        switch (kernel.kind) {
            .map => try renderMap(kernel, writer),
            .reduce => try renderReduction(kernel, writer),
        }
        try writer.writeAll("\n");
    }
}

fn renderMap(kernel: KernelIR.Kernel, writer: *std.Io.Writer) !void {
    try writer.print("kernel void {s}(\n", .{kernel.name});
    for (kernel.inputs, 0..) |input, index| {
        try writer.print("    device const float* {s} [[buffer({d})]],\n", .{ input.name, index });
    }
    try writer.print("    device float* {s} [[buffer({d})]],\n", .{ kernel.output.name, kernel.inputs.len });
    try writer.print("    constant ulong& length [[buffer({d})]],\n", .{kernel.inputs.len + 1});
    try writer.writeAll("    uint index [[thread_position_in_grid]]) {\n");
    try writer.writeAll("    if (index >= length) return;\n");
    try writer.print("    {s}[index] = ", .{kernel.output.name});
    switch (kernel.opcode) {
        .identity => try writer.print("{s}[index]", .{kernel.inputs[0].name}),
        .square => try writer.print("{s}[index] * {s}[index]", .{ kernel.inputs[0].name, kernel.inputs[0].name }),
        .add => try writer.print("{s}[index] + {s}[index]", .{ kernel.inputs[0].name, kernel.inputs[1].name }),
        .multiply => try writer.print("{s}[index] * {s}[index]", .{ kernel.inputs[0].name, kernel.inputs[1].name }),
        .sum => return error.InvalidMetalKernel,
    }
    try writer.writeAll(";\n}\n");
}

fn renderReduction(kernel: KernelIR.Kernel, writer: *std.Io.Writer) !void {
    if (kernel.opcode != .sum or kernel.inputs.len != 1) return error.InvalidMetalKernel;
    try writer.print(
        \\kernel void {s}(
        \\    device const float* {s} [[buffer(0)]],
        \\    device float* {s} [[buffer(1)]],
        \\    constant ulong& length [[buffer(2)]],
        \\    uint lane [[thread_index_in_threadgroup]],
        \\    uint3 group_shape [[threads_per_threadgroup]]) {{
        \\    threadgroup float partial_sums[256];
        \\    const uint group_width = group_shape.x;
        \\    float local_sum = 0.0f;
        \\    for (ulong i = lane; i < length; i += group_width) {{
        \\        local_sum += {s}[i];
        \\    }}
        \\    partial_sums[lane] = local_sum;
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    for (uint offset = group_width >> 1; offset > 0; offset >>= 1) {{
        \\        if (lane < offset) partial_sums[lane] += partial_sums[lane + offset];
        \\        threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    }}
        \\    if (lane == 0) {s}[0] = partial_sums[0];
        \\}}
        \\
    , .{ kernel.name, kernel.inputs[0].name, kernel.output.name, kernel.inputs[0].name, kernel.output.name });
}

const testing = std.testing;

test "Metal backend emits vector addition MSL" {
    const inputs = [_]KernelIR.Parameter{
        .{ .name = "a", .type = .f32_array },
        .{ .name = "b", .type = .f32_array },
    };
    const kernels = [_]KernelIR.Kernel{.{
        .name = "vec_add",
        .kind = .map,
        .opcode = .add,
        .inputs = &inputs,
        .output = .{ .name = "output", .type = .f32_array },
    }};
    var output: std.Io.Writer.Allocating = .init(testing.allocator);
    defer output.deinit();
    try render(.{ .kernels = &kernels }, &output.writer);
    try testing.expect(std.mem.indexOf(u8, output.written(), "kernel void vec_add") != null);
    try testing.expect(std.mem.indexOf(u8, output.written(), "a[index] + b[index]") != null);
    try testing.expect(std.mem.indexOf(u8, output.written(), "thread_position_in_grid") != null);
}

test "Metal backend emits a barrier-safe parallel sum reduction" {
    const inputs = [_]KernelIR.Parameter{.{ .name = "values", .type = .f32_array }};
    const kernels = [_]KernelIR.Kernel{.{
        .name = "sum_values",
        .kind = .reduce,
        .opcode = .sum,
        .inputs = &inputs,
        .output = .{ .name = "total", .type = .f32_scalar },
    }};
    var output: std.Io.Writer.Allocating = .init(testing.allocator);
    defer output.deinit();
    try render(.{ .kernels = &kernels }, &output.writer);
    const source = output.written();
    try testing.expect(std.mem.indexOf(u8, source, "threadgroup float partial_sums[256]") != null);
    try testing.expect(std.mem.indexOf(u8, source, "thread_index_in_threadgroup") != null);
    try testing.expect(std.mem.indexOf(u8, source, "threadgroup_barrier") != null);
    try testing.expect(std.mem.indexOf(u8, source, "lane == 0") != null);
}
