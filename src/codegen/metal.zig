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
            .matmul => try renderMatmul(kernel, writer),
            .stencil => try renderStencil(kernel, writer),
            .fused_map => try renderFusedMap(kernel, writer),
        }
        try writer.writeAll("\n");
    }
}

fn renderMap(kernel: KernelIR.Kernel, writer: *std.Io.Writer) !void {
    const type_name = try metalScalarName(kernel.output.type.scalar);
    try writer.print("kernel void {s}(\n", .{kernel.name});
    for (kernel.inputs, 0..) |input, index| {
        if (input.type.scalar != kernel.output.type.scalar or !input.type.isContainer())
            return error.InvalidMetalKernel;
        try writer.print("    device const {s}* {s} [[buffer({d})]],\n", .{ type_name, input.name, index });
    }
    try writer.print("    device {s}* {s} [[buffer({d})]],\n", .{ type_name, kernel.output.name, kernel.inputs.len });
    try writer.print("    constant ulong& length [[buffer({d})]],\n", .{kernel.inputs.len + 1});
    try writer.writeAll("    uint index [[thread_position_in_grid]]) {\n");
    try writer.writeAll("    if (index >= length) return;\n");
    try writer.print("    {s}[index] = ", .{kernel.output.name});
    switch (kernel.opcode) {
        .identity => try writer.print("{s}[index]", .{kernel.inputs[0].name}),
        .square => try writer.print("{s}[index] * {s}[index]", .{ kernel.inputs[0].name, kernel.inputs[0].name }),
        .add => try writer.print("{s}[index] + {s}[index]", .{ kernel.inputs[0].name, kernel.inputs[1].name }),
        .multiply => try writer.print("{s}[index] * {s}[index]", .{ kernel.inputs[0].name, kernel.inputs[1].name }),
        .sum, .box_blur_3x3 => return error.InvalidMetalKernel,
        .matmul => return error.InvalidMetalKernel,
        .fused => return error.InvalidMetalKernel,
    }
    try writer.writeAll(";\n}\n");
}

fn renderStencil(kernel: KernelIR.Kernel, writer: *std.Io.Writer) !void {
    if (kernel.opcode != .box_blur_3x3 or kernel.inputs.len != 1 or
        kernel.inputs[0].type.container != .matrix or kernel.output.type.container != .matrix or
        kernel.inputs[0].type.scalar != .f32 or kernel.output.type.scalar != .f32)
        return error.InvalidMetalKernel;
    try writer.print(
        \\kernel void {s}(
        \\    device const float* {s} [[buffer(0)]],
        \\    device float* {s} [[buffer(1)]],
        \\    constant ulong& rows [[buffer(2)]],
        \\    constant ulong& columns [[buffer(3)]],
        \\    uint2 position [[thread_position_in_grid]]) {{
        \\    const long column = position.x;
        \\    const long row = position.y;
        \\    if (row >= long(rows) || column >= long(columns)) return;
        \\    float total = 0.0f;
        \\    for (long dy = -1; dy <= 1; ++dy) {{
        \\        for (long dx = -1; dx <= 1; ++dx) {{
        \\            const ulong y = ulong(clamp(row + dy, 0l, long(rows) - 1));
        \\            const ulong x = ulong(clamp(column + dx, 0l, long(columns) - 1));
        \\            total += {s}[y * columns + x];
        \\        }}
        \\    }}
        \\    {s}[ulong(row) * columns + ulong(column)] = total / 9.0f;
        \\}}
        \\
    , .{ kernel.name, kernel.inputs[0].name, kernel.output.name, kernel.inputs[0].name, kernel.output.name });
}

fn renderFusedMap(kernel: KernelIR.Kernel, writer: *std.Io.Writer) !void {
    const fused = kernel.fused_map orelse return error.InvalidMetalKernel;
    if (kernel.opcode != .fused or kernel.inputs.len == 0 or kernel.inputs.len > 2 or fused.steps.len < 2)
        return error.InvalidMetalKernel;
    const type_name = try metalScalarName(kernel.output.type.scalar);
    try writer.print("kernel void {s}(\n", .{kernel.name});
    for (kernel.inputs, 0..) |input, index| {
        if (!input.type.isContainer() or input.type.scalar != kernel.output.type.scalar)
            return error.InvalidMetalKernel;
        try writer.print("    device const {s}* {s} [[buffer({d})]],\n", .{ type_name, input.name, index });
    }
    try writer.print("    device {s}* {s} [[buffer({d})]],\n", .{ type_name, kernel.output.name, kernel.inputs.len });
    try writer.print("    constant ulong& length [[buffer({d})]],\n", .{kernel.inputs.len + 1});
    try writer.writeAll("    uint index [[thread_position_in_grid]]) {\n");
    try writer.writeAll("    if (index >= length) return;\n");
    for (fused.steps, 0..) |step, step_index| {
        if (step.sources.len == 0) return error.InvalidMetalKernel;
        try writer.print("    {s} fused_{d} = ", .{ type_name, step_index });
        try writeFusedSource(kernel, step.sources[0], step_index, writer);
        switch (step.opcode) {
            .identity => {},
            .square => {
                try writer.writeAll(" * ");
                try writeFusedSource(kernel, step.sources[0], step_index, writer);
            },
            .add, .multiply => {
                if (step.sources.len != 2) return error.InvalidMetalKernel;
                try writer.writeAll(if (step.opcode == .add) " + " else " * ");
                try writeFusedSource(kernel, step.sources[1], step_index, writer);
            },
            else => return error.InvalidMetalKernel,
        }
        try writer.writeAll(";\n");
    }
    try writer.print("    {s}[index] = fused_{d};\n", .{ kernel.output.name, fused.steps.len - 1 });
    try writer.writeAll("}\n");
}

fn writeFusedSource(
    kernel: KernelIR.Kernel,
    source: @import("../ir/tir.zig").FusedValueSource,
    completed_steps: usize,
    writer: *std.Io.Writer,
) !void {
    switch (source) {
        .input => |index| {
            if (index >= kernel.inputs.len) return error.InvalidMetalKernel;
            try writer.print("{s}[index]", .{kernel.inputs[index].name});
        },
        .step => |index| {
            if (index >= completed_steps) return error.InvalidMetalKernel;
            try writer.print("fused_{d}", .{index});
        },
    }
}

fn renderMatmul(kernel: KernelIR.Kernel, writer: *std.Io.Writer) !void {
    if (kernel.opcode != .matmul or kernel.inputs.len != 2 or
        kernel.inputs[0].type.container != .matrix or kernel.inputs[1].type.container != .matrix or
        kernel.output.type.container != .matrix or
        kernel.inputs[0].type.scalar != kernel.inputs[1].type.scalar or
        kernel.inputs[0].type.scalar != kernel.output.type.scalar)
        return error.InvalidMetalKernel;
    const type_name = try metalScalarName(kernel.output.type.scalar);
    try writer.print(
        \\kernel void {s}(
        \\    device const {s}* {s} [[buffer(0)]],
        \\    device const {s}* {s} [[buffer(1)]],
        \\    device {s}* {s} [[buffer(2)]],
        \\    constant ulong& rows [[buffer(3)]],
        \\    constant ulong& inner [[buffer(4)]],
        \\    constant ulong& columns [[buffer(5)]],
        \\    uint2 position [[thread_position_in_grid]]) {{
        \\    const ulong column = position.x;
        \\    const ulong row = position.y;
        \\    if (row >= rows || column >= columns) return;
        \\    {s} total = 0;
        \\    for (ulong k = 0; k < inner; ++k) {{
        \\        total += {s}[row * inner + k] * {s}[k * columns + column];
        \\    }}
        \\    {s}[row * columns + column] = total;
        \\}}
        \\
    , .{
        kernel.name,
        type_name,
        kernel.inputs[0].name,
        type_name,
        kernel.inputs[1].name,
        type_name,
        kernel.output.name,
        type_name,
        kernel.inputs[0].name,
        kernel.inputs[1].name,
        kernel.output.name,
    });
}

fn renderReduction(kernel: KernelIR.Kernel, writer: *std.Io.Writer) !void {
    if (kernel.opcode != .sum or kernel.inputs.len != 1) return error.InvalidMetalKernel;
    const type_name = try metalScalarName(kernel.output.type.scalar);
    const accumulator_type = try metalAccumulatorName(kernel.output.type.scalar);
    try writer.print(
        \\kernel void {s}(
        \\    device const {s}* {s} [[buffer(0)]],
        \\    device {s}* {s} [[buffer(1)]],
        \\    constant ulong& length [[buffer(2)]],
        \\    uint lane [[thread_index_in_threadgroup]],
        \\    uint3 group_shape [[threads_per_threadgroup]]) {{
        \\    threadgroup {s} partial_sums[256];
        \\    const uint group_width = group_shape.x;
        \\    {s} local_sum = 0;
        \\    for (ulong i = lane; i < length; i += group_width) {{
        \\        local_sum += {s}({s}[i]);
        \\    }}
        \\    partial_sums[lane] = local_sum;
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    for (uint offset = group_width >> 1; offset > 0; offset >>= 1) {{
        \\        if (lane < offset) partial_sums[lane] += partial_sums[lane + offset];
        \\        threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    }}
        \\    if (lane == 0) {s}[0] = {s}(partial_sums[0]);
        \\}}
        \\
    , .{
        kernel.name,
        type_name,
        kernel.inputs[0].name,
        type_name,
        kernel.output.name,
        accumulator_type,
        accumulator_type,
        accumulator_type,
        kernel.inputs[0].name,
        kernel.output.name,
        type_name,
    });
}

fn metalScalarName(scalar: @import("../ast/ast.zig").ScalarType) ![]const u8 {
    return switch (scalar) {
        .i32 => "int",
        .u32 => "uint",
        .f32 => "float",
        else => error.UnsupportedMetalScalar,
    };
}

fn metalAccumulatorName(scalar: @import("../ast/ast.zig").ScalarType) ![]const u8 {
    return switch (scalar) {
        .i32 => "long",
        .u32 => "ulong",
        .f32 => "float",
        else => error.UnsupportedMetalScalar,
    };
}

const testing = std.testing;

test "Metal backend emits vector addition MSL" {
    const inputs = [_]KernelIR.Parameter{
        .{ .name = "a", .type = .{ .scalar = .f32, .container = .array }, .shape = .dynamic_array },
        .{ .name = "b", .type = .{ .scalar = .f32, .container = .array }, .shape = .dynamic_array },
    };
    const kernels = [_]KernelIR.Kernel{.{
        .name = "vec_add",
        .kind = .map,
        .opcode = .add,
        .inputs = &inputs,
        .output = .{ .name = "output", .type = .{ .scalar = .f32, .container = .array }, .shape = .dynamic_array },
    }};
    var output: std.Io.Writer.Allocating = .init(testing.allocator);
    defer output.deinit();
    try render(.{ .kernels = &kernels }, &output.writer);
    try testing.expect(std.mem.indexOf(u8, output.written(), "kernel void vec_add") != null);
    try testing.expect(std.mem.indexOf(u8, output.written(), "a[index] + b[index]") != null);
    try testing.expect(std.mem.indexOf(u8, output.written(), "thread_position_in_grid") != null);
}

test "Metal backend emits a barrier-safe parallel sum reduction" {
    const inputs = [_]KernelIR.Parameter{.{
        .name = "values",
        .type = .{ .scalar = .f32, .container = .array },
        .shape = .dynamic_array,
    }};
    const kernels = [_]KernelIR.Kernel{.{
        .name = "sum_values",
        .kind = .reduce,
        .opcode = .sum,
        .inputs = &inputs,
        .output = .{ .name = "total", .type = .{ .scalar = .f32, .container = .scalar }, .shape = .scalar },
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

test "Metal integer reduction uses a wide accumulator before truncation" {
    const inputs = [_]KernelIR.Parameter{.{
        .name = "values",
        .type = .{ .scalar = .i32, .container = .array },
        .shape = .dynamic_array,
    }};
    const kernels = [_]KernelIR.Kernel{.{
        .name = "sum_i32",
        .kind = .reduce,
        .opcode = .sum,
        .inputs = &inputs,
        .output = .{ .name = "total", .type = .{ .scalar = .i32, .container = .scalar }, .shape = .scalar },
    }};
    var output: std.Io.Writer.Allocating = .init(testing.allocator);
    defer output.deinit();
    try render(.{ .kernels = &kernels }, &output.writer);
    const source = output.written();
    try testing.expect(std.mem.indexOf(u8, source, "threadgroup long partial_sums[256]") != null);
    try testing.expect(std.mem.indexOf(u8, source, "local_sum += long(values[i])") != null);
    try testing.expect(std.mem.indexOf(u8, source, "total[0] = int(partial_sums[0])") != null);
}

test "Metal backend emits two-dimensional matrix multiplication" {
    const inputs = [_]KernelIR.Parameter{
        .{ .name = "a", .type = .{ .scalar = .f32, .container = .matrix }, .shape = .{ .matrix = .{ .rows = .{ .constant = 2 }, .columns = .{ .constant = 3 } } } },
        .{ .name = "b", .type = .{ .scalar = .f32, .container = .matrix }, .shape = .{ .matrix = .{ .rows = .{ .constant = 3 }, .columns = .{ .constant = 4 } } } },
    };
    const kernels = [_]KernelIR.Kernel{.{
        .name = "multiply",
        .kind = .matmul,
        .opcode = .matmul,
        .inputs = &inputs,
        .output = .{ .name = "out", .type = .{ .scalar = .f32, .container = .matrix }, .shape = .{ .matrix = .{ .rows = .{ .constant = 2 }, .columns = .{ .constant = 4 } } } },
    }};
    var output: std.Io.Writer.Allocating = .init(testing.allocator);
    defer output.deinit();
    try render(.{ .kernels = &kernels }, &output.writer);
    const source = output.written();
    try testing.expect(std.mem.indexOf(u8, source, "uint2 position [[thread_position_in_grid]]") != null);
    try testing.expect(std.mem.indexOf(u8, source, "row * inner + k") != null);
    try testing.expect(std.mem.indexOf(u8, source, "k * columns + column") != null);
}

test "Metal backend emits a fused add-square expression" {
    const inputs = [_]KernelIR.Parameter{
        .{ .name = "a", .type = .{ .scalar = .f32, .container = .array }, .shape = .dynamic_array },
        .{ .name = "b", .type = .{ .scalar = .f32, .container = .array }, .shape = .dynamic_array },
    };
    const add_sources = [_]@import("../ir/tir.zig").FusedValueSource{ .{ .input = 0 }, .{ .input = 1 } };
    const square_sources = [_]@import("../ir/tir.zig").FusedValueSource{.{ .step = 0 }};
    const steps = [_]@import("../ir/tir.zig").FusedMapStep{
        .{ .opcode = .add, .sources = &add_sources },
        .{ .opcode = .square, .sources = &square_sources },
    };
    const kernels = [_]KernelIR.Kernel{.{
        .name = "add__square__fused",
        .kind = .fused_map,
        .opcode = .fused,
        .inputs = &inputs,
        .output = .{ .name = "out", .type = .{ .scalar = .f32, .container = .array }, .shape = .dynamic_array },
        .fused_map = .{ .steps = &steps },
    }};
    var output: std.Io.Writer.Allocating = .init(testing.allocator);
    defer output.deinit();
    try render(.{ .kernels = &kernels }, &output.writer);
    const source = output.written();
    try testing.expect(std.mem.indexOf(u8, source, "float fused_0 = a[index] + b[index]") != null);
    try testing.expect(std.mem.indexOf(u8, source, "float fused_1 = fused_0 * fused_0") != null);
}
