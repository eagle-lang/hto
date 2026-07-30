const std = @import("std");
const GraphIR = @import("../ir/tir.zig");
const Scheduler = @import("../scheduler/scheduler.zig");
const Cpu = @import("cpu.zig");
const Llvm = @import("llvm.zig");
const Metal = @import("metal.zig");
const Ast = @import("../ast/ast.zig");

pub const TaskTiming = struct {
    task: []const u8,
    device: Scheduler.Device,
    host_ns: u64,
    device_ns: u64,
};

pub const Residency = enum {
    uninitialized,
    host_only,
    gpu_only,
    synchronized,
};

pub const ResidencyMetrics = struct {
    metal_buffer_allocations: usize = 0,
    host_to_gpu_synchronizations: usize = 0,
    gpu_to_host_synchronizations: usize = 0,
    resident_gpu_input_reuses: usize = 0,
    buffer_allocation_ns: u64 = 0,
    host_to_gpu_ns: u64 = 0,
    gpu_to_host_ns: u64 = 0,
};

pub const Execution = struct {
    result: Cpu.Result,
    end_to_end_ns: u64,
    cpu_kernel_ns: u64,
    gpu_host_ns: u64,
    gpu_device_ns: u64,
    device_switches: usize,
    residency: ResidencyMetrics,
    task_timings: []TaskTiming,
};

const BufferState = struct {
    host: ?Cpu.Value = null,
    gpu: ?Metal.Buffer = null,
    residency: Residency = .uninitialized,
    element_count: usize = 0,
};

/// Runs a scheduler plan using AOT LLVM kernels for CPU assignments and one
/// reusable runtime-compiled Metal library for GPU assignments. Apple Silicon
/// uses unified memory, so transfer time is represented by observed Metal host
/// overhead and device-switch counts rather than fictitious PCIe copies.
pub fn execute(
    allocator: std.mem.Allocator,
    io: std.Io,
    graph: GraphIR.ProgramIR,
    inputs: []const Cpu.Input,
    plan: Scheduler.Plan,
    llvm_session: *Llvm.Session,
    metal_session: *Metal.Session,
) !Execution {
    if (graph.pipelines.len != 1) return error.ExpectedSinglePipeline;
    const pipeline = graph.pipelines[0];
    if (plan.assignments.len != pipeline.tasks.len) return error.InvalidSchedulePlan;

    const values = try allocator.alloc(?Cpu.Value, graph.buffers.len);
    @memset(values, null);
    const states = try allocator.alloc(BufferState, graph.buffers.len);
    for (states) |*state| state.* = .{};
    defer releaseMetalBuffers(states);
    try bindInputs(allocator, graph, pipeline, states, values, inputs);

    var timings = try std.ArrayList(TaskTiming).initCapacity(allocator, pipeline.tasks.len);
    var cpu_kernel_ns: u64 = 0;
    var gpu_host_ns: u64 = 0;
    var gpu_device_ns: u64 = 0;
    var residency_metrics: ResidencyMetrics = .{};
    const start = std.Io.Clock.Timestamp.now(io, .awake);

    for (pipeline.tasks, plan.assignments) |task_id, assignment| {
        if (task_id != assignment.task_id) return error.InvalidSchedulePlan;
        const task = graph.taskById(task_id);
        if (task.structured_body != null) {
            const output_id = task.output orelse return error.UnsupportedSourceTask;
            const output_index: usize = @intCast(output_id);
            switch (assignment.device) {
                .cpu => {
                    for (task.inputs) |buffer_id| try ensureHost(
                        allocator,
                        io,
                        graph,
                        buffer_id,
                        states,
                        values,
                        metal_session,
                        &residency_metrics,
                    );
                    const elapsed_ns = try llvm_session.runStructuredTask(allocator, graph, task, values);
                    if (states[output_index].gpu) |*gpu_buffer| gpu_buffer.deinit();
                    states[output_index].gpu = null;
                    states[output_index].host = values[output_index];
                    states[output_index].element_count = valueElementCount(values[output_index] orelse return error.MissingValue);
                    states[output_index].residency = .host_only;
                    cpu_kernel_ns += elapsed_ns;
                    try timings.append(allocator, .{ .task = task.name, .device = .cpu, .host_ns = elapsed_ns, .device_ns = elapsed_ns });
                },
                .gpu => {
                    const symbol = try allocator.dupeZ(u8, task.name);
                    const input_buffers = try allocator.alloc(Metal.Buffer, task.inputs.len);
                    for (task.inputs, input_buffers) |buffer_id, *input_buffer| {
                        input_buffer.* = try ensureGpu(io, buffer_id, states, metal_session, &residency_metrics);
                        const count = states[@intCast(buffer_id)].element_count;
                        if (resolvedShapeElementCount(graph.bufferById(buffer_id).shape)) |expected|
                            if (expected != count) return error.MismatchedLengths;
                    }
                    const length = resolvedShapeElementCount(graph.bufferById(output_id).shape) orelse return error.UnresolvedShape;
                    if (states[output_index].gpu) |*old_buffer| old_buffer.deinit();
                    const output_scalar = containerScalar(graph.bufferById(output_id).type_expr) orelse return error.UnsupportedType;
                    const allocation_start = std.Io.Clock.Timestamp.now(io, .awake);
                    states[output_index].gpu = try metal_session.createTypedBuffer(output_scalar, length);
                    residency_metrics.buffer_allocation_ns += elapsed(allocation_start, io);
                    residency_metrics.metal_buffer_allocations += 1;
                    states[output_index].host = null;
                    states[output_index].element_count = length;
                    states[output_index].residency = .gpu_only;
                    values[output_index] = null;
                    const timing = try metal_session.runStructuredBuffers(
                        allocator,
                        symbol,
                        input_buffers,
                        states[output_index].gpu.?,
                        length,
                    );
                    gpu_host_ns += timing.host_ns;
                    gpu_device_ns += timing.gpu_ns;
                    try timings.append(allocator, .{ .task = task.name, .device = .gpu, .host_ns = timing.host_ns, .device_ns = timing.gpu_ns });
                },
            }
            continue;
        }
        if (task.operations.len == 0) {
            if (task.output != null) return error.UnsupportedSourceTask;
            continue;
        }
        for (task.operations) |operation| switch (assignment.device) {
            .cpu => {
                for (operation.inputs) |buffer_id| try ensureHost(
                    allocator,
                    io,
                    graph,
                    buffer_id,
                    states,
                    values,
                    metal_session,
                    &residency_metrics,
                );
                const elapsed_ns = try llvm_session.runOperation(allocator, task.name, operation, values);
                const output_index: usize = @intCast(operation.output);
                if (states[output_index].gpu) |*gpu_buffer| gpu_buffer.deinit();
                states[output_index].gpu = null;
                states[output_index].host = values[output_index];
                states[output_index].element_count = valueElementCount(values[output_index] orelse
                    return error.MissingValue);
                states[output_index].residency = .host_only;
                cpu_kernel_ns += elapsed_ns;
                try timings.append(allocator, .{
                    .task = task.name,
                    .device = .cpu,
                    .host_ns = elapsed_ns,
                    .device_ns = elapsed_ns,
                });
            },
            .gpu => {
                const symbol = try allocator.dupeZ(u8, task.name);
                const input_buffers = try allocator.alloc(Metal.Buffer, operation.inputs.len);
                for (operation.inputs, input_buffers) |buffer_id, *input_buffer| {
                    input_buffer.* = try ensureGpu(
                        io,
                        buffer_id,
                        states,
                        metal_session,
                        &residency_metrics,
                    );
                }
                const input_length = states[@intCast(operation.inputs[0])].element_count;
                const dimensions = if (operation.kind == .matmul)
                    try Cpu.resolveMatmulDimensionsForLengths(
                        operation,
                        input_length,
                        states[@intCast(operation.inputs[1])].element_count,
                    )
                else
                    null;
                const stencil_dimensions = if (operation.kind == .stencil)
                    try Cpu.resolveStencilDimensions(operation, input_length)
                else
                    null;
                const output_length: usize = if (operation.kind == .reduce)
                    1
                else if (dimensions) |resolved|
                    try resolved.outputElementCount()
                else
                    input_length;
                const output_index: usize = @intCast(operation.output);
                if (states[output_index].gpu) |*old_buffer| old_buffer.deinit();
                const allocation_start = std.Io.Clock.Timestamp.now(io, .awake);
                states[output_index].gpu = try metal_session.createTypedBuffer(input_buffers[0].scalar, output_length);
                residency_metrics.buffer_allocation_ns += elapsed(allocation_start, io);
                residency_metrics.metal_buffer_allocations += 1;
                states[output_index].host = null;
                states[output_index].element_count = output_length;
                states[output_index].residency = .gpu_only;
                values[output_index] = null;
                const timing = if (dimensions) |resolved|
                    try metal_session.runMatmulBuffers(
                        symbol,
                        input_buffers[0],
                        input_buffers[1],
                        states[output_index].gpu.?,
                        resolved,
                    )
                else if (stencil_dimensions) |resolved|
                    try metal_session.runStencilBuffer(
                        symbol,
                        input_buffers[0],
                        states[output_index].gpu.?,
                        resolved,
                    )
                else
                    try metal_session.runBuffers(
                        allocator,
                        symbol,
                        input_buffers,
                        states[output_index].gpu.?,
                        input_length,
                        operation.kind == .reduce,
                    );
                gpu_host_ns += timing.host_ns;
                gpu_device_ns += timing.gpu_ns;
                try timings.append(allocator, .{
                    .task = task.name,
                    .device = .gpu,
                    .host_ns = timing.host_ns,
                    .device_ns = timing.gpu_ns,
                });
            },
        };
    }

    const last_task = graph.taskById(pipeline.tasks[pipeline.tasks.len - 1]);
    const result_buffer = last_task.output orelse if (last_task.inputs.len != 0)
        last_task.inputs[0]
    else
        return error.MissingValue;
    try ensureHost(
        allocator,
        io,
        graph,
        result_buffer,
        states,
        values,
        metal_session,
        &residency_metrics,
    );
    return .{
        .result = .{
            .name = graph.bufferById(result_buffer).name,
            .value = values[@intCast(result_buffer)] orelse return error.MissingValue,
        },
        .end_to_end_ns = @intCast(start.untilNow(io).raw.nanoseconds),
        .cpu_kernel_ns = cpu_kernel_ns,
        .gpu_host_ns = gpu_host_ns,
        .gpu_device_ns = gpu_device_ns,
        .device_switches = plan.device_switches,
        .residency = residency_metrics,
        .task_timings = try timings.toOwnedSlice(allocator),
    };
}

fn resolvedShapeElementCount(shape: @import("../ast/ast.zig").Shape) ?usize {
    return switch (shape) {
        .scalar => 1,
        .array => |dimension| switch (dimension) {
            .constant => |value| std.math.cast(usize, value),
            .symbolic => null,
        },
        .matrix => |matrix| switch (matrix.rows) {
            .constant => |rows| switch (matrix.columns) {
                .constant => |columns| std.math.cast(usize, rows *| columns),
                .symbolic => null,
            },
            .symbolic => null,
        },
        .dynamic_array, .dynamic_matrix => null,
    };
}

fn bindInputs(
    allocator: std.mem.Allocator,
    graph: GraphIR.ProgramIR,
    pipeline: GraphIR.PipelineIR,
    states: []BufferState,
    values: []?Cpu.Value,
    inputs: []const Cpu.Input,
) !void {
    const required = try allocator.alloc(bool, graph.buffers.len);
    const bound = try allocator.alloc(bool, graph.buffers.len);
    @memset(required, false);
    @memset(bound, false);
    for (pipeline.tasks) |task_id| {
        for (graph.taskById(task_id).inputs) |buffer_id| required[@intCast(buffer_id)] = true;
    }
    for (inputs) |input| {
        var matched = false;
        for (graph.buffers) |buffer| {
            const index: usize = @intCast(buffer.id);
            if (buffer.producer != null or !required[index] or !std.mem.eql(u8, buffer.name, input.name)) continue;
            if (bound[index]) return error.DuplicateInput;
            values[index] = input.value;
            states[index].host = input.value;
            states[index].element_count = valueElementCount(input.value);
            states[index].residency = .host_only;
            bound[index] = true;
            matched = true;
        }
        if (!matched) return error.UnknownInput;
    }
    for (graph.buffers) |buffer| {
        const index: usize = @intCast(buffer.id);
        if (buffer.producer == null and required[index] and !bound[index]) return error.MissingInput;
    }
}

fn ensureGpu(
    io: std.Io,
    buffer_id: GraphIR.BufferId,
    states: []BufferState,
    metal_session: *Metal.Session,
    metrics: *ResidencyMetrics,
) !Metal.Buffer {
    const state = &states[@intCast(buffer_id)];
    if (state.gpu) |buffer| switch (state.residency) {
        .gpu_only, .synchronized => {
            metrics.resident_gpu_input_reuses += 1;
            return buffer;
        },
        .host_only, .uninitialized => {},
    };
    const host_value = state.host orelse return error.MissingValue;
    if (state.gpu) |*old_buffer| old_buffer.deinit();
    const start = std.Io.Clock.Timestamp.now(io, .awake);
    state.gpu = try metal_session.createValueBuffer(host_value);
    metrics.host_to_gpu_ns += elapsed(start, io);
    metrics.metal_buffer_allocations += 1;
    metrics.host_to_gpu_synchronizations += 1;
    state.element_count = valueElementCount(host_value);
    state.residency = .synchronized;
    return state.gpu.?;
}

fn ensureHost(
    allocator: std.mem.Allocator,
    io: std.Io,
    graph: GraphIR.ProgramIR,
    buffer_id: GraphIR.BufferId,
    states: []BufferState,
    values: []?Cpu.Value,
    metal_session: *Metal.Session,
    metrics: *ResidencyMetrics,
) !void {
    const index: usize = @intCast(buffer_id);
    const state = &states[index];
    switch (state.residency) {
        .host_only, .synchronized => {
            values[index] = state.host;
            return;
        },
        .gpu_only => {},
        .uninitialized => return error.MissingValue,
    }
    const gpu_buffer = state.gpu orelse return error.MissingValue;
    const start = std.Io.Clock.Timestamp.now(io, .awake);
    const scalar_result = switch (graph.bufferById(buffer_id).type_expr) {
        .scalar => true,
        .array, .matrix => false,
    };
    const host_value = try metal_session.readValue(allocator, gpu_buffer, scalar_result);
    metrics.gpu_to_host_ns += elapsed(start, io);
    metrics.gpu_to_host_synchronizations += 1;
    state.host = host_value;
    state.residency = .synchronized;
    values[index] = host_value;
}

fn releaseMetalBuffers(states: []BufferState) void {
    for (states) |*state| {
        if (state.gpu) |*buffer| buffer.deinit();
        state.gpu = null;
    }
}

fn valueElementCount(value: Cpu.Value) usize {
    return switch (value) {
        .f32_array => |array| array.len,
        .f32_scalar => 1,
        .i32_array => |array| array.len,
        .i32_scalar => 1,
        .u32_array => |array| array.len,
        .u32_scalar => 1,
        .i64_array => |array| array.len,
        .i64_scalar => 1,
        .u64_array => |array| array.len,
        .u64_scalar => 1,
        .f64_array => |array| array.len,
        .f64_scalar => 1,
    };
}

fn containerScalar(type_expression: Ast.TypeExpression) ?Ast.ScalarType {
    return switch (type_expression) {
        .scalar => |scalar| scalar,
        .array, .matrix => |child| containerScalar(child.*),
    };
}

fn elapsed(start: std.Io.Clock.Timestamp, io: std.Io) u64 {
    return @intCast(start.untilNow(io).raw.nanoseconds);
}
