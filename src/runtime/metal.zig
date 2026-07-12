const std = @import("std");
const builtin = @import("builtin");
const GraphIR = @import("../ir/tir.zig");
const Cpu = @import("cpu.zig");

const log = std.log.scoped(.metal_runtime);

extern fn hto_metal_available() bool;
extern fn hto_metal_session_create(source: [*:0]const u8, compilation_ns: *u64, error_message: *[*c]u8) ?*anyopaque;
extern fn hto_metal_session_destroy(session: ?*anyopaque) void;
extern fn hto_metal_buffer_create(
    session: ?*anyopaque,
    initial_data: [*c]const f32,
    element_count: usize,
    error_message: *[*c]u8,
) ?*anyopaque;
extern fn hto_metal_buffer_destroy(buffer: ?*anyopaque) void;
extern fn hto_metal_buffer_read(
    buffer: ?*anyopaque,
    destination: [*]f32,
    element_count: usize,
    error_message: *[*c]u8,
) c_int;
extern fn hto_metal_run_buffers(
    session: ?*anyopaque,
    kernel_name: [*:0]const u8,
    inputs: [*]const ?*anyopaque,
    input_count: usize,
    output: ?*anyopaque,
    length: usize,
    reduction: bool,
    gpu_ns: *u64,
    error_message: *[*c]u8,
) c_int;
extern fn hto_metal_error_free(message: [*c]u8) void;

pub const TaskTiming = struct {
    task: []const u8,
    host_ns: u64,
    gpu_ns: u64,
};

pub const Execution = struct {
    result: Cpu.Result,
    shader_compilation_ns: u64,
    gpu_total_ns: u64,
    task_timings: []TaskTiming,
};

pub const KernelExecution = struct {
    value: Cpu.Value,
    host_ns: u64,
    gpu_ns: u64,
};

pub const Error = error{
    MetalUnavailable,
    ShaderCompilationFailed,
    ExecutionFailed,
    ExpectedSinglePipeline,
    MissingInput,
    UnknownInput,
    DuplicateInput,
    MissingValue,
    UnsupportedSourceTask,
    UnsupportedType,
    MismatchedLengths,
    BufferAllocationFailed,
    BufferReadFailed,
    OutOfMemory,
};

/// Owns one persistent MTLBuffer. The scheduler may keep this value alive
/// across consecutive GPU tasks, avoiding intermediate host round-trips.
pub const Buffer = struct {
    handle: ?*anyopaque,
    element_count: usize,

    pub fn deinit(self: *Buffer) void {
        hto_metal_buffer_destroy(self.handle);
        self.* = undefined;
    }
};

pub fn available() bool {
    return hto_metal_available();
}

pub const Session = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    handle: ?*anyopaque,
    shader_compilation_ns: u64,

    pub fn init(allocator: std.mem.Allocator, io: std.Io, source: []const u8) Error!Session {
        if (!available()) return Error.MetalUnavailable;
        const terminated_source = try allocator.dupeZ(u8, source);
        var compilation_ns: u64 = 0;
        var error_message: [*c]u8 = null;
        const handle = hto_metal_session_create(terminated_source.ptr, &compilation_ns, &error_message) orelse {
            logMetalError("Metal shader compilation failed", error_message);
            return Error.ShaderCompilationFailed;
        };
        return .{
            .allocator = allocator,
            .io = io,
            .handle = handle,
            .shader_compilation_ns = compilation_ns,
        };
    }

    pub fn deinit(self: *Session) void {
        hto_metal_session_destroy(self.handle);
        self.* = undefined;
    }

    pub fn createBuffer(self: *Session, initial_data: ?[]const f32, element_count: usize) Error!Buffer {
        if (element_count == 0) return Error.BufferAllocationFailed;
        if (initial_data) |data| {
            if (data.len != element_count) return Error.MismatchedLengths;
        }
        var error_message: [*c]u8 = null;
        const data_pointer: [*c]const f32 = if (initial_data) |data| data.ptr else null;
        const handle = hto_metal_buffer_create(
            self.handle,
            data_pointer,
            element_count,
            &error_message,
        ) orelse {
            logMetalError("Metal buffer allocation failed", error_message);
            return Error.BufferAllocationFailed;
        };
        return .{ .handle = handle, .element_count = element_count };
    }

    pub fn readBuffer(self: *Session, buffer: Buffer, destination: []f32) Error!void {
        _ = self;
        if (destination.len != buffer.element_count) return Error.MismatchedLengths;
        var error_message: [*c]u8 = null;
        if (hto_metal_buffer_read(
            buffer.handle,
            destination.ptr,
            destination.len,
            &error_message,
        ) != 0) {
            logMetalError("Metal buffer read failed", error_message);
            return Error.BufferReadFailed;
        }
    }

    pub fn runBuffers(
        self: *Session,
        allocator: std.mem.Allocator,
        symbol: [:0]const u8,
        inputs: []const Buffer,
        output: Buffer,
        length: usize,
        reduction: bool,
    ) Error!struct { host_ns: u64, gpu_ns: u64 } {
        const handles = try allocator.alloc(?*anyopaque, inputs.len);
        for (inputs, handles) |input, *handle| {
            if (input.element_count < length) return Error.MismatchedLengths;
            handle.* = input.handle;
        }
        const expected_output_length: usize = if (reduction) 1 else length;
        if (output.element_count < expected_output_length) return Error.MismatchedLengths;
        var gpu_ns: u64 = 0;
        var error_message: [*c]u8 = null;
        const host_start = std.Io.Clock.Timestamp.now(self.io, .awake);
        const status = hto_metal_run_buffers(
            self.handle,
            symbol.ptr,
            handles.ptr,
            handles.len,
            output.handle,
            length,
            reduction,
            &gpu_ns,
            &error_message,
        );
        const host_ns: u64 = @intCast(host_start.untilNow(self.io).raw.nanoseconds);
        if (status != 0) {
            logMetalError("Metal kernel execution failed", error_message);
            return Error.ExecutionFailed;
        }
        return .{ .host_ns = host_ns, .gpu_ns = gpu_ns };
    }

    pub fn run(
        self: *Session,
        allocator: std.mem.Allocator,
        graph: GraphIR.ProgramIR,
        inputs: []const Cpu.Input,
    ) Error!Execution {
        if (graph.pipelines.len != 1) return Error.ExpectedSinglePipeline;
        const values = try allocator.alloc(?Cpu.Value, graph.buffers.len);
        @memset(values, null);
        const required = try requiredExternalBuffers(allocator, graph);
        const bound = try allocator.alloc(bool, graph.buffers.len);
        @memset(bound, false);
        try bindInputs(graph, values, required, bound, inputs);

        var timings = try std.ArrayList(TaskTiming).initCapacity(allocator, 0);
        var gpu_total_ns: u64 = 0;
        const pipeline = graph.pipelines[0];
        for (pipeline.tasks) |task_id| {
            const task = graph.taskById(task_id);
            if (task.operations.len == 0) {
                if (task.output != null) return Error.UnsupportedSourceTask;
                continue;
            }
            const symbol = try allocator.dupeZ(u8, task.name);
            for (task.operations) |operation| {
                const execution = try self.runOperation(allocator, symbol, operation, values);
                gpu_total_ns += execution.gpu_ns;
                values[@intCast(operation.output)] = execution.value;
                try timings.append(allocator, .{
                    .task = task.name,
                    .host_ns = execution.host_ns,
                    .gpu_ns = execution.gpu_ns,
                });
            }
        }

        const last_task = graph.taskById(pipeline.tasks[pipeline.tasks.len - 1]);
        const result_buffer = last_task.output orelse if (last_task.inputs.len != 0)
            last_task.inputs[0]
        else
            return Error.MissingValue;
        return .{
            .result = .{
                .name = graph.bufferById(result_buffer).name,
                .value = values[@intCast(result_buffer)] orelse return Error.MissingValue,
            },
            .shader_compilation_ns = self.shader_compilation_ns,
            .gpu_total_ns = gpu_total_ns,
            .task_timings = try timings.toOwnedSlice(allocator),
        };
    }

    /// Executes one Graph IR operation on Metal. Keeping this operation-level
    /// API beside the whole-pipeline API lets the scheduler mix LLVM CPU and
    /// Metal GPU assignments while sharing a single value table.
    pub fn runOperation(
        self: *Session,
        allocator: std.mem.Allocator,
        symbol: [:0]const u8,
        operation: GraphIR.OperationIR,
        values: []?Cpu.Value,
    ) Error!KernelExecution {
        const first = try requireArray(values, operation.inputs[0]);
        const input_buffers = try allocator.alloc(Buffer, operation.inputs.len);
        var initialized: usize = 0;
        errdefer for (input_buffers[0..initialized]) |*buffer| buffer.deinit();
        input_buffers[0] = try self.createBuffer(first, first.len);
        initialized += 1;
        for (operation.inputs[1..], input_buffers[1..]) |buffer_id, *buffer| {
            const input = try requireArray(values, buffer_id);
            if (input.len != first.len) return Error.MismatchedLengths;
            buffer.* = try self.createBuffer(input, input.len);
            initialized += 1;
        }
        defer for (input_buffers) |*buffer| buffer.deinit();
        const output_length: usize = if (operation.kind == .reduce) 1 else first.len;
        var output_buffer = try self.createBuffer(null, output_length);
        defer output_buffer.deinit();
        const output = try allocator.alloc(f32, output_length);
        const timing = try self.runBuffers(
            allocator,
            symbol,
            input_buffers,
            output_buffer,
            first.len,
            operation.kind == .reduce,
        );
        try self.readBuffer(output_buffer, output);
        return .{
            .value = if (operation.kind == .reduce)
                .{ .f32_scalar = output[0] }
            else
                .{ .f32_array = output },
            .host_ns = timing.host_ns,
            .gpu_ns = timing.gpu_ns,
        };
    }
};

fn requiredExternalBuffers(allocator: std.mem.Allocator, graph: GraphIR.ProgramIR) ![]bool {
    const required = try allocator.alloc(bool, graph.buffers.len);
    @memset(required, false);
    for (graph.pipelines[0].tasks) |task_id| {
        for (graph.taskById(task_id).inputs) |buffer_id| required[@intCast(buffer_id)] = true;
    }
    return required;
}

fn bindInputs(
    graph: GraphIR.ProgramIR,
    values: []?Cpu.Value,
    required: []const bool,
    bound: []bool,
    inputs: []const Cpu.Input,
) Error!void {
    for (inputs) |input| {
        var matched = false;
        for (graph.buffers) |buffer| {
            if (buffer.producer != null or !required[@intCast(buffer.id)] or
                !std.mem.eql(u8, buffer.name, input.name)) continue;
            if (bound[@intCast(buffer.id)]) return Error.DuplicateInput;
            values[@intCast(buffer.id)] = input.value;
            bound[@intCast(buffer.id)] = true;
            matched = true;
        }
        if (!matched) return Error.UnknownInput;
    }
    for (graph.buffers) |buffer| {
        if (buffer.producer == null and required[@intCast(buffer.id)] and !bound[@intCast(buffer.id)])
            return Error.MissingInput;
    }
}

fn requireArray(values: []?Cpu.Value, id: GraphIR.BufferId) Error![]const f32 {
    const value = values[@intCast(id)] orelse return Error.MissingValue;
    return switch (value) {
        .f32_array => |array| array,
        .f32_scalar => Error.UnsupportedType,
    };
}

fn logMetalError(prefix: []const u8, message: [*c]u8) void {
    if (message == null) {
        log.err("{s}", .{prefix});
        return;
    }
    defer hto_metal_error_free(message);
    log.err("{s}: {s}", .{ prefix, std.mem.span(message) });
}

test "Metal device is available on the configured macOS target" {
    if (builtin.os.tag != .macos) {
        try std.testing.expect(!available());
        return;
    }
    if (!available()) return error.SkipZigTest;
}
