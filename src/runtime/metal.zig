const std = @import("std");
const builtin = @import("builtin");
const GraphIR = @import("../ir/tir.zig");
const Ast = @import("../ast/ast.zig");
const Cpu = @import("cpu.zig");

const log = std.log.scoped(.metal_runtime);

extern fn hto_completion_hub_create() ?*anyopaque;
extern fn hto_completion_hub_destroy(hub: ?*anyopaque) void;
extern fn hto_completion_hub_notify(hub: ?*anyopaque) void;
extern fn hto_completion_hub_snapshot(hub: ?*anyopaque) u64;
extern fn hto_completion_hub_wait_change(hub: ?*anyopaque, observed_epoch: u64) u64;

extern fn hto_metal_available() bool;
extern fn hto_metal_device_name() [*c]u8;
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
extern fn hto_metal_run_matmul_buffers(
    session: ?*anyopaque,
    kernel_name: [*:0]const u8,
    left: ?*anyopaque,
    right: ?*anyopaque,
    output: ?*anyopaque,
    rows: usize,
    inner: usize,
    columns: usize,
    gpu_ns: *u64,
    error_message: *[*c]u8,
) c_int;
extern fn hto_metal_run_stencil_buffer(
    session: ?*anyopaque,
    kernel_name: [*:0]const u8,
    input: ?*anyopaque,
    output: ?*anyopaque,
    rows: usize,
    columns: usize,
    gpu_ns: *u64,
    error_message: *[*c]u8,
) c_int;
extern fn hto_metal_submit_buffers(
    session: ?*anyopaque,
    kernel_name: [*:0]const u8,
    inputs: [*]const ?*anyopaque,
    input_count: usize,
    output: ?*anyopaque,
    length: usize,
    reduction: bool,
    completion_hub: ?*anyopaque,
    error_message: *[*c]u8,
) ?*anyopaque;
extern fn hto_metal_submit_matmul_buffers(
    session: ?*anyopaque,
    kernel_name: [*:0]const u8,
    left: ?*anyopaque,
    right: ?*anyopaque,
    output: ?*anyopaque,
    rows: usize,
    inner: usize,
    columns: usize,
    completion_hub: ?*anyopaque,
    error_message: *[*c]u8,
) ?*anyopaque;
extern fn hto_metal_submit_stencil_buffer(
    session: ?*anyopaque,
    kernel_name: [*:0]const u8,
    input: ?*anyopaque,
    output: ?*anyopaque,
    rows: usize,
    columns: usize,
    completion_hub: ?*anyopaque,
    error_message: *[*c]u8,
) ?*anyopaque;
extern fn hto_metal_command_wait(command: ?*anyopaque, gpu_ns: *u64, error_message: *[*c]u8) c_int;
extern fn hto_metal_command_completed(command: ?*anyopaque) bool;
extern fn hto_metal_command_destroy(command: ?*anyopaque) void;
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

pub const Timing = struct {
    host_ns: u64,
    gpu_ns: u64,
};

pub const Completion = struct {
    wait_ns: u64,
    gpu_ns: u64,
};

/// Native condition variable shared by CPU workers and Metal completion
/// handlers. Its monotonically increasing epoch prevents lost wakeups.
pub const CompletionHub = struct {
    handle: ?*anyopaque,

    pub fn init() Error!CompletionHub {
        return .{ .handle = hto_completion_hub_create() orelse return Error.OutOfMemory };
    }

    pub fn deinit(self: *CompletionHub) void {
        hto_completion_hub_destroy(self.handle);
        self.handle = null;
    }

    pub fn notify(self: *CompletionHub) void {
        hto_completion_hub_notify(self.handle);
    }

    pub fn snapshot(self: *CompletionHub) u64 {
        return hto_completion_hub_snapshot(self.handle);
    }

    pub fn waitForChange(self: *CompletionHub, observed_epoch: u64) u64 {
        return hto_completion_hub_wait_change(self.handle, observed_epoch);
    }
};

/// Retains a committed MTLCommandBuffer. Submission and completion are split
/// so the runtime can make progress on independent CPU work before waiting.
pub const Command = struct {
    handle: ?*anyopaque,
    io: std.Io,

    pub fn isCompleted(self: *const Command) bool {
        return self.handle != null and hto_metal_command_completed(self.handle);
    }

    pub fn wait(self: *Command) Error!Completion {
        var gpu_ns: u64 = 0;
        var error_message: [*c]u8 = null;
        const start = std.Io.Clock.Timestamp.now(self.io, .awake);
        if (hto_metal_command_wait(self.handle, &gpu_ns, &error_message) != 0) {
            logMetalError("Metal asynchronous command failed", error_message);
            return Error.ExecutionFailed;
        }
        return .{ .wait_ns = @intCast(start.untilNow(self.io).raw.nanoseconds), .gpu_ns = gpu_ns };
    }

    pub fn deinit(self: *Command) void {
        if (self.handle) |handle| hto_metal_command_destroy(handle);
        self.handle = null;
    }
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
    UnresolvedShape,
    InvalidInput,
    BufferAllocationFailed,
    BufferReadFailed,
    DivisionByZero,
    IndexOutOfBounds,
    InvalidStructuredKernel,
    OutOfMemory,
};

/// Owns one persistent MTLBuffer. The scheduler may keep this value alive
/// across consecutive GPU tasks, avoiding intermediate host round-trips.
pub const Buffer = struct {
    handle: ?*anyopaque,
    element_count: usize,
    scalar: Ast.ScalarType,

    pub fn deinit(self: *Buffer) void {
        hto_metal_buffer_destroy(self.handle);
        self.* = undefined;
    }
};

pub fn available() bool {
    return hto_metal_available();
}

pub fn deviceName(allocator: std.mem.Allocator) ![]const u8 {
    const name = hto_metal_device_name();
    if (name == null) return allocator.dupe(u8, "unavailable");
    defer hto_metal_error_free(name);
    return allocator.dupe(u8, std.mem.span(name));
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
        const data_pointer: [*c]const f32 = if (initial_data) |data| data.ptr else null;
        return self.createRawBuffer(.f32, data_pointer, element_count);
    }

    /// Allocates an uninitialized four-byte scalar buffer. HTO's first portable
    /// execution profile intentionally contains i32, u32, and f32, which share
    /// one Metal buffer ABI while retaining their language-level type.
    pub fn createTypedBuffer(self: *Session, scalar: Ast.ScalarType, element_count: usize) Error!Buffer {
        try ensurePortableScalar(scalar);
        return self.createRawBuffer(scalar, null, element_count);
    }

    pub fn createValueBuffer(self: *Session, value: Cpu.Value) Error!Buffer {
        return switch (value) {
            .f32_array => |data| self.createRawBuffer(.f32, data.ptr, data.len),
            .i32_array => |data| self.createRawBuffer(.i32, @ptrCast(data.ptr), data.len),
            .u32_array => |data| self.createRawBuffer(.u32, @ptrCast(data.ptr), data.len),
            .f32_scalar => |*scalar| self.createRawBuffer(.f32, scalar, 1),
            .i32_scalar => |*scalar| self.createRawBuffer(.i32, @ptrCast(scalar), 1),
            .u32_scalar => |*scalar| self.createRawBuffer(.u32, @ptrCast(scalar), 1),
            .i64_array, .i64_scalar, .u64_array, .u64_scalar, .f64_array, .f64_scalar => Error.UnsupportedType,
        };
    }

    fn createRawBuffer(self: *Session, scalar: Ast.ScalarType, data_pointer: [*c]const f32, element_count: usize) Error!Buffer {
        if (element_count == 0) return Error.BufferAllocationFailed;
        var error_message: [*c]u8 = null;
        const handle = hto_metal_buffer_create(
            self.handle,
            data_pointer,
            element_count,
            &error_message,
        ) orelse {
            logMetalError("Metal buffer allocation failed", error_message);
            return Error.BufferAllocationFailed;
        };
        return .{ .handle = handle, .element_count = element_count, .scalar = scalar };
    }

    pub fn readBuffer(self: *Session, buffer: Buffer, destination: []f32) Error!void {
        if (buffer.scalar != .f32) return Error.UnsupportedType;
        try self.readRawBuffer(buffer, destination.ptr, destination.len);
    }

    pub fn readValue(self: *Session, allocator: std.mem.Allocator, buffer: Buffer, scalar_result: bool) Error!Cpu.Value {
        return switch (buffer.scalar) {
            .f32 => value: {
                const values = try allocator.alloc(f32, buffer.element_count);
                try self.readRawBuffer(buffer, values.ptr, values.len);
                break :value if (scalar_result) .{ .f32_scalar = values[0] } else .{ .f32_array = values };
            },
            .i32 => value: {
                const values = try allocator.alloc(i32, buffer.element_count);
                try self.readRawBuffer(buffer, @ptrCast(values.ptr), values.len);
                break :value if (scalar_result) .{ .i32_scalar = values[0] } else .{ .i32_array = values };
            },
            .u32 => value: {
                const values = try allocator.alloc(u32, buffer.element_count);
                try self.readRawBuffer(buffer, @ptrCast(values.ptr), values.len);
                break :value if (scalar_result) .{ .u32_scalar = values[0] } else .{ .u32_array = values };
            },
            else => Error.UnsupportedType,
        };
    }

    fn readRawBuffer(self: *Session, buffer: Buffer, destination: [*]f32, element_count: usize) Error!void {
        _ = self;
        if (element_count != buffer.element_count) return Error.MismatchedLengths;
        var error_message: [*c]u8 = null;
        if (hto_metal_buffer_read(
            buffer.handle,
            destination,
            element_count,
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
    ) Error!Timing {
        return self.runBuffersImpl(allocator, symbol, inputs, output, length, reduction, true);
    }

    fn runBuffersImpl(
        self: *Session,
        allocator: std.mem.Allocator,
        symbol: [:0]const u8,
        inputs: []const Buffer,
        output: Buffer,
        length: usize,
        reduction: bool,
        validate_inputs_against_dispatch: bool,
    ) Error!Timing {
        const handles = try allocator.alloc(?*anyopaque, inputs.len);
        for (inputs, handles) |input, *handle| {
            // Scalar task arguments are represented by one-element constant
            // buffers; container inputs must cover the complete dispatch.
            if (validate_inputs_against_dispatch and input.element_count != 1 and input.element_count < length)
                return Error.MismatchedLengths;
            if (input.scalar != output.scalar) return Error.UnsupportedType;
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

    pub fn submitBuffers(
        self: *Session,
        allocator: std.mem.Allocator,
        symbol: [:0]const u8,
        inputs: []const Buffer,
        output: Buffer,
        length: usize,
        reduction: bool,
        completion_hub: ?*CompletionHub,
    ) Error!Command {
        const handles = try allocator.alloc(?*anyopaque, inputs.len);
        for (inputs, handles) |input, *handle| {
            if (input.element_count < length or input.scalar != output.scalar) return Error.MismatchedLengths;
            handle.* = input.handle;
        }
        const expected_output_length: usize = if (reduction) 1 else length;
        if (output.element_count < expected_output_length) return Error.MismatchedLengths;
        var error_message: [*c]u8 = null;
        const handle = hto_metal_submit_buffers(
            self.handle,
            symbol.ptr,
            handles.ptr,
            handles.len,
            output.handle,
            length,
            reduction,
            if (completion_hub) |hub| hub.handle else null,
            &error_message,
        ) orelse {
            logMetalError("Metal asynchronous submission failed", error_message);
            return Error.ExecutionFailed;
        };
        return .{ .handle = handle, .io = self.io };
    }

    pub fn runMatmulBuffers(
        self: *Session,
        symbol: [:0]const u8,
        left: Buffer,
        right: Buffer,
        output: Buffer,
        dimensions: Cpu.MatmulDimensions,
    ) Error!Timing {
        if (left.scalar != right.scalar or left.scalar != output.scalar) return Error.UnsupportedType;
        const left_count = std.math.mul(usize, dimensions.rows, dimensions.inner) catch return Error.MismatchedLengths;
        const right_count = std.math.mul(usize, dimensions.inner, dimensions.columns) catch return Error.MismatchedLengths;
        const output_count = try dimensions.outputElementCount();
        if (left.element_count != left_count or right.element_count != right_count or output.element_count != output_count)
            return Error.MismatchedLengths;
        var gpu_ns: u64 = 0;
        var error_message: [*c]u8 = null;
        const host_start = std.Io.Clock.Timestamp.now(self.io, .awake);
        const status = hto_metal_run_matmul_buffers(
            self.handle,
            symbol.ptr,
            left.handle,
            right.handle,
            output.handle,
            dimensions.rows,
            dimensions.inner,
            dimensions.columns,
            &gpu_ns,
            &error_message,
        );
        const host_ns: u64 = @intCast(host_start.untilNow(self.io).raw.nanoseconds);
        if (status != 0) {
            logMetalError("Metal matrix multiplication failed", error_message);
            return Error.ExecutionFailed;
        }
        return .{ .host_ns = host_ns, .gpu_ns = gpu_ns };
    }

    pub fn submitMatmulBuffers(
        self: *Session,
        symbol: [:0]const u8,
        left: Buffer,
        right: Buffer,
        output: Buffer,
        dimensions: Cpu.MatmulDimensions,
        completion_hub: ?*CompletionHub,
    ) Error!Command {
        if (left.scalar != right.scalar or left.scalar != output.scalar) return Error.UnsupportedType;
        var error_message: [*c]u8 = null;
        const handle = hto_metal_submit_matmul_buffers(
            self.handle,
            symbol.ptr,
            left.handle,
            right.handle,
            output.handle,
            dimensions.rows,
            dimensions.inner,
            dimensions.columns,
            if (completion_hub) |hub| hub.handle else null,
            &error_message,
        ) orelse {
            logMetalError("Metal asynchronous matrix submission failed", error_message);
            return Error.ExecutionFailed;
        };
        return .{ .handle = handle, .io = self.io };
    }

    pub fn runStencilBuffer(
        self: *Session,
        symbol: [:0]const u8,
        input: Buffer,
        output: Buffer,
        dimensions: Cpu.MatrixDimensions,
    ) Error!Timing {
        if (input.scalar != .f32 or output.scalar != .f32 or
            input.element_count != dimensions.rows * dimensions.columns or
            output.element_count != input.element_count) return Error.MismatchedLengths;
        var gpu_ns: u64 = 0;
        var error_message: [*c]u8 = null;
        const start = std.Io.Clock.Timestamp.now(self.io, .awake);
        const status = hto_metal_run_stencil_buffer(
            self.handle,
            symbol.ptr,
            input.handle,
            output.handle,
            dimensions.rows,
            dimensions.columns,
            &gpu_ns,
            &error_message,
        );
        const host_ns: u64 = @intCast(start.untilNow(self.io).raw.nanoseconds);
        if (status != 0) {
            logMetalError("Metal stencil execution failed", error_message);
            return Error.ExecutionFailed;
        }
        return .{ .host_ns = host_ns, .gpu_ns = gpu_ns };
    }

    pub fn submitStencilBuffer(
        self: *Session,
        symbol: [:0]const u8,
        input: Buffer,
        output: Buffer,
        dimensions: Cpu.MatrixDimensions,
        completion_hub: ?*CompletionHub,
    ) Error!Command {
        if (input.scalar != .f32 or output.scalar != .f32) return Error.UnsupportedType;
        var error_message: [*c]u8 = null;
        const handle = hto_metal_submit_stencil_buffer(
            self.handle,
            symbol.ptr,
            input.handle,
            output.handle,
            dimensions.rows,
            dimensions.columns,
            if (completion_hub) |hub| hub.handle else null,
            &error_message,
        ) orelse {
            logMetalError("Metal asynchronous stencil submission failed", error_message);
            return Error.ExecutionFailed;
        };
        return .{ .handle = handle, .io = self.io };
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
            if (task.structured_body != null) {
                const symbol = try allocator.dupeZ(u8, task.name);
                const execution = try self.runStructuredTask(allocator, symbol, graph, task, values);
                gpu_total_ns += execution.gpu_ns;
                values[@intCast(task.output.?)] = execution.value;
                try timings.append(allocator, .{ .task = task.name, .host_ns = execution.host_ns, .gpu_ns = execution.gpu_ns });
                continue;
            }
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
        const first = values[@intCast(operation.inputs[0])] orelse return Error.MissingValue;
        const first_length = valueArrayLength(first) orelse return Error.UnsupportedType;
        const input_buffers = try allocator.alloc(Buffer, operation.inputs.len);
        var initialized: usize = 0;
        errdefer for (input_buffers[0..initialized]) |*buffer| buffer.deinit();
        input_buffers[0] = try self.createValueBuffer(first);
        initialized += 1;
        for (operation.inputs[1..], input_buffers[1..]) |buffer_id, *buffer| {
            const input = values[@intCast(buffer_id)] orelse return Error.MissingValue;
            const input_length = valueArrayLength(input) orelse return Error.UnsupportedType;
            if (operation.kind != .matmul and input_length != first_length) return Error.MismatchedLengths;
            buffer.* = try self.createValueBuffer(input);
            if (buffer.scalar != input_buffers[0].scalar) return Error.UnsupportedType;
            initialized += 1;
        }
        defer for (input_buffers) |*buffer| buffer.deinit();
        const dimensions = if (operation.kind == .matmul)
            try Cpu.resolveMatmulDimensions(operation, values)
        else
            null;
        const stencil_dimensions = if (operation.kind == .stencil)
            try Cpu.resolveStencilDimensions(operation, first_length)
        else
            null;
        const output_length: usize = if (operation.kind == .reduce)
            1
        else if (dimensions) |resolved|
            try resolved.outputElementCount()
        else
            first_length;
        var output_buffer = try self.createTypedBuffer(input_buffers[0].scalar, output_length);
        defer output_buffer.deinit();
        const timing = if (dimensions) |resolved|
            try self.runMatmulBuffers(symbol, input_buffers[0], input_buffers[1], output_buffer, resolved)
        else if (stencil_dimensions) |resolved|
            try self.runStencilBuffer(symbol, input_buffers[0], output_buffer, resolved)
        else
            try self.runBuffers(
                allocator,
                symbol,
                input_buffers,
                output_buffer,
                first_length,
                operation.kind == .reduce,
            );
        const output = try self.readValue(allocator, output_buffer, operation.kind == .reduce);
        return .{
            .value = output,
            .host_ns = timing.host_ns,
            .gpu_ns = timing.gpu_ns,
        };
    }

    pub fn runStructuredTask(
        self: *Session,
        allocator: std.mem.Allocator,
        symbol: [:0]const u8,
        graph: GraphIR.ProgramIR,
        task: GraphIR.TaskIR,
        values: []?Cpu.Value,
    ) Error!KernelExecution {
        const output_id = task.output orelse return Error.UnsupportedSourceTask;
        const dispatch_length = resolvedShapeElementCount(graph.bufferById(output_id).shape) orelse return Error.UnresolvedShape;
        const input_buffers = try allocator.alloc(Buffer, task.inputs.len);
        var initialized: usize = 0;
        errdefer for (input_buffers[0..initialized]) |*buffer| buffer.deinit();
        for (task.inputs, input_buffers) |input_id, *buffer| {
            const value = values[@intCast(input_id)] orelse return Error.MissingValue;
            if (valueArrayLength(value)) |array_length| {
                if (resolvedShapeElementCount(graph.bufferById(input_id).shape)) |expected|
                    if (expected != array_length) {
                        log.err("structured input '{s}' has {d} elements; declared shape requires {d}", .{
                            graph.bufferById(input_id).name,
                            array_length,
                            expected,
                        });
                        return Error.MismatchedLengths;
                    };
            }
            buffer.* = try self.createValueBuffer(value);
            initialized += 1;
        }
        defer for (input_buffers) |*buffer| buffer.deinit();
        const output_scalar = containerScalar(graph.bufferById(output_id).type_expr) orelse return Error.UnsupportedType;
        var output_buffer = try self.createTypedBuffer(output_scalar, dispatch_length);
        defer output_buffer.deinit();
        const timing = try self.runBuffersImpl(allocator, symbol, input_buffers, output_buffer, dispatch_length, false, false);
        return .{
            .value = try self.readValue(allocator, output_buffer, false),
            .host_ns = timing.host_ns,
            .gpu_ns = timing.gpu_ns,
        };
    }

    /// Runs a structured parallel kernel with caller-owned resident buffers.
    /// The calibration runner uses this entry point to measure execution
    /// independently from upload, allocation, and readback.
    pub fn runStructuredBuffers(
        self: *Session,
        allocator: std.mem.Allocator,
        symbol: [:0]const u8,
        inputs: []const Buffer,
        output: Buffer,
        element_count: usize,
    ) Error!Timing {
        return self.runBuffersImpl(allocator, symbol, inputs, output, element_count, false, false);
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

fn valueArrayLength(value: Cpu.Value) ?usize {
    return switch (value) {
        .f32_array => |array| array.len,
        .i32_array => |array| array.len,
        .u32_array => |array| array.len,
        else => null,
    };
}

fn containerScalar(type_expression: Ast.TypeExpression) ?Ast.ScalarType {
    return switch (type_expression) {
        .scalar => |scalar| scalar,
        .array, .matrix => |child| containerScalar(child.*),
    };
}

fn resolvedShapeElementCount(shape: Ast.Shape) ?usize {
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

fn ensurePortableScalar(scalar: Ast.ScalarType) Error!void {
    switch (scalar) {
        .i32, .u32, .f32 => {},
        else => return Error.UnsupportedType,
    }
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
