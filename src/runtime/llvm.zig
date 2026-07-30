const std = @import("std");
const GraphIR = @import("../ir/tir.zig");
const Cpu = @import("cpu.zig");
const Ast = @import("../ast/ast.zig");

pub const TaskTiming = struct {
    task: []const u8,
    nanoseconds: u64,
};

pub const Execution = struct {
    result: Cpu.Result,
    library_load_ns: u64,
    kernel_total_ns: u64,
    task_timings: []TaskTiming,
};

pub const Comparison = struct {
    passed: bool,
    max_absolute_error: f32,
    max_relative_error: f32,
};

pub const Error = error{
    ExpectedSinglePipeline,
    LibraryOpenFailed,
    MissingSymbol,
    MissingInput,
    UnknownInput,
    DuplicateInput,
    MissingValue,
    UnsupportedType,
    UnsupportedSourceTask,
    MismatchedLengths,
    UnresolvedShape,
    InvalidInput,
    ResultTypeMismatch,
    DivisionByZero,
    IndexOutOfBounds,
    InvalidStructuredKernel,
    OutOfMemory,
};

const Map1F32Fn = *const fn ([*]const f32, [*]f32, u64) callconv(.c) void;
const Map2F32Fn = *const fn ([*]const f32, [*]const f32, [*]f32, u64) callconv(.c) void;
const ReduceF32Fn = *const fn ([*]const f32, *f32, u64) callconv(.c) void;
const Map1I32Fn = *const fn ([*]const i32, [*]i32, u64) callconv(.c) void;
const Map2I32Fn = *const fn ([*]const i32, [*]const i32, [*]i32, u64) callconv(.c) void;
const ReduceI32Fn = *const fn ([*]const i32, *i32, u64) callconv(.c) void;
const Map1U32Fn = *const fn ([*]const u32, [*]u32, u64) callconv(.c) void;
const Map2U32Fn = *const fn ([*]const u32, [*]const u32, [*]u32, u64) callconv(.c) void;
const ReduceU32Fn = *const fn ([*]const u32, *u32, u64) callconv(.c) void;
const MatmulF32Fn = *const fn ([*]const f32, [*]const f32, [*]f32, u64, u64, u64) callconv(.c) void;
const MatmulI32Fn = *const fn ([*]const i32, [*]const i32, [*]i32, u64, u64, u64) callconv(.c) void;
const MatmulU32Fn = *const fn ([*]const u32, [*]const u32, [*]u32, u64, u64, u64) callconv(.c) void;
const StencilF32Fn = *const fn ([*]const f32, [*]f32, u64, u64) callconv(.c) void;
const Structured1F32Fn = *const fn ([*]const f32, [*]f32, u64) callconv(.c) void;
const Structured1ScalarF32Fn = *const fn ([*]const f32, f32, [*]f32, u64) callconv(.c) void;
const Structured1TwoScalarF32Fn = *const fn ([*]const f32, f32, f32, [*]f32, u64) callconv(.c) void;
const Structured2F32Fn = *const fn ([*]const f32, [*]const f32, [*]f32, u64) callconv(.c) void;
const Structured2ScalarF32Fn = *const fn ([*]const f32, [*]const f32, f32, [*]f32, u64) callconv(.c) void;
const Structured1I32Fn = *const fn ([*]const i32, [*]i32, u64) callconv(.c) void;
const Structured2I32Fn = *const fn ([*]const i32, [*]const i32, [*]i32, u64) callconv(.c) void;
const Structured1U32Fn = *const fn ([*]const u32, [*]u32, u64) callconv(.c) void;
const Structured2U32Fn = *const fn ([*]const u32, [*]const u32, [*]u32, u64) callconv(.c) void;
const Structured1I64Fn = *const fn ([*]const i64, [*]i64, u64) callconv(.c) void;
const Structured1ScalarI64Fn = *const fn ([*]const i64, i64, [*]i64, u64) callconv(.c) void;
const Structured2I64Fn = *const fn ([*]const i64, [*]const i64, [*]i64, u64) callconv(.c) void;
const Structured1U64Fn = *const fn ([*]const u64, [*]u64, u64) callconv(.c) void;
const Structured1ScalarU64Fn = *const fn ([*]const u64, u64, [*]u64, u64) callconv(.c) void;
const Structured2U64Fn = *const fn ([*]const u64, [*]const u64, [*]u64, u64) callconv(.c) void;
const Structured1F64Fn = *const fn ([*]const f64, [*]f64, u64) callconv(.c) void;
const Structured1ScalarF64Fn = *const fn ([*]const f64, f64, [*]f64, u64) callconv(.c) void;
const Structured1TwoScalarF64Fn = *const fn ([*]const f64, f64, f64, [*]f64, u64) callconv(.c) void;
const Structured2F64Fn = *const fn ([*]const f64, [*]const f64, [*]f64, u64) callconv(.c) void;
const Structured2ScalarF64Fn = *const fn ([*]const f64, [*]const f64, f64, [*]f64, u64) callconv(.c) void;

/// A reusable loaded library. Benchmarks keep one session alive across warm-up
/// and measured trials so dynamic loading never contaminates kernel samples.
pub const Session = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    library: std.DynLib,
    library_load_ns: u64,

    pub fn init(allocator: std.mem.Allocator, io: std.Io, library_path: []const u8) Error!Session {
        const load_start = std.Io.Clock.Timestamp.now(io, .awake);
        const library = std.DynLib.open(library_path) catch return Error.LibraryOpenFailed;
        return .{
            .allocator = allocator,
            .io = io,
            .library = library,
            .library_load_ns = elapsed(load_start, io),
        };
    }

    pub fn deinit(self: *Session) void {
        self.library.close();
        self.* = undefined;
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
        var kernel_total_ns: u64 = 0;
        const pipeline = graph.pipelines[0];
        for (pipeline.tasks) |task_id| {
            const task = graph.taskById(task_id);
            if (task.structured_body != null) {
                const symbol = try allocator.dupeZ(u8, task.name);
                const start = std.Io.Clock.Timestamp.now(self.io, .awake);
                try executeStructuredTask(allocator, &self.library, symbol, graph, task, values);
                const nanoseconds = elapsed(start, self.io);
                kernel_total_ns += nanoseconds;
                try timings.append(allocator, .{ .task = task.name, .nanoseconds = nanoseconds });
                continue;
            }
            if (task.operations.len == 0) {
                if (task.output != null) return Error.UnsupportedSourceTask;
                continue;
            }
            const symbol = try allocator.dupeZ(u8, task.name);
            for (task.operations) |operation| {
                const start = std.Io.Clock.Timestamp.now(self.io, .awake);
                try executeOperation(allocator, &self.library, symbol, operation, values);
                const nanoseconds = elapsed(start, self.io);
                kernel_total_ns += nanoseconds;
                try timings.append(allocator, .{ .task = task.name, .nanoseconds = nanoseconds });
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
            .library_load_ns = self.library_load_ns,
            .kernel_total_ns = kernel_total_ns,
            .task_timings = try timings.toOwnedSlice(allocator),
        };
    }

    /// Executes one scheduled task operation through the already-loaded LLVM
    /// module. Hybrid schedulers use this entry point so task placement can be
    /// changed without rebuilding or reloading the CPU artifact.
    pub fn runOperation(
        self: *Session,
        allocator: std.mem.Allocator,
        task_name: []const u8,
        operation: GraphIR.OperationIR,
        values: []?Cpu.Value,
    ) Error!u64 {
        const symbol = try allocator.dupeZ(u8, task_name);
        const start = std.Io.Clock.Timestamp.now(self.io, .awake);
        try executeOperation(allocator, &self.library, symbol, operation, values);
        return elapsed(start, self.io);
    }

    /// Executes one structured task through the same AOT module used by the
    /// whole-pipeline runtime. Hybrid schedulers call this after materializing
    /// the task's inputs on the host.
    pub fn runStructuredTask(
        self: *Session,
        allocator: std.mem.Allocator,
        graph: GraphIR.ProgramIR,
        task: GraphIR.TaskIR,
        values: []?Cpu.Value,
    ) Error!u64 {
        if (task.structured_body == null) return Error.UnsupportedSourceTask;
        const symbol = try allocator.dupeZ(u8, task.name);
        const start = std.Io.Clock.Timestamp.now(self.io, .awake);
        try executeStructuredTask(allocator, &self.library, symbol, graph, task, values);
        return elapsed(start, self.io);
    }
};

fn executeStructuredTask(
    allocator: std.mem.Allocator,
    library: *std.DynLib,
    symbol: [:0]const u8,
    graph: GraphIR.ProgramIR,
    task: GraphIR.TaskIR,
    values: []?Cpu.Value,
) Error!void {
    const output_id = task.output orelse return Error.UnsupportedSourceTask;
    const output_buffer = graph.bufferById(output_id);
    var array_ids: [2]GraphIR.BufferId = undefined;
    var array_count: usize = 0;
    var scalar_f32: [2]f32 = undefined;
    var scalar_f32_count: usize = 0;
    var scalar_i64: ?i64 = null;
    var scalar_u64: ?u64 = null;
    var scalar_f64: [2]f64 = undefined;
    var scalar_f64_count: usize = 0;
    const count = resolvedShapeElementCount(output_buffer.shape) orelse return Error.UnresolvedShape;
    for (task.inputs) |input_id| {
        const value = values[@intCast(input_id)] orelse return Error.MissingValue;
        const expected_count = resolvedShapeElementCount(graph.bufferById(input_id).shape);
        switch (value) {
            .f32_array => |array| {
                if (array_count >= array_ids.len) return Error.UnsupportedSourceTask;
                try validateStructuredArrayLength(expected_count, array.len);
                array_ids[array_count] = input_id;
                array_count += 1;
            },
            .i32_array => |array| {
                if (array_count >= array_ids.len) return Error.UnsupportedSourceTask;
                try validateStructuredArrayLength(expected_count, array.len);
                array_ids[array_count] = input_id;
                array_count += 1;
            },
            .u32_array => |array| {
                if (array_count >= array_ids.len) return Error.UnsupportedSourceTask;
                try validateStructuredArrayLength(expected_count, array.len);
                array_ids[array_count] = input_id;
                array_count += 1;
            },
            .i64_array => |array| {
                if (array_count >= array_ids.len) return Error.UnsupportedSourceTask;
                try validateStructuredArrayLength(expected_count, array.len);
                array_ids[array_count] = input_id;
                array_count += 1;
            },
            .u64_array => |array| {
                if (array_count >= array_ids.len) return Error.UnsupportedSourceTask;
                try validateStructuredArrayLength(expected_count, array.len);
                array_ids[array_count] = input_id;
                array_count += 1;
            },
            .f64_array => |array| {
                if (array_count >= array_ids.len) return Error.UnsupportedSourceTask;
                try validateStructuredArrayLength(expected_count, array.len);
                array_ids[array_count] = input_id;
                array_count += 1;
            },
            .f32_scalar => |scalar| {
                if (scalar_f32_count == scalar_f32.len) return Error.UnsupportedSourceTask;
                scalar_f32[scalar_f32_count] = scalar;
                scalar_f32_count += 1;
            },
            .i64_scalar => |scalar| if (scalar_i64 == null) {
                scalar_i64 = scalar;
            } else return Error.UnsupportedSourceTask,
            .u64_scalar => |scalar| if (scalar_u64 == null) {
                scalar_u64 = scalar;
            } else return Error.UnsupportedSourceTask,
            .f64_scalar => |scalar| {
                if (scalar_f64_count == scalar_f64.len) return Error.UnsupportedSourceTask;
                scalar_f64[scalar_f64_count] = scalar;
                scalar_f64_count += 1;
            },
            else => return Error.UnsupportedSourceTask,
        }
    }
    const output_scalar = containerScalar(output_buffer.type_expr) orelse return Error.UnsupportedType;
    switch (output_scalar) {
        .f32 => {
            const output = try allocator.alloc(f32, count);
            if (array_count == 1 and scalar_f32_count == 0) {
                const first = try requireF32Array(values, array_ids[0]);
                (library.lookup(Structured1F32Fn, symbol) orelse return Error.MissingSymbol)(first.ptr, output.ptr, count);
            } else if (array_count == 1 and scalar_f32_count == 1) {
                const first = try requireF32Array(values, array_ids[0]);
                (library.lookup(Structured1ScalarF32Fn, symbol) orelse return Error.MissingSymbol)(first.ptr, scalar_f32[0], output.ptr, count);
            } else if (array_count == 1 and scalar_f32_count == 2) {
                const first = try requireF32Array(values, array_ids[0]);
                (library.lookup(Structured1TwoScalarF32Fn, symbol) orelse return Error.MissingSymbol)(first.ptr, scalar_f32[0], scalar_f32[1], output.ptr, count);
            } else if (array_count == 2 and scalar_f32_count == 0) {
                const first = try requireF32Array(values, array_ids[0]);
                const second = try requireF32Array(values, array_ids[1]);
                (library.lookup(Structured2F32Fn, symbol) orelse return Error.MissingSymbol)(first.ptr, second.ptr, output.ptr, count);
            } else if (array_count == 2 and scalar_f32_count == 1) {
                const first = try requireF32Array(values, array_ids[0]);
                const second = try requireF32Array(values, array_ids[1]);
                (library.lookup(Structured2ScalarF32Fn, symbol) orelse return Error.MissingSymbol)(first.ptr, second.ptr, scalar_f32[0], output.ptr, count);
            } else return Error.UnsupportedSourceTask;
            values[@intCast(output_id)] = .{ .f32_array = output };
        },
        .i32 => {
            const output = try allocator.alloc(i32, count);
            if (array_count == 1) {
                const first = try requireI32Array(values, array_ids[0]);
                (library.lookup(Structured1I32Fn, symbol) orelse return Error.MissingSymbol)(first.ptr, output.ptr, count);
            } else if (array_count == 2) {
                const first = try requireI32Array(values, array_ids[0]);
                const second = try requireI32Array(values, array_ids[1]);
                (library.lookup(Structured2I32Fn, symbol) orelse return Error.MissingSymbol)(first.ptr, second.ptr, output.ptr, count);
            } else return Error.UnsupportedSourceTask;
            values[@intCast(output_id)] = .{ .i32_array = output };
        },
        .u32 => {
            const output = try allocator.alloc(u32, count);
            if (array_count == 1) {
                const first = try requireU32Array(values, array_ids[0]);
                (library.lookup(Structured1U32Fn, symbol) orelse return Error.MissingSymbol)(first.ptr, output.ptr, count);
            } else if (array_count == 2) {
                const first = try requireU32Array(values, array_ids[0]);
                const second = try requireU32Array(values, array_ids[1]);
                (library.lookup(Structured2U32Fn, symbol) orelse return Error.MissingSymbol)(first.ptr, second.ptr, output.ptr, count);
            } else return Error.UnsupportedSourceTask;
            values[@intCast(output_id)] = .{ .u32_array = output };
        },
        .i64 => {
            const output = try allocator.alloc(i64, count);
            const first = try requireI64Array(values, array_ids[0]);
            if (array_count == 1 and scalar_i64 == null)
                (library.lookup(Structured1I64Fn, symbol) orelse return Error.MissingSymbol)(first.ptr, output.ptr, count)
            else if (array_count == 1 and scalar_i64 != null)
                (library.lookup(Structured1ScalarI64Fn, symbol) orelse return Error.MissingSymbol)(first.ptr, scalar_i64.?, output.ptr, count)
            else if (array_count == 2 and scalar_i64 == null) {
                const second = try requireI64Array(values, array_ids[1]);
                (library.lookup(Structured2I64Fn, symbol) orelse return Error.MissingSymbol)(first.ptr, second.ptr, output.ptr, count);
            } else return Error.UnsupportedSourceTask;
            values[@intCast(output_id)] = .{ .i64_array = output };
        },
        .u64 => {
            const output = try allocator.alloc(u64, count);
            const first = try requireU64Array(values, array_ids[0]);
            if (array_count == 1 and scalar_u64 == null)
                (library.lookup(Structured1U64Fn, symbol) orelse return Error.MissingSymbol)(first.ptr, output.ptr, count)
            else if (array_count == 1 and scalar_u64 != null)
                (library.lookup(Structured1ScalarU64Fn, symbol) orelse return Error.MissingSymbol)(first.ptr, scalar_u64.?, output.ptr, count)
            else if (array_count == 2 and scalar_u64 == null) {
                const second = try requireU64Array(values, array_ids[1]);
                (library.lookup(Structured2U64Fn, symbol) orelse return Error.MissingSymbol)(first.ptr, second.ptr, output.ptr, count);
            } else return Error.UnsupportedSourceTask;
            values[@intCast(output_id)] = .{ .u64_array = output };
        },
        .f64 => {
            const output = try allocator.alloc(f64, count);
            const first = try requireF64Array(values, array_ids[0]);
            if (array_count == 1 and scalar_f64_count == 0)
                (library.lookup(Structured1F64Fn, symbol) orelse return Error.MissingSymbol)(first.ptr, output.ptr, count)
            else if (array_count == 1 and scalar_f64_count == 1)
                (library.lookup(Structured1ScalarF64Fn, symbol) orelse return Error.MissingSymbol)(first.ptr, scalar_f64[0], output.ptr, count)
            else if (array_count == 1 and scalar_f64_count == 2)
                (library.lookup(Structured1TwoScalarF64Fn, symbol) orelse return Error.MissingSymbol)(first.ptr, scalar_f64[0], scalar_f64[1], output.ptr, count)
            else if (array_count == 2 and scalar_f64_count == 0) {
                const second = try requireF64Array(values, array_ids[1]);
                (library.lookup(Structured2F64Fn, symbol) orelse return Error.MissingSymbol)(first.ptr, second.ptr, output.ptr, count);
            } else if (array_count == 2 and scalar_f64_count == 1) {
                const second = try requireF64Array(values, array_ids[1]);
                (library.lookup(Structured2ScalarF64Fn, symbol) orelse return Error.MissingSymbol)(first.ptr, second.ptr, scalar_f64[0], output.ptr, count);
            } else return Error.UnsupportedSourceTask;
            values[@intCast(output_id)] = .{ .f64_array = output };
        },
        else => return Error.UnsupportedType,
    }
}

/// Loads and executes AOT-compiled LLVM kernels while Graph IR retains control
/// of task order and buffer ownership. Only the native function body is timed
/// as kernel time; library loading is reported independently.
pub fn execute(
    allocator: std.mem.Allocator,
    io: std.Io,
    graph: GraphIR.ProgramIR,
    library_path: []const u8,
    inputs: []const Cpu.Input,
) Error!Execution {
    var session = try Session.init(allocator, io, library_path);
    defer session.deinit();
    return session.run(allocator, graph, inputs);
}

fn executeOperation(
    allocator: std.mem.Allocator,
    library: *std.DynLib,
    symbol: [:0]const u8,
    operation: GraphIR.OperationIR,
    values: []?Cpu.Value,
) Error!void {
    switch (operation.kind) {
        .structured => return Error.UnsupportedSourceTask,
        .map, .fused_map => {
            const first = values[@intCast(operation.inputs[0])] orelse return Error.MissingValue;
            values[@intCast(operation.output)] = switch (first) {
                .f32_array => |array| .{ .f32_array = try executeMapF32(allocator, library, symbol, operation, values, array) },
                .i32_array => |array| .{ .i32_array = try executeMapI32(allocator, library, symbol, operation, values, array) },
                .u32_array => |array| .{ .u32_array = try executeMapU32(allocator, library, symbol, operation, values, array) },
                else => return Error.UnsupportedType,
            };
        },
        .reduce => {
            const input = values[@intCast(operation.inputs[0])] orelse return Error.MissingValue;
            values[@intCast(operation.output)] = switch (input) {
                .f32_array => |array| value: {
                    var output: f32 = 0;
                    const function = library.lookup(ReduceF32Fn, symbol) orelse return Error.MissingSymbol;
                    function(array.ptr, &output, array.len);
                    break :value .{ .f32_scalar = output };
                },
                .i32_array => |array| value: {
                    var output: i32 = 0;
                    const function = library.lookup(ReduceI32Fn, symbol) orelse return Error.MissingSymbol;
                    function(array.ptr, &output, array.len);
                    break :value .{ .i32_scalar = output };
                },
                .u32_array => |array| value: {
                    var output: u32 = 0;
                    const function = library.lookup(ReduceU32Fn, symbol) orelse return Error.MissingSymbol;
                    function(array.ptr, &output, array.len);
                    break :value .{ .u32_scalar = output };
                },
                else => return Error.UnsupportedType,
            };
        },
        .matmul => {
            const dimensions = try Cpu.resolveMatmulDimensions(operation, values);
            const left = values[@intCast(operation.inputs[0])] orelse return Error.MissingValue;
            values[@intCast(operation.output)] = switch (left) {
                .f32_array => .{ .f32_array = try executeMatmulF32(allocator, library, symbol, operation, values, dimensions) },
                .i32_array => .{ .i32_array = try executeMatmulI32(allocator, library, symbol, operation, values, dimensions) },
                .u32_array => .{ .u32_array = try executeMatmulU32(allocator, library, symbol, operation, values, dimensions) },
                else => return Error.UnsupportedType,
            };
        },
        .stencil => {
            const input = try requireF32Array(values, operation.inputs[0]);
            const dimensions = try Cpu.resolveStencilDimensions(operation, input.len);
            const output = try allocator.alloc(f32, input.len);
            const function = library.lookup(StencilF32Fn, symbol) orelse return Error.MissingSymbol;
            function(input.ptr, output.ptr, dimensions.rows, dimensions.columns);
            values[@intCast(operation.output)] = .{ .f32_array = output };
        },
    }
}

fn executeMatmulF32(allocator: std.mem.Allocator, library: *std.DynLib, symbol: [:0]const u8, operation: GraphIR.OperationIR, values: []?Cpu.Value, dimensions: Cpu.MatmulDimensions) Error![]f32 {
    const left = try requireF32Array(values, operation.inputs[0]);
    const right = try requireF32Array(values, operation.inputs[1]);
    const output = try allocator.alloc(f32, try dimensions.outputElementCount());
    const function = library.lookup(MatmulF32Fn, symbol) orelse return Error.MissingSymbol;
    function(left.ptr, right.ptr, output.ptr, dimensions.rows, dimensions.inner, dimensions.columns);
    return output;
}

fn executeMatmulI32(allocator: std.mem.Allocator, library: *std.DynLib, symbol: [:0]const u8, operation: GraphIR.OperationIR, values: []?Cpu.Value, dimensions: Cpu.MatmulDimensions) Error![]i32 {
    const left = try requireI32Array(values, operation.inputs[0]);
    const right = try requireI32Array(values, operation.inputs[1]);
    const output = try allocator.alloc(i32, try dimensions.outputElementCount());
    const function = library.lookup(MatmulI32Fn, symbol) orelse return Error.MissingSymbol;
    function(left.ptr, right.ptr, output.ptr, dimensions.rows, dimensions.inner, dimensions.columns);
    return output;
}

fn executeMatmulU32(allocator: std.mem.Allocator, library: *std.DynLib, symbol: [:0]const u8, operation: GraphIR.OperationIR, values: []?Cpu.Value, dimensions: Cpu.MatmulDimensions) Error![]u32 {
    const left = try requireU32Array(values, operation.inputs[0]);
    const right = try requireU32Array(values, operation.inputs[1]);
    const output = try allocator.alloc(u32, try dimensions.outputElementCount());
    const function = library.lookup(MatmulU32Fn, symbol) orelse return Error.MissingSymbol;
    function(left.ptr, right.ptr, output.ptr, dimensions.rows, dimensions.inner, dimensions.columns);
    return output;
}

fn executeMapF32(allocator: std.mem.Allocator, library: *std.DynLib, symbol: [:0]const u8, operation: GraphIR.OperationIR, values: []?Cpu.Value, first: []const f32) Error![]f32 {
    const output = try allocator.alloc(f32, first.len);
    switch (operation.inputs.len) {
        1 => (library.lookup(Map1F32Fn, symbol) orelse return Error.MissingSymbol)(first.ptr, output.ptr, first.len),
        2 => {
            const second = try requireF32Array(values, operation.inputs[1]);
            if (first.len != second.len) return Error.MismatchedLengths;
            (library.lookup(Map2F32Fn, symbol) orelse return Error.MissingSymbol)(first.ptr, second.ptr, output.ptr, first.len);
        },
        else => return Error.UnsupportedType,
    }
    return output;
}

fn executeMapI32(allocator: std.mem.Allocator, library: *std.DynLib, symbol: [:0]const u8, operation: GraphIR.OperationIR, values: []?Cpu.Value, first: []const i32) Error![]i32 {
    const output = try allocator.alloc(i32, first.len);
    switch (operation.inputs.len) {
        1 => (library.lookup(Map1I32Fn, symbol) orelse return Error.MissingSymbol)(first.ptr, output.ptr, first.len),
        2 => {
            const second = try requireI32Array(values, operation.inputs[1]);
            if (first.len != second.len) return Error.MismatchedLengths;
            (library.lookup(Map2I32Fn, symbol) orelse return Error.MissingSymbol)(first.ptr, second.ptr, output.ptr, first.len);
        },
        else => return Error.UnsupportedType,
    }
    return output;
}

fn executeMapU32(allocator: std.mem.Allocator, library: *std.DynLib, symbol: [:0]const u8, operation: GraphIR.OperationIR, values: []?Cpu.Value, first: []const u32) Error![]u32 {
    const output = try allocator.alloc(u32, first.len);
    switch (operation.inputs.len) {
        1 => (library.lookup(Map1U32Fn, symbol) orelse return Error.MissingSymbol)(first.ptr, output.ptr, first.len),
        2 => {
            const second = try requireU32Array(values, operation.inputs[1]);
            if (first.len != second.len) return Error.MismatchedLengths;
            (library.lookup(Map2U32Fn, symbol) orelse return Error.MissingSymbol)(first.ptr, second.ptr, output.ptr, first.len);
        },
        else => return Error.UnsupportedType,
    }
    return output;
}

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
        if (buffer.producer == null and required[@intCast(buffer.id)] and
            !bound[@intCast(buffer.id)]) return Error.MissingInput;
    }
}

fn requireF32Array(values: []?Cpu.Value, id: GraphIR.BufferId) Error![]const f32 {
    const value = values[@intCast(id)] orelse return Error.MissingValue;
    return switch (value) {
        .f32_array => |array| array,
        else => Error.UnsupportedType,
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

fn validateStructuredArrayLength(expected: ?usize, actual: usize) Error!void {
    if (expected) |count| if (count != actual) return Error.MismatchedLengths;
}

fn requireI32Array(values: []?Cpu.Value, id: GraphIR.BufferId) Error![]const i32 {
    const value = values[@intCast(id)] orelse return Error.MissingValue;
    return switch (value) {
        .i32_array => |array| array,
        else => Error.UnsupportedType,
    };
}

fn requireU32Array(values: []?Cpu.Value, id: GraphIR.BufferId) Error![]const u32 {
    const value = values[@intCast(id)] orelse return Error.MissingValue;
    return switch (value) {
        .u32_array => |array| array,
        else => Error.UnsupportedType,
    };
}

fn requireI64Array(values: []?Cpu.Value, id: GraphIR.BufferId) Error![]const i64 {
    const value = values[@intCast(id)] orelse return Error.MissingValue;
    return switch (value) {
        .i64_array => |array| array,
        else => Error.UnsupportedType,
    };
}

fn requireU64Array(values: []?Cpu.Value, id: GraphIR.BufferId) Error![]const u64 {
    const value = values[@intCast(id)] orelse return Error.MissingValue;
    return switch (value) {
        .u64_array => |array| array,
        else => Error.UnsupportedType,
    };
}

fn requireF64Array(values: []?Cpu.Value, id: GraphIR.BufferId) Error![]const f64 {
    const value = values[@intCast(id)] orelse return Error.MissingValue;
    return switch (value) {
        .f64_array => |array| array,
        else => Error.UnsupportedType,
    };
}

pub fn compare(reference: Cpu.Result, compiled: Cpu.Result, absolute_tolerance: f32, relative_tolerance: f32) Error!Comparison {
    if (!std.math.isFinite(absolute_tolerance) or !std.math.isFinite(relative_tolerance) or
        absolute_tolerance < 0 or relative_tolerance < 0) return Error.InvalidInput;
    var max_absolute_error: f32 = 0;
    var max_relative_error: f32 = 0;
    var passed = true;
    switch (reference.value) {
        .f32_array => |expected| switch (compiled.value) {
            .f32_array => |actual| {
                if (expected.len != actual.len) return Error.MismatchedLengths;
                for (expected, actual) |expected_value, actual_value| {
                    if (!std.math.isFinite(expected_value) or !std.math.isFinite(actual_value)) {
                        if (!sameNonFinite(expected_value, actual_value)) passed = false;
                        continue;
                    }
                    const absolute_error = @abs(expected_value - actual_value);
                    const denominator = @max(@abs(expected_value), std.math.floatEps(f32));
                    const relative_error = absolute_error / denominator;
                    max_absolute_error = @max(max_absolute_error, absolute_error);
                    max_relative_error = @max(max_relative_error, relative_error);
                    if (absolute_error > absolute_tolerance + relative_tolerance * @abs(expected_value)) passed = false;
                }
            },
            else => return Error.ResultTypeMismatch,
        },
        .f32_scalar => |expected| switch (compiled.value) {
            .f32_scalar => |actual| {
                if (!std.math.isFinite(expected) or !std.math.isFinite(actual)) {
                    passed = sameNonFinite(expected, actual);
                } else {
                    max_absolute_error = @abs(expected - actual);
                    max_relative_error = max_absolute_error / @max(@abs(expected), std.math.floatEps(f32));
                    passed = max_absolute_error <= absolute_tolerance + relative_tolerance * @abs(expected);
                }
            },
            else => return Error.ResultTypeMismatch,
        },
        .i32_array => |expected| switch (compiled.value) {
            .i32_array => |actual| {
                if (expected.len != actual.len) return Error.MismatchedLengths;
                passed = std.mem.eql(i32, expected, actual);
                if (!passed) {
                    max_absolute_error = 1;
                    max_relative_error = 1;
                }
            },
            else => return Error.ResultTypeMismatch,
        },
        .u32_array => |expected| switch (compiled.value) {
            .u32_array => |actual| {
                if (expected.len != actual.len) return Error.MismatchedLengths;
                passed = std.mem.eql(u32, expected, actual);
                if (!passed) {
                    max_absolute_error = 1;
                    max_relative_error = 1;
                }
            },
            else => return Error.ResultTypeMismatch,
        },
        .i32_scalar => |expected| switch (compiled.value) {
            .i32_scalar => |actual| {
                passed = expected == actual;
                if (!passed) {
                    max_absolute_error = 1;
                    max_relative_error = 1;
                }
            },
            else => return Error.ResultTypeMismatch,
        },
        .u32_scalar => |expected| switch (compiled.value) {
            .u32_scalar => |actual| {
                passed = expected == actual;
                if (!passed) {
                    max_absolute_error = 1;
                    max_relative_error = 1;
                }
            },
            else => return Error.ResultTypeMismatch,
        },
        .i64_array => |expected| switch (compiled.value) {
            .i64_array => |actual| {
                if (expected.len != actual.len) return Error.MismatchedLengths;
                passed = std.mem.eql(i64, expected, actual);
                if (!passed) {
                    max_absolute_error = 1;
                    max_relative_error = 1;
                }
            },
            else => return Error.ResultTypeMismatch,
        },
        .u64_array => |expected| switch (compiled.value) {
            .u64_array => |actual| {
                if (expected.len != actual.len) return Error.MismatchedLengths;
                passed = std.mem.eql(u64, expected, actual);
                if (!passed) {
                    max_absolute_error = 1;
                    max_relative_error = 1;
                }
            },
            else => return Error.ResultTypeMismatch,
        },
        .i64_scalar => |expected| switch (compiled.value) {
            .i64_scalar => |actual| {
                passed = expected == actual;
                if (!passed) {
                    max_absolute_error = 1;
                    max_relative_error = 1;
                }
            },
            else => return Error.ResultTypeMismatch,
        },
        .u64_scalar => |expected| switch (compiled.value) {
            .u64_scalar => |actual| {
                passed = expected == actual;
                if (!passed) {
                    max_absolute_error = 1;
                    max_relative_error = 1;
                }
            },
            else => return Error.ResultTypeMismatch,
        },
        .f64_array => |expected| switch (compiled.value) {
            .f64_array => |actual| {
                if (expected.len != actual.len) return Error.MismatchedLengths;
                for (expected, actual) |expected_value, actual_value| {
                    const absolute_error: f32 = @floatCast(@abs(expected_value - actual_value));
                    const relative_error: f32 = @floatCast(@as(f64, @floatCast(absolute_error)) / @max(@abs(expected_value), std.math.floatEps(f64)));
                    max_absolute_error = @max(max_absolute_error, absolute_error);
                    max_relative_error = @max(max_relative_error, relative_error);
                    if (absolute_error > absolute_tolerance + relative_tolerance * @as(f32, @floatCast(@abs(expected_value)))) passed = false;
                }
            },
            else => return Error.ResultTypeMismatch,
        },
        .f64_scalar => |expected| switch (compiled.value) {
            .f64_scalar => |actual| {
                max_absolute_error = @floatCast(@abs(expected - actual));
                max_relative_error = @floatCast(@as(f64, @floatCast(max_absolute_error)) / @max(@abs(expected), std.math.floatEps(f64)));
                passed = max_absolute_error <= absolute_tolerance + relative_tolerance * @as(f32, @floatCast(@abs(expected)));
            },
            else => return Error.ResultTypeMismatch,
        },
    }
    return .{
        .passed = passed,
        .max_absolute_error = max_absolute_error,
        .max_relative_error = max_relative_error,
    };
}

fn sameNonFinite(expected: f32, actual: f32) bool {
    if (std.math.isNan(expected) or std.math.isNan(actual))
        return std.math.isNan(expected) and std.math.isNan(actual);
    return expected == actual;
}

fn elapsed(start: std.Io.Clock.Timestamp, io: std.Io) u64 {
    return @intCast(start.untilNow(io).raw.nanoseconds);
}

const testing = std.testing;

test "compiled result comparison reports exact and incorrect arrays" {
    const expected = Cpu.Result{ .name = "out", .value = .{ .f32_array = @constCast(&[_]f32{ 1, 2, 3 }) } };
    const exact = try compare(expected, expected, 1e-6, 1e-5);
    try testing.expect(exact.passed);
    const different = Cpu.Result{ .name = "out", .value = .{ .f32_array = @constCast(&[_]f32{ 1, 2, 4 }) } };
    const failed = try compare(expected, different, 1e-6, 1e-5);
    try testing.expect(!failed.passed);
    try testing.expectEqual(@as(f32, 1), failed.max_absolute_error);
}

test "compiled result comparison handles non-finite values deliberately" {
    const nan = std.math.nan(f32);
    const infinity = std.math.inf(f32);
    const expected = Cpu.Result{ .name = "out", .value = .{ .f32_array = @constCast(&[_]f32{ nan, infinity, -infinity }) } };
    const equal_non_finite = try compare(expected, expected, 1e-6, 1e-5);
    try testing.expect(equal_non_finite.passed);

    const finite_substitution = Cpu.Result{ .name = "out", .value = .{ .f32_array = @constCast(&[_]f32{ 0, infinity, -infinity }) } };
    try testing.expect(!(try compare(expected, finite_substitution, 1e-6, 1e-5)).passed);

    const wrong_infinity_sign = Cpu.Result{ .name = "out", .value = .{ .f32_array = @constCast(&[_]f32{ nan, -infinity, -infinity }) } };
    try testing.expect(!(try compare(expected, wrong_infinity_sign, 1e-6, 1e-5)).passed);
    try testing.expectError(Error.InvalidInput, compare(expected, expected, -1, 1e-5));
}
