const std = @import("std");
const GraphIR = @import("../ir/tir.zig");
const Cpu = @import("../runtime/cpu.zig");
const Llvm = @import("../runtime/llvm.zig");
const Metal = @import("../runtime/metal.zig");
const Scheduler = @import("../scheduler/scheduler.zig");
const Statistics = @import("../benchmark/statistics.zig");
const ShapeBindings = @import("../ir/shapes.zig");

pub const Options = struct {
    sizes: []const usize,
    warmups: usize = 5,
    repetitions: usize = 15,
    seed: u64 = 0x48544f5f43414c49,
};

pub const ParsedArguments = struct {
    options: Options,
};

pub const Configuration = enum { cpu_llvm, gpu_metal };

pub const Row = struct {
    task: []const u8,
    opcode: []const u8,
    configuration: []const u8,
    input_count: usize,
    input_size: usize,
    output_size: usize = 0,
    /// Regression axis for execution. Matmul records approximately 2MNK,
    /// while transfer regressions continue to use input bytes.
    work_units: u64 = 0,
    repetition: usize,
    order_index: usize,
    is_warmup: bool,
    execution_ns: u64,
    gpu_device_ns: u64,
    upload_ns: u64,
    allocation_ns: u64,
    readback_ns: u64,
};

pub const MatrixShape = struct { m: u64, k: u64, n: u64 };

pub const ShapeOptions = struct {
    shapes: []const MatrixShape,
    warmups: usize = 5,
    repetitions: usize = 15,
    seed: u64 = 0x48544f5f43414c53,
};

pub fn parseShapeArguments(allocator: std.mem.Allocator, arguments: []const []const u8) !ShapeOptions {
    var options = ShapeOptions{ .shapes = &.{} };
    for (arguments) |argument| {
        if (optionValue(argument, "--shapes=")) |value| {
            options.shapes = try parseMatrixShapes(allocator, value);
        } else if (optionValue(argument, "--warmups=")) |value| {
            options.warmups = try parseUnsigned(usize, value);
        } else if (optionValue(argument, "--repetitions=")) |value| {
            options.repetitions = try parseUnsigned(usize, value);
        } else if (optionValue(argument, "--seed=")) |value| {
            options.seed = try parseUnsigned(u64, value);
        } else return error.UnknownCalibrationOption;
    }
    if (options.shapes.len < 2 or options.repetitions < 2) return error.InvalidCalibrationOptions;
    return options;
}

pub const LinearFit = struct {
    intercept_ns: f64,
    ns_per_unit: f64,
    sample_count: usize,
    r_squared: f64,
};

pub const OperationModel = struct {
    task: []const u8,
    opcode: []const u8,
    execution_unit: []const u8 = "elements",
    upload_aggregation: []const u8 = "per_input",
    cpu_execution: LinearFit,
    gpu_host_execution: LinearFit,
    gpu_device_execution: LinearFit,
    upload_per_byte: LinearFit,
    allocation_per_byte: LinearFit,
    readback_per_byte: LinearFit,
    resident_crossover_elements: ?u64,
    cold_crossover_elements: ?u64,
};

pub const Result = struct {
    csv_path: []const u8,
    json_path: []const u8,
    models: []const OperationModel,
};

const CalibrationDocument = struct {
    schema_version: u32,
    experiment: []const u8,
    source_path: []const u8,
    models: []OperationModel,
    training_sizes: []usize = &.{},
    training_shapes: []MatrixShape = &.{},
};

pub const LoadedModels = struct {
    source_path: []const u8,
    models: []const OperationModel,
    sha256: [64]u8,
    training_sizes: []const usize,
    training_shapes: []const MatrixShape,
};

const default_sizes = [_]usize{ 1_024, 4_096, 16_384, 65_536, 262_144, 1_048_576 };

pub fn parseArguments(allocator: std.mem.Allocator, arguments: []const []const u8) !ParsedArguments {
    var sizes: []const usize = &default_sizes;
    var warmups: usize = 5;
    var repetitions: usize = 15;
    var seed: u64 = 0x48544f5f43414c49;
    for (arguments) |argument| {
        if (optionValue(argument, "--sizes=")) |value| {
            sizes = try parseSizes(allocator, value);
        } else if (optionValue(argument, "--warmups=")) |value| {
            warmups = try parseUnsigned(usize, value);
        } else if (optionValue(argument, "--repetitions=")) |value| {
            repetitions = try parseUnsigned(usize, value);
        } else if (optionValue(argument, "--seed=")) |value| {
            seed = try parseUnsigned(u64, value);
        } else {
            return error.UnknownCalibrationOption;
        }
    }
    if (sizes.len < 2 or repetitions < 2) return error.InvalidCalibrationOptions;
    return .{ .options = .{
        .sizes = sizes,
        .warmups = warmups,
        .repetitions = repetitions,
        .seed = seed,
    } };
}

pub fn run(
    allocator: std.mem.Allocator,
    io: std.Io,
    source_path: []const u8,
    graph: GraphIR.ProgramIR,
    library_path: []const u8,
    metal_source: []const u8,
    compilation_ns: u64,
    options: Options,
) !Result {
    if (!Metal.available()) return error.MetalUnavailable;
    var llvm_session = try Llvm.Session.init(allocator, io, library_path);
    defer llvm_session.deinit();
    var metal_session = try Metal.Session.init(allocator, io, metal_source);
    defer metal_session.deinit();

    var rows = try std.ArrayList(Row).initCapacity(allocator, 0);
    var rng = Statistics.Rng.init(options.seed);
    for (graph.tasks) |task| {
        if (task.structured_body != null) {
            for (options.sizes) |size| try measureStructuredTask(
                allocator,
                io,
                graph,
                task,
                size,
                options,
                &llvm_session,
                &metal_session,
                &rng,
                &rows,
            );
            continue;
        }
        if (task.operations.len == 0) continue;
        for (task.operations) |operation| {
            for (options.sizes) |size| try measureOperation(
                allocator,
                io,
                graph,
                task,
                operation,
                size,
                options,
                &llvm_session,
                &metal_session,
                &rng,
                &rows,
            );
        }
    }
    if (rows.items.len == 0) return error.NoExecutableOperations;

    const models = try fitModels(allocator, graph, rows.items);
    const program_name = std.fs.path.stem(source_path);
    const directory = try std.fs.path.join(allocator, &.{ "results", "calibration", program_name });
    try std.Io.Dir.cwd().createDirPath(io, directory);
    const timestamp = std.Io.Clock.real.now(io).nanoseconds;
    const csv_path = try std.fs.path.join(allocator, &.{
        directory,
        try std.fmt.allocPrint(allocator, "calibration-{d}.csv", .{timestamp}),
    });
    const json_path = try std.fs.path.join(allocator, &.{
        directory,
        try std.fmt.allocPrint(allocator, "calibration-{d}.json", .{timestamp}),
    });
    try writeCsv(allocator, io, csv_path, rows.items);
    try writeJson(
        allocator,
        io,
        json_path,
        source_path,
        options,
        compilation_ns,
        llvm_session.library_load_ns,
        metal_session.shader_compilation_ns,
        rows.items,
        models,
    );
    return .{ .csv_path = csv_path, .json_path = json_path, .models = models };
}

pub fn runShapes(
    allocator: std.mem.Allocator,
    io: std.Io,
    source_path: []const u8,
    source_graph: GraphIR.ProgramIR,
    library_path: []const u8,
    metal_source: []const u8,
    compilation_ns: u64,
    options: ShapeOptions,
) !Result {
    if (!Metal.available()) return error.MetalUnavailable;
    var llvm_session = try Llvm.Session.init(allocator, io, library_path);
    defer llvm_session.deinit();
    var metal_session = try Metal.Session.init(allocator, io, metal_source);
    defer metal_session.deinit();
    var rows = try std.ArrayList(Row).initCapacity(allocator, 0);
    var rng = Statistics.Rng.init(options.seed);
    for (options.shapes) |shape| {
        var graph = try ShapeBindings.cloneProgram(allocator, source_graph);
        const bindings = [_]ShapeBindings.Binding{
            .{ .name = "m", .value = shape.m }, .{ .name = "k", .value = shape.k }, .{ .name = "n", .value = shape.n },
        };
        try ShapeBindings.bindProgram(allocator, &graph, &bindings);
        for (graph.tasks) |task| for (task.operations) |operation| {
            if (operation.kind != .matmul) return error.ShapeCalibrationRequiresMatmul;
            try measureMatrixShape(allocator, io, graph, task, operation, shape, options, &llvm_session, &metal_session, &rng, &rows);
        };
    }
    if (rows.items.len == 0) return error.NoExecutableOperations;
    const models = try fitModels(allocator, source_graph, rows.items);
    for (models) |*model| model.upload_aggregation = "combined_inputs";
    const directory = try std.fs.path.join(allocator, &.{ "results", "calibration", std.fs.path.stem(source_path) });
    try std.Io.Dir.cwd().createDirPath(io, directory);
    const timestamp = std.Io.Clock.real.now(io).nanoseconds;
    const csv_path = try std.fs.path.join(allocator, &.{ directory, try std.fmt.allocPrint(allocator, "shape-calibration-{d}.csv", .{timestamp}) });
    const json_path = try std.fs.path.join(allocator, &.{ directory, try std.fmt.allocPrint(allocator, "shape-calibration-{d}.json", .{timestamp}) });
    try writeCsv(allocator, io, csv_path, rows.items);
    try writeShapeJson(allocator, io, json_path, source_path, options, compilation_ns, llvm_session.library_load_ns, metal_session.shader_compilation_ns, rows.items, models);
    return .{ .csv_path = csv_path, .json_path = json_path, .models = models };
}

fn measureMatrixShape(
    allocator: std.mem.Allocator,
    io: std.Io,
    graph: GraphIR.ProgramIR,
    task: GraphIR.TaskIR,
    operation: GraphIR.OperationIR,
    shape: MatrixShape,
    options: ShapeOptions,
    llvm_session: *Llvm.Session,
    metal_session: *Metal.Session,
    rng: *Statistics.Rng,
    rows: *std.ArrayList(Row),
) !void {
    const left_count = try std.math.mul(usize, @intCast(shape.m), @intCast(shape.k));
    const right_count = try std.math.mul(usize, @intCast(shape.k), @intCast(shape.n));
    const output_count = try std.math.mul(usize, @intCast(shape.m), @intCast(shape.n));
    const total_input = try std.math.add(usize, left_count, right_count);
    const work_units = shape.m *| shape.k *| shape.n *| 2;
    const host_inputs = try allocator.alloc([]f32, 2);
    host_inputs[0] = try generatedValues(allocator, left_count, 0);
    host_inputs[1] = try generatedValues(allocator, right_count, 17);
    const metal_inputs = try allocator.alloc(Metal.Buffer, 2);
    for (host_inputs, metal_inputs) |input, *buffer| buffer.* = try metal_session.createBuffer(input, input.len);
    defer for (metal_inputs) |*buffer| buffer.deinit();
    var metal_output = try metal_session.createBuffer(null, output_count);
    defer metal_output.deinit();
    const dimensions = Cpu.MatmulDimensions{ .rows = @intCast(shape.m), .inner = @intCast(shape.k), .columns = @intCast(shape.n) };
    const symbol = try allocator.dupeZ(u8, task.name);
    for (0..options.warmups + options.repetitions) |round| {
        const is_warmup = round < options.warmups;
        const repetition = if (is_warmup) round else round - options.warmups;
        var order = [_]Configuration{ .cpu_llvm, .gpu_metal };
        if (rng.next() & 1 == 1) std.mem.swap(Configuration, &order[0], &order[1]);
        for (order, 0..) |configuration, order_index| {
            var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
            defer arena.deinit();
            var row = Row{
                .task = task.name,
                .opcode = @tagName(operation.opcode),
                .configuration = @tagName(configuration),
                .input_count = 1,
                .input_size = total_input,
                .output_size = output_count,
                .work_units = work_units,
                .repetition = repetition,
                .order_index = order_index,
                .is_warmup = is_warmup,
                .execution_ns = 0,
                .gpu_device_ns = 0,
                .upload_ns = 0,
                .allocation_ns = 0,
                .readback_ns = 0,
            };
            switch (configuration) {
                .cpu_llvm => {
                    const values = try makeValues(arena.allocator(), graph, operation, host_inputs);
                    row.execution_ns = try llvm_session.runOperation(arena.allocator(), task.name, operation, values);
                },
                .gpu_metal => {
                    const timing = try metal_session.runMatmulBuffers(symbol, metal_inputs[0], metal_inputs[1], metal_output, dimensions);
                    row.execution_ns = timing.host_ns;
                    row.gpu_device_ns = timing.gpu_ns;
                    if (!is_warmup) {
                        const upload_start = std.Io.Clock.Timestamp.now(io, .awake);
                        var upload_left = try metal_session.createBuffer(host_inputs[0], left_count);
                        var upload_right = try metal_session.createBuffer(host_inputs[1], right_count);
                        row.upload_ns = elapsed(upload_start, io);
                        upload_left.deinit();
                        upload_right.deinit();
                        const allocation_start = std.Io.Clock.Timestamp.now(io, .awake);
                        var allocated = try metal_session.createBuffer(null, output_count);
                        row.allocation_ns = elapsed(allocation_start, io);
                        allocated.deinit();
                        const readback = try arena.allocator().alloc(f32, output_count);
                        const readback_start = std.Io.Clock.Timestamp.now(io, .awake);
                        try metal_session.readBuffer(metal_output, readback);
                        row.readback_ns = elapsed(readback_start, io);
                    }
                },
            }
            try rows.append(allocator, row);
        }
    }
    var validation = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer validation.deinit();
    const values = try makeValues(validation.allocator(), graph, operation, host_inputs);
    _ = try llvm_session.runOperation(validation.allocator(), task.name, operation, values);
    const gpu_output = try validation.allocator().alloc(f32, output_count);
    try metal_session.readBuffer(metal_output, gpu_output);
    const comparison = try Llvm.compare(
        .{ .name = task.name, .value = values[@intCast(operation.output)] orelse return error.MissingValue },
        .{ .name = task.name, .value = .{ .f32_array = gpu_output } },
        1e-5,
        1e-4,
    );
    if (!comparison.passed) return error.CorrectnessValidationFailed;
}

fn generatedValues(allocator: std.mem.Allocator, count: usize, offset: usize) ![]f32 {
    const values = try allocator.alloc(f32, count);
    for (values, 0..) |*value, index| value.* = @as(f32, @floatFromInt((index + offset) % 1024)) / 1024.0;
    return values;
}

pub fn loadModels(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
) !LoadedModels {
    const contents = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
    const document = try std.json.parseFromSliceLeaky(
        CalibrationDocument,
        allocator,
        contents,
        .{ .ignore_unknown_fields = true },
    );
    if (document.schema_version != 1 or
        !std.mem.eql(u8, document.experiment, "hardware_calibration") or
        document.models.len == 0) return error.InvalidCalibrationFile;
    for (document.models) |model| {
        if (model.task.len == 0 or model.opcode.len == 0 or
            model.cpu_execution.sample_count < 2 or model.gpu_host_execution.sample_count < 2)
            return error.InvalidCalibrationFile;
    }
    return .{
        .source_path = document.source_path,
        .models = document.models,
        .sha256 = sha256(contents),
        .training_sizes = document.training_sizes,
        .training_shapes = document.training_shapes,
    };
}

/// Converts fitted calibration equations into the scheduler's concrete cost
/// table for one held-out input size. The scheduler itself remains independent
/// of JSON and calibration-file ownership.
pub fn calibratedTaskCosts(
    allocator: std.mem.Allocator,
    graph: GraphIR.ProgramIR,
    element_count: usize,
    models: []const OperationModel,
) ![]Scheduler.TaskCost {
    const costs = try allocator.alloc(Scheduler.TaskCost, graph.tasks.len);
    const upload_fit = averageTransferFit(models, .upload);
    const readback_fit = averageTransferFit(models, .readback);
    for (graph.tasks, costs) |task, *cost| {
        if (task.operations.len == 0 and task.structured_body == null) {
            const input_bytes = if (task.inputs.len == 0)
                0
            else
                bufferByteCount(graph, task.inputs[0], element_count);
            const readback = evaluateFit(readback_fit, @floatFromInt(input_bytes));
            cost.* = .{
                .task_id = task.id,
                .element_count = element_count,
                .cpu_ns = 0,
                .gpu_ns = 0,
                .gpu_to_cpu_ns = readback,
                .final_readback_ns = readback,
                .calibrated = true,
            };
            continue;
        }
        const operation = if (task.structured_body != null)
            structuredOperation(task)
        else
            task.operations[0];
        const model_opcode = if (task.structured_body != null) "structured" else @tagName(operation.opcode);
        const model = findModel(models, task.name, model_opcode) orelse
            return error.MissingCalibrationModel;
        const execution_units: u64 = if (std.mem.eql(u8, model.execution_unit, "estimated_operations"))
            Scheduler.operationWorkUnits(operation, @intCast(element_count))
        else
            @intCast(element_count);
        const output_bytes: u64 = if (operation.kind == .reduce)
            @sizeOf(f32)
        else
            resolvedBufferByteCount(graph, operation.output, element_count);
        var total_input_bytes: u64 = 0;
        var per_input_uploads: u64 = 0;
        for (operation.inputs) |input_id| {
            const bytes = resolvedBufferByteCount(graph, input_id, element_count);
            total_input_bytes = std.math.add(u64, total_input_bytes, bytes) catch return error.CostOverflow;
            per_input_uploads = std.math.add(u64, per_input_uploads, evaluateFit(upload_fit, @floatFromInt(bytes))) catch
                return error.CostOverflow;
        }
        const input_uploads = if (std.mem.eql(u8, model.upload_aggregation, "combined_inputs"))
            evaluateFit(model.upload_per_byte, @floatFromInt(total_input_bytes))
        else
            per_input_uploads;
        const task_elements = resolvedBufferElementCount(graph, operation.output) orelse @as(u64, @intCast(element_count));
        const allocation = evaluateFit(model.allocation_per_byte, @floatFromInt(output_bytes));
        cost.* = .{
            .task_id = task.id,
            .element_count = task_elements,
            .cpu_ns = evaluateFit(model.cpu_execution, @floatFromInt(execution_units)),
            .gpu_ns = std.math.add(
                u64,
                evaluateFit(model.gpu_host_execution, @floatFromInt(execution_units)),
                allocation,
            ) catch return error.CostOverflow,
            .transition_ns = input_uploads,
            .cpu_to_gpu_ns = input_uploads,
            .gpu_to_cpu_ns = evaluateFit(readback_fit, @floatFromInt(output_bytes)),
            .final_readback_ns = evaluateFit(model.readback_per_byte, @floatFromInt(output_bytes)),
            .calibrated = true,
            .resident_gpu_threshold_elements = model.resident_crossover_elements,
            .cold_gpu_threshold_elements = model.cold_crossover_elements,
        };
    }
    return costs;
}

fn resolvedBufferByteCount(graph: GraphIR.ProgramIR, buffer_id: GraphIR.BufferId, fallback: usize) u64 {
    const buffer = graph.bufferById(buffer_id);
    const elements = resolvedBufferElementCount(graph, buffer_id) orelse @as(u64, @intCast(fallback));
    const scalar = switch (buffer.type_expr) {
        .scalar => |value| value,
        .array => |child| switch (child.*) {
            .scalar => |value| value,
            else => return elements *| 4,
        },
        .matrix => |child| switch (child.*) {
            .scalar => |value| value,
            else => return elements *| 4,
        },
    };
    const width: u64 = switch (scalar) {
        .bool, .i8, .u8 => 1,
        .i16, .u16, .f16 => 2,
        .i32, .u32, .f32 => 4,
        .i64, .u64, .f64, .string => 8,
    };
    return elements *| width;
}

fn resolvedBufferElementCount(graph: GraphIR.ProgramIR, buffer_id: GraphIR.BufferId) ?u64 {
    return switch (graph.bufferById(buffer_id).shape) {
        .scalar => 1,
        .array => |dimension| switch (dimension) {
            .constant => |value| value,
            .symbolic => null,
        },
        .matrix => |matrix| switch (matrix.rows) {
            .symbolic => null,
            .constant => |rows| switch (matrix.columns) {
                .constant => |columns| rows *| columns,
                .symbolic => null,
            },
        },
        .dynamic_array, .dynamic_matrix => null,
    };
}

fn bufferByteCount(graph: GraphIR.ProgramIR, buffer_id: GraphIR.BufferId, element_count: usize) u64 {
    return switch (graph.bufferById(buffer_id).type_expr) {
        .scalar => @sizeOf(f32),
        .array, .matrix => std.math.mul(u64, @intCast(element_count), @sizeOf(f32)) catch
            std.math.maxInt(u64),
    };
}

const TransferMetric = enum { upload, readback };

fn averageTransferFit(models: []const OperationModel, metric: TransferMetric) LinearFit {
    var count: usize = 0;
    var intercept: f64 = 0;
    var slope: f64 = 0;
    for (models) |model| {
        // Map outputs scale with input size and therefore provide the cleanest
        // readback bandwidth fit. Fall back to all models for reduction-only
        // calibration files.
        if (metric == .readback and std.mem.eql(u8, model.opcode, "sum")) continue;
        const value = if (metric == .upload) model.upload_per_byte else model.readback_per_byte;
        intercept += value.intercept_ns;
        slope += value.ns_per_unit;
        count += 1;
    }
    if (count == 0) {
        for (models) |model| {
            const value = if (metric == .upload) model.upload_per_byte else model.readback_per_byte;
            intercept += value.intercept_ns;
            slope += value.ns_per_unit;
            count += 1;
        }
    }
    const divisor: f64 = @floatFromInt(count);
    return .{
        .intercept_ns = intercept / divisor,
        .ns_per_unit = slope / divisor,
        .sample_count = count,
        .r_squared = 0,
    };
}

fn findModel(models: []const OperationModel, task: []const u8, opcode: []const u8) ?OperationModel {
    for (models) |model| {
        if (std.mem.eql(u8, model.task, task) and std.mem.eql(u8, model.opcode, opcode)) return model;
    }
    return null;
}

fn evaluateFit(value: LinearFit, units: f64) u64 {
    const estimate = value.intercept_ns + value.ns_per_unit * units;
    if (!std.math.isFinite(estimate) or estimate <= 0) return 0;
    if (estimate >= @as(f64, @floatFromInt(std.math.maxInt(u64)))) return std.math.maxInt(u64);
    return @intFromFloat(@ceil(estimate));
}

fn measureOperation(
    allocator: std.mem.Allocator,
    io: std.Io,
    graph: GraphIR.ProgramIR,
    task: GraphIR.TaskIR,
    operation: GraphIR.OperationIR,
    size: usize,
    options: Options,
    llvm_session: *Llvm.Session,
    metal_session: *Metal.Session,
    rng: *Statistics.Rng,
    rows: *std.ArrayList(Row),
) !void {
    const host_inputs = try allocator.alloc([]f32, operation.inputs.len);
    for (host_inputs, 0..) |*input, input_index| {
        input.* = try allocator.alloc(f32, size);
        for (input.*, 0..) |*value, index| {
            value.* = @as(f32, @floatFromInt((index + input_index * 17) % 1024)) / 1024.0;
        }
    }
    const metal_inputs = try allocator.alloc(Metal.Buffer, operation.inputs.len);
    for (host_inputs, metal_inputs) |input, *buffer| buffer.* = try metal_session.createBuffer(input, input.len);
    defer for (metal_inputs) |*buffer| buffer.deinit();
    const dimensions = if (operation.kind == .matmul)
        try Cpu.resolveMatmulDimensionsForLengths(operation, size, size)
    else
        null;
    const output_length: usize = if (operation.kind == .reduce)
        1
    else if (dimensions) |resolved|
        try resolved.outputElementCount()
    else
        size;
    var metal_output = try metal_session.createBuffer(null, output_length);
    defer metal_output.deinit();
    const symbol = try allocator.dupeZ(u8, task.name);

    const total_rounds = options.warmups + options.repetitions;
    for (0..total_rounds) |round| {
        const is_warmup = round < options.warmups;
        const repetition = if (is_warmup) round else round - options.warmups;
        var order = [_]Configuration{ .cpu_llvm, .gpu_metal };
        if (rng.next() & 1 == 1) std.mem.swap(Configuration, &order[0], &order[1]);
        for (order, 0..) |configuration, order_index| {
            var trial_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
            defer trial_arena.deinit();
            const trial_allocator = trial_arena.allocator();
            var row = Row{
                .task = task.name,
                .opcode = @tagName(operation.opcode),
                .configuration = @tagName(configuration),
                .input_count = operation.inputs.len,
                .input_size = size,
                .work_units = if (operation.kind == .matmul)
                    Scheduler.operationWorkUnits(operation, @intCast(size))
                else
                    @intCast(size),
                .repetition = repetition,
                .order_index = order_index,
                .is_warmup = is_warmup,
                .execution_ns = 0,
                .gpu_device_ns = 0,
                .upload_ns = 0,
                .allocation_ns = 0,
                .readback_ns = 0,
            };
            switch (configuration) {
                .cpu_llvm => {
                    const values = try makeValues(trial_allocator, graph, operation, host_inputs);
                    row.execution_ns = try llvm_session.runOperation(
                        trial_allocator,
                        task.name,
                        operation,
                        values,
                    );
                },
                .gpu_metal => {
                    const timing = if (dimensions) |resolved|
                        try metal_session.runMatmulBuffers(
                            symbol,
                            metal_inputs[0],
                            metal_inputs[1],
                            metal_output,
                            resolved,
                        )
                    else
                        try metal_session.runBuffers(
                            trial_allocator,
                            symbol,
                            metal_inputs,
                            metal_output,
                            size,
                            operation.kind == .reduce,
                        );
                    row.execution_ns = timing.host_ns;
                    row.gpu_device_ns = timing.gpu_ns;
                    if (!is_warmup) {
                        const upload_start = std.Io.Clock.Timestamp.now(io, .awake);
                        var uploaded = try metal_session.createBuffer(host_inputs[0], size);
                        row.upload_ns = elapsed(upload_start, io);
                        uploaded.deinit();

                        const allocation_start = std.Io.Clock.Timestamp.now(io, .awake);
                        var allocated = try metal_session.createBuffer(null, output_length);
                        row.allocation_ns = elapsed(allocation_start, io);
                        allocated.deinit();

                        const readback = try trial_allocator.alloc(f32, output_length);
                        const readback_start = std.Io.Clock.Timestamp.now(io, .awake);
                        try metal_session.readBuffer(metal_output, readback);
                        row.readback_ns = elapsed(readback_start, io);
                    }
                },
            }
            try rows.append(allocator, row);
        }
    }

    // Validate the resident GPU result once per size after timing is complete.
    var validation_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer validation_arena.deinit();
    const validation_allocator = validation_arena.allocator();
    const cpu_values = try makeValues(validation_allocator, graph, operation, host_inputs);
    _ = try llvm_session.runOperation(validation_allocator, task.name, operation, cpu_values);
    const gpu_output = try validation_allocator.alloc(f32, output_length);
    try metal_session.readBuffer(metal_output, gpu_output);
    const output_name = graph.bufferById(operation.output).name;
    const cpu_result = Cpu.Result{
        .name = output_name,
        .value = cpu_values[@intCast(operation.output)] orelse return error.MissingValue,
    };
    const gpu_result = Cpu.Result{
        .name = output_name,
        .value = if (operation.kind == .reduce)
            .{ .f32_scalar = gpu_output[0] }
        else
            .{ .f32_array = gpu_output },
    };
    const comparison = try Llvm.compare(cpu_result, gpu_result, 1e-5, 1e-4);
    if (!comparison.passed) return error.CorrectnessValidationFailed;
}

/// Measures one user-written parallel task with the same separation used for
/// fixed operations: resident execution is timed independently from upload,
/// output allocation, and readback. This keeps calibrated scheduler costs
/// meaningful after HTO's language grew beyond its original fixed primitives.
fn measureStructuredTask(
    allocator: std.mem.Allocator,
    io: std.Io,
    graph: GraphIR.ProgramIR,
    task: GraphIR.TaskIR,
    size: usize,
    options: Options,
    llvm_session: *Llvm.Session,
    metal_session: *Metal.Session,
    rng: *Statistics.Rng,
    rows: *std.ArrayList(Row),
) !void {
    const base_values = try makeStructuredValues(allocator, graph, task, size);
    const symbol = try allocator.dupeZ(u8, task.name);
    const resident_inputs = try allocator.alloc(Metal.Buffer, task.inputs.len);
    for (task.inputs, resident_inputs) |input_id, *buffer|
        buffer.* = try metal_session.createValueBuffer(base_values[@intCast(input_id)] orelse return error.MissingValue);
    defer for (resident_inputs) |*buffer| buffer.deinit();
    var resident_output = try metal_session.createBuffer(null, size);
    defer resident_output.deinit();

    const total_rounds = options.warmups + options.repetitions;
    for (0..total_rounds) |round| {
        const is_warmup = round < options.warmups;
        const repetition = if (is_warmup) round else round - options.warmups;
        var order = [_]Configuration{ .cpu_llvm, .gpu_metal };
        if (rng.next() & 1 == 1) std.mem.swap(Configuration, &order[0], &order[1]);
        for (order, 0..) |configuration, order_index| {
            var trial_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
            defer trial_arena.deinit();
            const values = try cloneValueTable(trial_arena.allocator(), base_values);
            var row = Row{
                .task = task.name,
                .opcode = "structured",
                .configuration = @tagName(configuration),
                .input_count = task.inputs.len,
                .input_size = size,
                .output_size = size,
                .work_units = @intCast(size),
                .repetition = repetition,
                .order_index = order_index,
                .is_warmup = is_warmup,
                .execution_ns = 0,
                .gpu_device_ns = 0,
                .upload_ns = 0,
                .allocation_ns = 0,
                .readback_ns = 0,
            };
            switch (configuration) {
                .cpu_llvm => row.execution_ns = try llvm_session.runStructuredTask(
                    trial_arena.allocator(),
                    graph,
                    task,
                    values,
                ),
                .gpu_metal => {
                    const execution = try metal_session.runStructuredBuffers(
                        trial_arena.allocator(),
                        symbol,
                        resident_inputs,
                        resident_output,
                        size,
                    );
                    row.execution_ns = execution.host_ns;
                    row.gpu_device_ns = execution.gpu_ns;
                    if (!is_warmup) {
                        const upload_start = std.Io.Clock.Timestamp.now(io, .awake);
                        for (task.inputs) |input_id| {
                            var uploaded = try metal_session.createValueBuffer(values[@intCast(input_id)] orelse return error.MissingValue);
                            uploaded.deinit();
                        }
                        row.upload_ns = elapsed(upload_start, io);

                        const allocation_start = std.Io.Clock.Timestamp.now(io, .awake);
                        var allocated = try metal_session.createBuffer(null, size);
                        row.allocation_ns = elapsed(allocation_start, io);
                        allocated.deinit();

                        const readback_start = std.Io.Clock.Timestamp.now(io, .awake);
                        _ = try metal_session.readValue(trial_arena.allocator(), resident_output, false);
                        row.readback_ns = elapsed(readback_start, io);
                    }
                },
            }
            try rows.append(allocator, row);
        }
    }

    var validation = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer validation.deinit();
    const cpu_values = try cloneValueTable(validation.allocator(), base_values);
    _ = try llvm_session.runStructuredTask(validation.allocator(), graph, task, cpu_values);
    _ = try metal_session.runStructuredBuffers(validation.allocator(), symbol, resident_inputs, resident_output, size);
    const gpu_value = try metal_session.readValue(validation.allocator(), resident_output, false);
    const output_id = task.output orelse return error.MissingValue;
    const comparison = try Llvm.compare(
        .{ .name = graph.bufferById(output_id).name, .value = cpu_values[@intCast(output_id)] orelse return error.MissingValue },
        .{ .name = graph.bufferById(output_id).name, .value = gpu_value },
        1e-5,
        1e-4,
    );
    if (!comparison.passed) return error.CorrectnessValidationFailed;
}

fn makeStructuredValues(
    allocator: std.mem.Allocator,
    graph: GraphIR.ProgramIR,
    task: GraphIR.TaskIR,
    size: usize,
) ![]?Cpu.Value {
    const values = try allocator.alloc(?Cpu.Value, graph.buffers.len);
    @memset(values, null);
    for (task.inputs, 0..) |input_id, input_index| {
        const buffer = graph.bufferById(input_id);
        values[@intCast(input_id)] = switch (buffer.type_expr) {
            .scalar => |scalar| switch (scalar) {
                .f32 => .{ .f32_scalar = 0.5 + @as(f32, @floatFromInt(input_index)) * 0.125 },
                else => return error.UnsupportedType,
            },
            .array => |child| switch (child.*) {
                .scalar => |scalar| switch (scalar) {
                    .f32 => generated: {
                        const input = try allocator.alloc(f32, size);
                        for (input, 0..) |*value, index|
                            value.* = @as(f32, @floatFromInt((index + input_index * 17) % 1024)) / 1024.0;
                        break :generated .{ .f32_array = input };
                    },
                    else => return error.UnsupportedType,
                },
                else => return error.UnsupportedType,
            },
            else => return error.UnsupportedType,
        };
    }
    return values;
}

fn cloneValueTable(allocator: std.mem.Allocator, source: []const ?Cpu.Value) ![]?Cpu.Value {
    const values = try allocator.alloc(?Cpu.Value, source.len);
    for (source, values) |value, *destination|
        destination.* = if (value) |present| try cloneValue(allocator, present) else null;
    return values;
}

fn cloneValue(allocator: std.mem.Allocator, value: Cpu.Value) !Cpu.Value {
    return switch (value) {
        .f32_scalar => |scalar| .{ .f32_scalar = scalar },
        .f32_array => |array| .{ .f32_array = try allocator.dupe(f32, array) },
        else => error.UnsupportedType,
    };
}

fn makeValues(
    allocator: std.mem.Allocator,
    graph: GraphIR.ProgramIR,
    operation: GraphIR.OperationIR,
    host_inputs: []const []f32,
) ![]?Cpu.Value {
    const values = try allocator.alloc(?Cpu.Value, graph.buffers.len);
    @memset(values, null);
    for (operation.inputs, host_inputs) |buffer_id, input| {
        values[@intCast(buffer_id)] = .{ .f32_array = input };
    }
    return values;
}

const Metric = enum { cpu, gpu_host, gpu_device, upload, allocation, readback, cold_gpu };

fn fitModels(allocator: std.mem.Allocator, graph: GraphIR.ProgramIR, rows: []const Row) ![]OperationModel {
    var models = try std.ArrayList(OperationModel).initCapacity(allocator, 0);
    for (graph.tasks) |task| {
        if (task.structured_body != null) {
            const operation = structuredOperation(task);
            const cpu = fit(rows, task.name, .cpu);
            const gpu_host = fit(rows, task.name, .gpu_host);
            const gpu_device = fit(rows, task.name, .gpu_device);
            const upload = fit(rows, task.name, .upload);
            const allocation = fit(rows, task.name, .allocation);
            const readback = fit(rows, task.name, .readback);
            const cold_gpu = fit(rows, task.name, .cold_gpu);
            try models.append(allocator, .{
                .task = task.name,
                .opcode = "structured",
                .upload_aggregation = "combined_inputs",
                .cpu_execution = cpu,
                .gpu_host_execution = gpu_host,
                .gpu_device_execution = gpu_device,
                .upload_per_byte = scaleXToBytes(upload),
                .allocation_per_byte = scaleXToBytes(allocation),
                .readback_per_byte = scaleXToBytes(readback),
                .resident_crossover_elements = crossoverElements(operation, cpu, gpu_host),
                .cold_crossover_elements = crossoverElements(operation, cpu, cold_gpu),
            });
            continue;
        }
        if (task.operations.len == 0) continue;
        for (task.operations) |operation| {
            const cpu = fit(rows, task.name, .cpu);
            const gpu_host = fit(rows, task.name, .gpu_host);
            const gpu_device = fit(rows, task.name, .gpu_device);
            const upload = fit(rows, task.name, .upload);
            const allocation = fit(rows, task.name, .allocation);
            const readback = fit(rows, task.name, .readback);
            const cold_gpu = fit(rows, task.name, .cold_gpu);
            try models.append(allocator, .{
                .task = task.name,
                .opcode = @tagName(operation.opcode),
                .execution_unit = if (operation.kind == .matmul) "estimated_operations" else "elements",
                .cpu_execution = cpu,
                .gpu_host_execution = gpu_host,
                .gpu_device_execution = gpu_device,
                .upload_per_byte = scaleXToBytes(upload),
                .allocation_per_byte = scaleXToBytes(allocation),
                .readback_per_byte = scaleXToBytes(readback),
                .resident_crossover_elements = crossoverElements(operation, cpu, gpu_host),
                .cold_crossover_elements = crossoverElements(operation, cpu, cold_gpu),
            });
        }
    }
    return models.toOwnedSlice(allocator);
}

fn structuredOperation(task: GraphIR.TaskIR) GraphIR.OperationIR {
    return .{
        .kind = .structured,
        .opcode = .identity,
        .inputs = task.inputs,
        .output = task.output.?,
    };
}

fn fit(rows: []const Row, task: []const u8, metric: Metric) LinearFit {
    var count: usize = 0;
    var sum_x: f64 = 0;
    var sum_y: f64 = 0;
    var sum_xx: f64 = 0;
    var sum_xy: f64 = 0;
    for (rows) |row| {
        if (row.is_warmup or !std.mem.eql(u8, row.task, task) or !matchesMetric(row, metric)) continue;
        const x: f64 = @floatFromInt(regressionUnits(row, metric));
        const y = metricValue(row, metric);
        count += 1;
        sum_x += x;
        sum_y += y;
        sum_xx += x * x;
        sum_xy += x * y;
    }
    if (count < 2) return .{ .intercept_ns = 0, .ns_per_unit = 0, .sample_count = count, .r_squared = 0 };
    const n: f64 = @floatFromInt(count);
    const denominator = n * sum_xx - sum_x * sum_x;
    const slope = if (denominator == 0) 0 else (n * sum_xy - sum_x * sum_y) / denominator;
    const intercept = (sum_y - slope * sum_x) / n;
    const mean_y = sum_y / n;
    var residual: f64 = 0;
    var total: f64 = 0;
    for (rows) |row| {
        if (row.is_warmup or !std.mem.eql(u8, row.task, task) or !matchesMetric(row, metric)) continue;
        const x: f64 = @floatFromInt(regressionUnits(row, metric));
        const y = metricValue(row, metric);
        const error_value = y - (intercept + slope * x);
        residual += error_value * error_value;
        const centered = y - mean_y;
        total += centered * centered;
    }
    return .{
        .intercept_ns = @max(0, intercept),
        .ns_per_unit = @max(0, slope),
        .sample_count = count,
        .r_squared = if (total == 0) 1 else 1 - residual / total,
    };
}

fn regressionUnits(row: Row, metric: Metric) u64 {
    return switch (metric) {
        .cpu, .gpu_host, .gpu_device, .cold_gpu => if (row.work_units == 0) row.input_size else row.work_units,
        .upload => row.input_size,
        .allocation, .readback => if (row.output_size == 0) row.input_size else row.output_size,
    };
}

fn matchesMetric(row: Row, metric: Metric) bool {
    return switch (metric) {
        .cpu => std.mem.eql(u8, row.configuration, @tagName(Configuration.cpu_llvm)),
        else => std.mem.eql(u8, row.configuration, @tagName(Configuration.gpu_metal)),
    };
}

fn metricValue(row: Row, metric: Metric) f64 {
    return @floatFromInt(switch (metric) {
        .cpu, .gpu_host => row.execution_ns,
        .gpu_device => row.gpu_device_ns,
        .upload => row.upload_ns,
        .allocation => row.allocation_ns,
        .readback => row.readback_ns,
        .cold_gpu => row.execution_ns + row.upload_ns * row.input_count + row.allocation_ns + row.readback_ns,
    });
}

fn scaleXToBytes(value: LinearFit) LinearFit {
    var result = value;
    result.ns_per_unit /= @sizeOf(f32);
    return result;
}

fn crossover(cpu: LinearFit, gpu: LinearFit) ?u64 {
    const denominator = cpu.ns_per_unit - gpu.ns_per_unit;
    if (denominator <= 0) return null;
    const value = (gpu.intercept_ns - cpu.intercept_ns) / denominator;
    if (!std.math.isFinite(value) or value <= 0 or value >= @as(f64, @floatFromInt(std.math.maxInt(u64)))) return null;
    return @intFromFloat(@ceil(value));
}

fn crossoverElements(operation: GraphIR.OperationIR, cpu: LinearFit, gpu: LinearFit) ?u64 {
    const units = crossover(cpu, gpu) orelse return null;
    if (operation.kind != .matmul) return units;
    const products = units / 2 + units % 2;
    const dimension = integerCubeRootCeil(products);
    return dimension *| dimension;
}

fn integerCubeRootCeil(value: u64) u64 {
    if (value <= 1) return value;
    var low: u64 = 1;
    var high: u64 = @min(value, 2_642_246); // ceil(cuberoot(maxInt(u64)))
    while (low < high) {
        const middle = low + (high - low) / 2;
        const square = std.math.mul(u64, middle, middle) catch std.math.maxInt(u64);
        const cube = std.math.mul(u64, square, middle) catch std.math.maxInt(u64);
        const cube_at_least_value = cube >= value;
        if (cube_at_least_value) high = middle else low = middle + 1;
    }
    return low;
}

fn writeCsv(allocator: std.mem.Allocator, io: std.Io, path: []const u8, rows: []const Row) !void {
    var output: std.Io.Writer.Allocating = .init(allocator);
    try output.writer.writeAll(
        "task,opcode,configuration,input_count,input_size,output_size,work_units,repetition,order_index,is_warmup,execution_ns,gpu_device_ns,upload_ns,allocation_ns,readback_ns\n",
    );
    for (rows) |row| try output.writer.print("{s},{s},{s},{d},{d},{d},{d},{d},{d},{s},{d},{d},{d},{d},{d}\n", .{
        row.task,
        row.opcode,
        row.configuration,
        row.input_count,
        row.input_size,
        row.output_size,
        row.work_units,
        row.repetition,
        row.order_index,
        if (row.is_warmup) "true" else "false",
        row.execution_ns,
        row.gpu_device_ns,
        row.upload_ns,
        row.allocation_ns,
        row.readback_ns,
    });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = output.written() });
}

fn writeShapeJson(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    source_path: []const u8,
    options: ShapeOptions,
    compilation_ns: u64,
    library_load_ns: u64,
    shader_compilation_ns: u64,
    rows: []const Row,
    models: []const OperationModel,
) !void {
    const value = .{
        .schema_version = 1,
        .experiment = "hardware_calibration",
        .calibration_kind = "rectangular_matrix_shapes",
        .source_path = source_path,
        .training_shapes = options.shapes,
        .options = options,
        .compilation_ns = compilation_ns,
        .library_load_ns = library_load_ns,
        .shader_compilation_ns = shader_compilation_ns,
        .methodology = .{
            .training_data_only = true,
            .evaluation_separation = "shape configurations in this file must be excluded from study-shapes evaluation",
            .execution_regression = "CPU and GPU execution fitted against 2MKN operations",
            .transfer_regression = "upload fitted against both input matrices; allocation and readback against MN output elements",
            .randomization = "CPU and GPU order randomized within each shape and round",
        },
        .models = models,
        .raw_measurements = rows,
    };
    var output: std.Io.Writer.Allocating = .init(allocator);
    try output.writer.print("{f}\n", .{std.json.fmt(value, .{ .whitespace = .indent_2 })});
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = output.written() });
}

fn parseMatrixShapes(allocator: std.mem.Allocator, value: []const u8) ![]const MatrixShape {
    var shapes = try std.ArrayList(MatrixShape).initCapacity(allocator, 0);
    var items = std.mem.splitScalar(u8, value, ',');
    while (items.next()) |item| {
        var dimensions = std.mem.splitScalar(u8, item, 'x');
        const m = try parseUnsigned(u64, dimensions.next() orelse return error.InvalidCalibrationOptions);
        const k = try parseUnsigned(u64, dimensions.next() orelse return error.InvalidCalibrationOptions);
        const n = try parseUnsigned(u64, dimensions.next() orelse return error.InvalidCalibrationOptions);
        if (dimensions.next() != null or m == 0 or k == 0 or n == 0) return error.InvalidCalibrationOptions;
        try shapes.append(allocator, .{ .m = m, .k = k, .n = n });
    }
    return shapes.toOwnedSlice(allocator);
}

fn writeJson(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    source_path: []const u8,
    options: Options,
    compilation_ns: u64,
    library_load_ns: u64,
    shader_compilation_ns: u64,
    rows: []const Row,
    models: []const OperationModel,
) !void {
    const value = .{
        .schema_version = 1,
        .experiment = "hardware_calibration",
        .source_path = source_path,
        .training_sizes = options.sizes,
        .options = options,
        .compilation_ns = compilation_ns,
        .library_load_ns = library_load_ns,
        .shader_compilation_ns = shader_compilation_ns,
        .methodology = .{
            .training_data_only = true,
            .evaluation_separation = "do not report these samples as scheduler evaluation results",
            .randomization = "CPU and GPU order randomized within each round",
            .gpu_execution = "resident input and output buffers",
            .transition_measurements = "separate shared-buffer upload, allocation, and readback samples",
            .fit = "ordinary least squares; execution uses elements or estimated arithmetic operations, transfers use bytes",
        },
        .models = models,
        .raw_measurements = rows,
    };
    var output: std.Io.Writer.Allocating = .init(allocator);
    try output.writer.print("{f}\n", .{std.json.fmt(value, .{ .whitespace = .indent_2 })});
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = output.written() });
}

fn parseSizes(allocator: std.mem.Allocator, value: []const u8) ![]usize {
    var sizes = try std.ArrayList(usize).initCapacity(allocator, 0);
    var parts = std.mem.splitScalar(u8, value, ',');
    while (parts.next()) |part| {
        const size = try parseUnsigned(usize, part);
        if (size == 0) return error.InvalidCalibrationOptions;
        try sizes.append(allocator, size);
    }
    if (sizes.items.len < 2) return error.InvalidCalibrationOptions;
    return sizes.toOwnedSlice(allocator);
}

fn optionValue(argument: []const u8, prefix: []const u8) ?[]const u8 {
    if (!std.mem.startsWith(u8, argument, prefix)) return null;
    return argument[prefix.len..];
}

fn parseUnsigned(comptime T: type, value: []const u8) !T {
    if (value.len == 0) return error.InvalidCalibrationOptions;
    return std.fmt.parseUnsigned(T, value, 10) catch error.InvalidCalibrationOptions;
}

fn elapsed(start: std.Io.Clock.Timestamp, io: std.Io) u64 {
    return @intCast(start.untilNow(io).raw.nanoseconds);
}

fn sha256(contents: []const u8) [64]u8 {
    var digest: [std.crypto.hash.sha2.Sha256.digest_length]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(contents, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

test "calibration options parse an explicit size training set" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const parsed = try parseArguments(arena.allocator(), &.{
        "--sizes=1024,4096,16384",
        "--warmups=3",
        "--repetitions=10",
        "--seed=42",
    });
    try std.testing.expectEqualSlices(usize, &.{ 1024, 4096, 16384 }, parsed.options.sizes);
    try std.testing.expectEqual(@as(usize, 3), parsed.options.warmups);
    try std.testing.expectEqual(@as(usize, 10), parsed.options.repetitions);
    try std.testing.expectEqual(@as(u64, 42), parsed.options.seed);
}

test "shape calibration parses rectangular training configurations" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const options = try parseShapeArguments(arena.allocator(), &.{
        "--shapes=16x32x8,32x16x64", "--repetitions=2", "--seed=42",
    });
    try std.testing.expectEqual(@as(usize, 2), options.shapes.len);
    try std.testing.expectEqual(@as(u64, 32), options.shapes[0].k);
    try std.testing.expectEqual(@as(u64, 64), options.shapes[1].n);
}

test "linear fitting recovers known coefficients and crossover" {
    const rows = [_]Row{
        .{ .task = "op", .opcode = "add", .configuration = "cpu_llvm", .input_count = 2, .input_size = 10, .repetition = 0, .order_index = 0, .is_warmup = false, .execution_ns = 120, .gpu_device_ns = 0, .upload_ns = 0, .allocation_ns = 0, .readback_ns = 0 },
        .{ .task = "op", .opcode = "add", .configuration = "cpu_llvm", .input_count = 2, .input_size = 20, .repetition = 1, .order_index = 0, .is_warmup = false, .execution_ns = 220, .gpu_device_ns = 0, .upload_ns = 0, .allocation_ns = 0, .readback_ns = 0 },
        .{ .task = "op", .opcode = "add", .configuration = "gpu_metal", .input_count = 2, .input_size = 10, .repetition = 0, .order_index = 1, .is_warmup = false, .execution_ns = 510, .gpu_device_ns = 110, .upload_ns = 10, .allocation_ns = 10, .readback_ns = 10 },
        .{ .task = "op", .opcode = "add", .configuration = "gpu_metal", .input_count = 2, .input_size = 20, .repetition = 1, .order_index = 1, .is_warmup = false, .execution_ns = 520, .gpu_device_ns = 120, .upload_ns = 20, .allocation_ns = 20, .readback_ns = 20 },
    };
    const cpu = fit(&rows, "op", .cpu);
    const gpu = fit(&rows, "op", .gpu_host);
    try std.testing.expectApproxEqAbs(@as(f64, 20), cpu.intercept_ns, 0.001);
    try std.testing.expectApproxEqAbs(@as(f64, 10), cpu.ns_per_unit, 0.001);
    try std.testing.expectApproxEqAbs(@as(f64, 500), gpu.intercept_ns, 0.001);
    try std.testing.expectEqual(@as(?u64, 54), crossover(cpu, gpu));
}

test "matmul work crossover converts back to square matrix elements" {
    const operation = GraphIR.OperationIR{
        .kind = .matmul,
        .opcode = .matmul,
        .inputs = @constCast(&[_]GraphIR.BufferId{ 0, 1 }),
        .output = 2,
        .matmul_shape = .{
            .rows = .{ .symbolic = "n" },
            .inner = .{ .symbolic = "n" },
            .columns = .{ .symbolic = "n" },
        },
    };
    const cpu = LinearFit{ .intercept_ns = 0, .ns_per_unit = 2, .sample_count = 2, .r_squared = 1 };
    const gpu = LinearFit{ .intercept_ns = 16, .ns_per_unit = 1, .sample_count = 2, .r_squared = 1 };
    try std.testing.expectEqual(@as(?u64, 4), crossoverElements(operation, cpu, gpu));
}
