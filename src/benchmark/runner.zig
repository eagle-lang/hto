const std = @import("std");
const GraphIR = @import("../ir/tir.zig");
const ShapeBindings = @import("../ir/shapes.zig");
const Ast = @import("../ast/ast.zig");
const Cpu = @import("../runtime/cpu.zig");
const LlvmRuntime = @import("../runtime/llvm.zig");
const Statistics = @import("statistics.zig");

pub const Options = struct {
    warmups: usize = 10,
    repetitions: usize = 30,
    bootstrap_iterations: usize = 2000,
    seed: u64 = 0x48544f5f42454e43,
    generated_input_size: ?usize = null,
    calibration_path: ?[]const u8 = null,
    fusion: bool = false,
    worker_count: ?usize = null,
    /// Serialized with every result so symbolic rectangular workloads are
    /// reproducible from the measurement artifact alone.
    dimension_bindings: []const ShapeBindings.Binding = &.{},
};

pub const ParsedArguments = struct {
    options: Options,
    input_assignments: []const []const u8,
};

pub const Configuration = enum { zig_reference, llvm_o3 };

pub const Row = struct {
    configuration: []const u8,
    repetition: usize,
    order_index: usize,
    is_warmup: bool,
    input_size: usize,
    end_to_end_ns: u64,
    kernel_ns: u64,
    correct: bool,
    max_absolute_error: f32,
    max_relative_error: f32,
};

pub const NamedSummary = struct {
    configuration: []const u8,
    statistics: Statistics.Summary,
};

pub const Result = struct {
    csv_path: []const u8,
    json_path: []const u8,
    reference_summary: Statistics.Summary,
    llvm_summary: Statistics.Summary,
    effect: Statistics.Effect,
    unfused_summary: ?Statistics.Summary = null,
    fused_summary: ?Statistics.Summary = null,
    fusion_effect: ?Statistics.Effect = null,
};

pub fn parseArguments(allocator: std.mem.Allocator, arguments: []const []const u8) !ParsedArguments {
    var options: Options = .{};
    var inputs = try std.ArrayList([]const u8).initCapacity(allocator, 0);
    var dimension_arguments = try std.ArrayList([]const u8).initCapacity(allocator, 0);
    for (arguments) |argument| {
        if (parseOptionValue(argument, "--warmups=")) |value| {
            options.warmups = try parseUnsigned(usize, value);
        } else if (parseOptionValue(argument, "--repetitions=")) |value| {
            options.repetitions = try parseUnsigned(usize, value);
        } else if (parseOptionValue(argument, "--bootstrap=")) |value| {
            options.bootstrap_iterations = try parseUnsigned(usize, value);
        } else if (parseOptionValue(argument, "--seed=")) |value| {
            options.seed = try parseUnsigned(u64, value);
        } else if (parseOptionValue(argument, "--size=")) |value| {
            options.generated_input_size = try parseUnsigned(usize, value);
        } else if (parseOptionValue(argument, "--workers=")) |value| {
            options.worker_count = try parseUnsigned(usize, value);
        } else if (parseOptionValue(argument, "--calibration=")) |value| {
            if (value.len == 0) return error.InvalidBenchmarkOptions;
            options.calibration_path = value;
        } else if (parseOptionValue(argument, "--fusion=")) |value| {
            options.fusion = if (std.mem.eql(u8, value, "on"))
                true
            else if (std.mem.eql(u8, value, "off"))
                false
            else
                return error.InvalidBenchmarkOptions;
        } else if (std.mem.startsWith(u8, argument, "--dim=")) {
            try dimension_arguments.append(allocator, argument);
        } else if (std.mem.startsWith(u8, argument, "--")) {
            return error.UnknownBenchmarkOption;
        } else {
            try inputs.append(allocator, argument);
        }
    }
    const dimensions = try ShapeBindings.prepareArguments(allocator, dimension_arguments.items);
    if (options.repetitions < 2 or options.bootstrap_iterations < 100)
        return error.InvalidBenchmarkOptions;
    if (options.generated_input_size != null and inputs.items.len != 0)
        return error.ConflictingBenchmarkInputs;
    if (options.generated_input_size == null and inputs.items.len == 0 and dimensions.bindings.len == 0)
        return error.MissingBenchmarkInputs;
    if (options.generated_input_size == 0) return error.InvalidBenchmarkOptions;
    if (options.worker_count == 0) return error.InvalidBenchmarkOptions;
    if (options.fusion and options.calibration_path != null) return error.FusionCalibrationNotAvailable;
    options.dimension_bindings = dimensions.bindings;
    return .{
        .options = options,
        .input_assignments = try inputs.toOwnedSlice(allocator),
    };
}

pub fn prepareInputs(
    allocator: std.mem.Allocator,
    graph: GraphIR.ProgramIR,
    parsed: ParsedArguments,
) ![]Cpu.Input {
    if (parsed.options.generated_input_size) |size| return generateInputs(allocator, graph, size);
    if (parsed.input_assignments.len == 0 and parsed.options.dimension_bindings.len != 0)
        return generateInputs(allocator, graph, 1);
    const inputs = try allocator.alloc(Cpu.Input, parsed.input_assignments.len);
    for (parsed.input_assignments, inputs) |assignment, *input| input.* = try Cpu.parseInputForGraph(allocator, graph, assignment);
    return inputs;
}

pub fn run(
    allocator: std.mem.Allocator,
    io: std.Io,
    source_path: []const u8,
    graph: GraphIR.ProgramIR,
    oracle_graph: GraphIR.ProgramIR,
    library_path: []const u8,
    unfused_library_path: ?[]const u8,
    compilation_ns: u64,
    inputs: []const Cpu.Input,
    options: Options,
) !Result {
    var oracle_interpreter = Cpu.Interpreter.init(allocator);
    const oracle = try oracle_interpreter.execute(oracle_graph, inputs);
    var llvm_session = try LlvmRuntime.Session.init(allocator, io, library_path);
    defer llvm_session.deinit();
    var unfused_session: ?LlvmRuntime.Session = if (unfused_library_path) |path|
        try LlvmRuntime.Session.init(allocator, io, path)
    else
        null;
    defer if (unfused_session) |*session| session.deinit();

    const total_rows = (options.warmups + options.repetitions) * 2;
    var rows = try std.ArrayList(Row).initCapacity(allocator, total_rows);
    const reference_samples = try allocator.alloc(u64, options.repetitions);
    const llvm_samples = try allocator.alloc(u64, options.repetitions);
    const input_size = inputElementCount(inputs);
    var rng = Statistics.Rng.init(options.seed);

    try runRounds(
        allocator,
        io,
        graph,
        oracle_graph,
        inputs,
        oracle,
        &llvm_session,
        options.warmups,
        true,
        &rng,
        &rows,
        null,
        null,
        input_size,
    );
    try runRounds(
        allocator,
        io,
        graph,
        oracle_graph,
        inputs,
        oracle,
        &llvm_session,
        options.repetitions,
        false,
        &rng,
        &rows,
        reference_samples,
        llvm_samples,
        input_size,
    );

    const reference_summary = try Statistics.summarize(
        allocator,
        reference_samples,
        options.bootstrap_iterations,
        options.seed ^ 0x1111,
    );
    const llvm_summary = try Statistics.summarize(
        allocator,
        llvm_samples,
        options.bootstrap_iterations,
        options.seed ^ 0x2222,
    );
    const effect = try Statistics.pairedEffect(
        allocator,
        reference_samples,
        llvm_samples,
        options.bootstrap_iterations,
        options.seed ^ 0x3333,
    );
    var unfused_summary: ?Statistics.Summary = null;
    var fused_summary: ?Statistics.Summary = null;
    var fusion_effect: ?Statistics.Effect = null;
    if (unfused_session) |*baseline_session| {
        const unfused_samples = try allocator.alloc(u64, options.repetitions);
        const fused_samples = try allocator.alloc(u64, options.repetitions);
        try runFusionRounds(
            allocator,
            io,
            oracle_graph,
            graph,
            inputs,
            oracle,
            baseline_session,
            &llvm_session,
            options.warmups,
            true,
            &rng,
            &rows,
            null,
            null,
            input_size,
        );
        try runFusionRounds(
            allocator,
            io,
            oracle_graph,
            graph,
            inputs,
            oracle,
            baseline_session,
            &llvm_session,
            options.repetitions,
            false,
            &rng,
            &rows,
            unfused_samples,
            fused_samples,
            input_size,
        );
        unfused_summary = try Statistics.summarize(allocator, unfused_samples, options.bootstrap_iterations, options.seed ^ 0x4444);
        fused_summary = try Statistics.summarize(allocator, fused_samples, options.bootstrap_iterations, options.seed ^ 0x5555);
        fusion_effect = try Statistics.pairedEffect(allocator, unfused_samples, fused_samples, options.bootstrap_iterations, options.seed ^ 0x6666);
    }

    const program_name = std.fs.path.stem(source_path);
    const result_directory = try std.fs.path.join(allocator, &.{ "results", program_name });
    try std.Io.Dir.cwd().createDirPath(io, result_directory);
    const timestamp = std.Io.Clock.real.now(io).nanoseconds;
    const csv_name = try std.fmt.allocPrint(allocator, "benchmark-{d}.csv", .{timestamp});
    const json_name = try std.fmt.allocPrint(allocator, "benchmark-{d}.json", .{timestamp});
    const csv_path = try std.fs.path.join(allocator, &.{ result_directory, csv_name });
    const json_path = try std.fs.path.join(allocator, &.{ result_directory, json_name });
    try writeCsv(allocator, io, csv_path, rows.items);
    try writeJson(
        allocator,
        io,
        json_path,
        source_path,
        options,
        oracle_graph.tasks.len,
        graph.tasks.len,
        oracle_graph.buffers.len,
        graph.buffers.len,
        compilation_ns,
        llvm_session.library_load_ns,
        rows.items,
        reference_summary,
        llvm_summary,
        effect,
        unfused_summary,
        fused_summary,
        fusion_effect,
    );

    return .{
        .csv_path = csv_path,
        .json_path = json_path,
        .reference_summary = reference_summary,
        .llvm_summary = llvm_summary,
        .effect = effect,
        .unfused_summary = unfused_summary,
        .fused_summary = fused_summary,
        .fusion_effect = fusion_effect,
    };
}

fn runFusionRounds(
    allocator: std.mem.Allocator,
    io: std.Io,
    unfused_graph: GraphIR.ProgramIR,
    fused_graph: GraphIR.ProgramIR,
    inputs: []const Cpu.Input,
    oracle: Cpu.Result,
    unfused_session: *LlvmRuntime.Session,
    fused_session: *LlvmRuntime.Session,
    count: usize,
    is_warmup: bool,
    rng: *Statistics.Rng,
    rows: *std.ArrayList(Row),
    unfused_samples: ?[]u64,
    fused_samples: ?[]u64,
    input_size: usize,
) !void {
    const FusionConfiguration = enum { llvm_o3_unfused, llvm_o3_fused };
    for (0..count) |repetition| {
        var order = [_]FusionConfiguration{ .llvm_o3_unfused, .llvm_o3_fused };
        if (rng.next() & 1 == 1) std.mem.swap(FusionConfiguration, &order[0], &order[1]);
        for (order, 0..) |configuration, order_index| {
            var trial_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
            defer trial_arena.deinit();
            const trial_allocator = trial_arena.allocator();
            const graph = if (configuration == .llvm_o3_unfused) unfused_graph else fused_graph;
            const session = if (configuration == .llvm_o3_unfused) unfused_session else fused_session;
            const start = std.Io.Clock.Timestamp.now(io, .awake);
            const execution = try session.run(trial_allocator, graph, inputs);
            const end_to_end_ns: u64 = @intCast(start.untilNow(io).raw.nanoseconds);
            const comparison = try LlvmRuntime.compare(oracle, execution.result, 1e-6, 1e-5);
            if (!comparison.passed) return error.CorrectnessValidationFailed;
            if (!is_warmup) switch (configuration) {
                .llvm_o3_unfused => unfused_samples.?[repetition] = end_to_end_ns,
                .llvm_o3_fused => fused_samples.?[repetition] = end_to_end_ns,
            };
            try rows.append(allocator, .{
                .configuration = @tagName(configuration),
                .repetition = repetition,
                .order_index = order_index,
                .is_warmup = is_warmup,
                .input_size = input_size,
                .end_to_end_ns = end_to_end_ns,
                .kernel_ns = execution.kernel_total_ns,
                .correct = true,
                .max_absolute_error = comparison.max_absolute_error,
                .max_relative_error = comparison.max_relative_error,
            });
        }
    }
}

fn runRounds(
    allocator: std.mem.Allocator,
    io: std.Io,
    graph: GraphIR.ProgramIR,
    oracle_graph: GraphIR.ProgramIR,
    inputs: []const Cpu.Input,
    oracle: Cpu.Result,
    llvm_session: *LlvmRuntime.Session,
    count: usize,
    is_warmup: bool,
    rng: *Statistics.Rng,
    rows: *std.ArrayList(Row),
    reference_samples: ?[]u64,
    llvm_samples: ?[]u64,
    input_size: usize,
) !void {
    for (0..count) |repetition| {
        var order = [_]Configuration{ .zig_reference, .llvm_o3 };
        if (rng.next() & 1 == 1) std.mem.swap(Configuration, &order[0], &order[1]);
        for (order, 0..) |configuration, order_index| {
            var trial_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
            defer trial_arena.deinit();
            const trial_allocator = trial_arena.allocator();
            const start = std.Io.Clock.Timestamp.now(io, .awake);
            var kernel_ns: u64 = 0;
            const comparison = switch (configuration) {
                .zig_reference => comparison: {
                    var interpreter = Cpu.Interpreter.init(trial_allocator);
                    const result = try interpreter.execute(oracle_graph, inputs);
                    break :comparison try LlvmRuntime.compare(oracle, result, 1e-6, 1e-5);
                },
                .llvm_o3 => comparison: {
                    const execution = try llvm_session.run(trial_allocator, graph, inputs);
                    kernel_ns = execution.kernel_total_ns;
                    break :comparison try LlvmRuntime.compare(oracle, execution.result, 1e-6, 1e-5);
                },
            };
            const end_to_end_ns: u64 = @intCast(start.untilNow(io).raw.nanoseconds);
            if (!comparison.passed) return error.CorrectnessValidationFailed;
            if (!is_warmup) switch (configuration) {
                .zig_reference => reference_samples.?[repetition] = end_to_end_ns,
                .llvm_o3 => llvm_samples.?[repetition] = end_to_end_ns,
            };
            try rows.append(allocator, .{
                .configuration = @tagName(configuration),
                .repetition = repetition,
                .order_index = order_index,
                .is_warmup = is_warmup,
                .input_size = input_size,
                .end_to_end_ns = end_to_end_ns,
                .kernel_ns = if (configuration == .zig_reference) end_to_end_ns else kernel_ns,
                .correct = comparison.passed,
                .max_absolute_error = comparison.max_absolute_error,
                .max_relative_error = comparison.max_relative_error,
            });
        }
    }
}

pub fn generateInputs(allocator: std.mem.Allocator, graph: GraphIR.ProgramIR, size: usize) ![]Cpu.Input {
    var inputs = try std.ArrayList(Cpu.Input).initCapacity(allocator, 0);
    var names = std.StringHashMap(void).init(allocator);
    defer names.deinit();
    for (graph.buffers) |buffer| {
        if (buffer.producer != null or names.contains(buffer.name)) continue;
        var required = false;
        for (buffer.consumers) |consumer| {
            for (graph.pipelines[0].tasks) |pipeline_task| {
                if (consumer == pipeline_task) required = true;
            }
        }
        if (!required) continue;
        try names.put(buffer.name, {});
        const element_count = try generatedElementCount(buffer.shape, size);
        const scalar = scalarOf(buffer.type_expr) orelse return error.UnsupportedType;
        const value = try generateValue(allocator, scalar, buffer.type_expr == .scalar, element_count, buffer.id);
        try inputs.append(allocator, .{ .name = buffer.name, .value = value });
    }
    return inputs.toOwnedSlice(allocator);
}

fn inputElementCount(inputs: []const Cpu.Input) usize {
    for (inputs) |input| switch (input.value) {
        .f32_array => |values| return values.len,
        .f32_scalar => {},
        .i32_array => |values| return values.len,
        .i32_scalar => {},
        .u32_array => |values| return values.len,
        .u32_scalar => {},
        .i64_array => |values| return values.len,
        .i64_scalar => {},
        .u64_array => |values| return values.len,
        .u64_scalar => {},
        .f64_array => |values| return values.len,
        .f64_scalar => {},
    };
    return 0;
}

fn scalarOf(type_expr: Ast.TypeExpression) ?Ast.ScalarType {
    return switch (type_expr) {
        .scalar => |scalar| scalar,
        .array => |child| switch (child.*) {
            .scalar => |scalar| scalar,
            else => null,
        },
        .matrix => |child| switch (child.*) {
            .scalar => |scalar| scalar,
            else => null,
        },
    };
}

fn generatedElementCount(shape: Ast.Shape, requested: usize) !usize {
    return switch (shape) {
        .scalar => 1,
        .dynamic_array, .dynamic_matrix => requested,
        .array => |dimension| switch (dimension) {
            .symbolic => requested,
            .constant => |count| std.math.cast(usize, count) orelse error.GeneratedSizeShapeMismatch,
        },
        .matrix => |matrix| count: {
            const rows = switch (matrix.rows) {
                .constant => |value| value,
                .symbolic => break :count requested,
            };
            const columns = switch (matrix.columns) {
                .constant => |value| value,
                .symbolic => break :count requested,
            };
            const count_u64 = std.math.mul(u64, rows, columns) catch return error.GeneratedSizeShapeMismatch;
            break :count std.math.cast(usize, count_u64) orelse error.GeneratedSizeShapeMismatch;
        },
    };
}

fn generateValue(allocator: std.mem.Allocator, scalar: Ast.ScalarType, is_scalar: bool, count: usize, buffer_id: GraphIR.BufferId) !Cpu.Value {
    return switch (scalar) {
        .f32 => value: {
            const values = try allocator.alloc(f32, count);
            for (values, 0..) |*item, index|
                item.* = @as(f32, @floatFromInt((index + buffer_id * 17) % 1024)) / 1024.0;
            break :value if (is_scalar) .{ .f32_scalar = values[0] } else .{ .f32_array = values };
        },
        .i32 => value: {
            const values = try allocator.alloc(i32, count);
            for (values, 0..) |*item, index| {
                const positive: i32 = @intCast((index + buffer_id * 17) % 1024);
                item.* = positive - 512;
            }
            break :value if (is_scalar) .{ .i32_scalar = values[0] } else .{ .i32_array = values };
        },
        .u32 => value: {
            const values = try allocator.alloc(u32, count);
            for (values, 0..) |*item, index| item.* = @intCast((index + buffer_id * 17) % 1024);
            break :value if (is_scalar) .{ .u32_scalar = values[0] } else .{ .u32_array = values };
        },
        else => error.UnsupportedType,
    };
}

fn writeCsv(allocator: std.mem.Allocator, io: std.Io, path: []const u8, rows: []const Row) !void {
    var output: std.Io.Writer.Allocating = .init(allocator);
    try output.writer.writeAll(
        "configuration,repetition,order_index,is_warmup,input_size,end_to_end_ns,kernel_ns,correct,max_absolute_error,max_relative_error\n",
    );
    for (rows) |row| try output.writer.print("{s},{d},{d},{s},{d},{d},{d},{s},{d},{d}\n", .{
        row.configuration,
        row.repetition,
        row.order_index,
        if (row.is_warmup) "true" else "false",
        row.input_size,
        row.end_to_end_ns,
        row.kernel_ns,
        if (row.correct) "true" else "false",
        row.max_absolute_error,
        row.max_relative_error,
    });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = output.written() });
}

fn writeJson(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    source_path: []const u8,
    options: Options,
    original_task_count: usize,
    executable_task_count: usize,
    original_buffer_count: usize,
    executable_buffer_count: usize,
    compilation_ns: u64,
    library_load_ns: u64,
    rows: []const Row,
    reference_summary: Statistics.Summary,
    llvm_summary: Statistics.Summary,
    effect: Statistics.Effect,
    unfused_summary: ?Statistics.Summary,
    fused_summary: ?Statistics.Summary,
    fusion_effect: ?Statistics.Effect,
) !void {
    const value = .{
        .schema_version = 1,
        .source_path = source_path,
        .options = options,
        .fusion = .{
            .enabled = options.fusion,
            .original_task_count = original_task_count,
            .executable_task_count = executable_task_count,
            .eliminated_tasks = original_task_count - executable_task_count,
            .original_buffer_count = original_buffer_count,
            .executable_buffer_count = executable_buffer_count,
            .eliminated_intermediate_buffers = original_buffer_count - executable_buffer_count,
            .kernel_launches_eliminated_per_pipeline_run = original_task_count - executable_task_count,
        },
        .compilation_ns = compilation_ns,
        .library_load_ns = library_load_ns,
        .configurations = [_][]const u8{ "zig_reference", "llvm_o3" },
        .raw_measurements = rows,
        .summaries = [_]NamedSummary{
            .{ .configuration = "zig_reference", .statistics = reference_summary },
            .{ .configuration = "llvm_o3", .statistics = llvm_summary },
        },
        .effect = .{
            .baseline = "zig_reference",
            .treatment = "llvm_o3",
            .speedup_ratio = effect.speedup_ratio,
            .speedup_ci_low = effect.speedup_ci_low,
            .speedup_ci_high = effect.speedup_ci_high,
            .paired_cohens_dz = effect.paired_cohens_dz,
        },
        .fusion_comparison = if (fusion_effect) |value| .{
            .baseline = "llvm_o3_unfused",
            .treatment = "llvm_o3_fused",
            .unfused_summary = unfused_summary.?,
            .fused_summary = fused_summary.?,
            .speedup_ratio = value.speedup_ratio,
            .speedup_ci_low = value.speedup_ci_low,
            .speedup_ci_high = value.speedup_ci_high,
            .paired_cohens_dz = value.paired_cohens_dz,
        } else null,
    };
    var output: std.Io.Writer.Allocating = .init(allocator);
    try output.writer.print("{f}\n", .{std.json.fmt(value, .{ .whitespace = .indent_2 })});
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = output.written() });
}

fn parseOptionValue(argument: []const u8, prefix: []const u8) ?[]const u8 {
    if (!std.mem.startsWith(u8, argument, prefix)) return null;
    return argument[prefix.len..];
}

fn parseUnsigned(comptime T: type, value: []const u8) !T {
    if (value.len == 0) return error.InvalidBenchmarkOptions;
    return std.fmt.parseUnsigned(T, value, 10) catch error.InvalidBenchmarkOptions;
}

const testing = std.testing;

test "benchmark arguments parse reproducible generated inputs" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const parsed = try parseArguments(arena.allocator(), &.{
        "--warmups=3",
        "--repetitions=12",
        "--bootstrap=500",
        "--seed=42",
        "--size=4096",
    });
    try testing.expectEqual(@as(usize, 3), parsed.options.warmups);
    try testing.expectEqual(@as(usize, 12), parsed.options.repetitions);
    try testing.expectEqual(@as(?usize, 4096), parsed.options.generated_input_size);
    try testing.expectEqual(@as(u64, 42), parsed.options.seed);
}

test "benchmark arguments parse opt-in fusion" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const parsed = try parseArguments(arena.allocator(), &.{
        "--fusion=on",
        "--repetitions=2",
        "--bootstrap=100",
        "--size=1024",
    });
    try testing.expect(parsed.options.fusion);
}

test "benchmark arguments preserve runtime dimension bindings" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const parsed = try parseArguments(arena.allocator(), &.{
        "--dim=m=2",
        "--dim=k=3",
        "a=1,2,3,4,5,6",
        "--repetitions=2",
        "--bootstrap=100",
    });
    try testing.expectEqual(@as(usize, 2), parsed.options.dimension_bindings.len);
    try testing.expectEqualStrings("m", parsed.options.dimension_bindings[0].name);
    try testing.expectEqual(@as(usize, 1), parsed.input_assignments.len);
}

test "resolved shapes can generate differently sized matrix inputs" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const f32_type = Ast.TypeExpression{ .scalar = .f32 };
    const matrix_type = Ast.TypeExpression{ .matrix = @constCast(&f32_type) };
    const buffers = [_]GraphIR.BufferIR{
        .{ .id = 0, .name = "a", .type_expr = matrix_type, .shape = .{ .matrix = .{ .rows = .{ .constant = 2 }, .columns = .{ .constant = 3 } } }, .producer = null, .consumers = @constCast(&[_]GraphIR.TaskId{0}) },
        .{ .id = 1, .name = "b", .type_expr = matrix_type, .shape = .{ .matrix = .{ .rows = .{ .constant = 3 }, .columns = .{ .constant = 4 } } }, .producer = null, .consumers = @constCast(&[_]GraphIR.TaskId{0}) },
    };
    const graph = GraphIR.ProgramIR{
        .tasks = @constCast(&[_]GraphIR.TaskIR{.{ .id = 0, .name = "multiply", .placement = .automatic, .inputs = @constCast(&[_]GraphIR.BufferId{ 0, 1 }), .output = null, .operations = &.{} }}),
        .buffers = @constCast(&buffers),
        .pipelines = @constCast(&[_]GraphIR.PipelineIR{.{ .name = "p", .tasks = @constCast(&[_]GraphIR.TaskId{0}), .dependencies = &.{} }}),
    };
    const inputs = try generateInputs(allocator, graph, 1);
    try testing.expectEqual(@as(usize, 6), inputs[0].value.f32_array.len);
    try testing.expectEqual(@as(usize, 12), inputs[1].value.f32_array.len);
}
