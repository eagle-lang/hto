const std = @import("std");
const GraphIR = @import("../ir/tir.zig");
const Cpu = @import("../runtime/cpu.zig");
const Llvm = @import("../runtime/llvm.zig");
const Metal = @import("../runtime/metal.zig");
const Scheduled = @import("../runtime/scheduled.zig");
const Scheduler = @import("../scheduler/scheduler.zig");
const Benchmark = @import("runner.zig");
const Statistics = @import("statistics.zig");
const Calibration = @import("../calibration/runner.zig");

const log = std.log.scoped(.scheduler_benchmark);

const policies = [_]Scheduler.Policy{
    .cpu_only,
    .gpu_only,
    .threshold,
    .cost_based,
    .guarded_cost,
    .locality_aware,
    .heft,
    .cpop,
};

pub const Row = struct {
    configuration: []const u8,
    repetition: usize,
    order_index: usize,
    is_warmup: bool,
    input_size: usize,
    end_to_end_ns: u64,
    cpu_kernel_ns: u64,
    gpu_host_ns: u64,
    gpu_device_ns: u64,
    device_switches: usize,
    metal_buffer_allocations: usize,
    host_to_gpu_synchronizations: usize,
    gpu_to_host_synchronizations: usize,
    resident_gpu_input_reuses: usize,
    buffer_allocation_ns: u64,
    host_to_gpu_ns: u64,
    gpu_to_host_ns: u64,
    correct: bool,
    max_absolute_error: f32,
    max_relative_error: f32,
};

pub const NamedSummary = struct {
    configuration: []const u8,
    statistics: Statistics.Summary,
};

pub const NamedEffect = struct {
    baseline: []const u8,
    treatment: []const u8,
    statistics: Statistics.Effect,
};

pub const NamedPlan = struct {
    configuration: []const u8,
    planning_ns: u64,
    planning_sample_count: usize,
    estimated_total_ns: u64,
    device_switches: usize,
    assignments: []const Scheduler.Assignment,
};

pub const Result = struct {
    csv_path: []const u8,
    json_path: []const u8,
    summaries: []const NamedSummary,
    effects: []const NamedEffect,
    plans: []const NamedPlan,
};

pub fn run(
    allocator: std.mem.Allocator,
    io: std.Io,
    source_path: []const u8,
    graph: GraphIR.ProgramIR,
    oracle_graph: GraphIR.ProgramIR,
    library_path: []const u8,
    metal_source: []const u8,
    compilation_ns: u64,
    inputs: []const Cpu.Input,
    options: Benchmark.Options,
) !Result {
    if (!Metal.available()) return error.MetalUnavailable;
    var oracle_interpreter = Cpu.Interpreter.init(allocator);
    const oracle = try oracle_interpreter.execute(oracle_graph, inputs);
    var llvm_session = try Llvm.Session.init(allocator, io, library_path);
    defer llvm_session.deinit();
    var metal_session = try Metal.Session.init(allocator, io, metal_source);
    defer metal_session.deinit();

    const input_size = inputElementCount(inputs);
    const cost_model: Scheduler.CostModel = .{};
    var calibration_sha256: ?[64]u8 = null;
    const costs = if (options.calibration_path) |calibration_path| calibrated: {
        const loaded = try Calibration.loadModels(allocator, io, calibration_path);
        if (!std.mem.eql(u8, loaded.source_path, source_path)) return error.CalibrationSourceMismatch;
        calibration_sha256 = loaded.sha256;
        break :calibrated try Calibration.calibratedTaskCosts(allocator, graph, input_size, loaded.models);
    } else try Scheduler.estimateCosts(allocator, graph, input_size, cost_model);
    const plans = try buildPlans(allocator, io, graph, costs, options.repetitions);
    var samples: [policies.len][]u64 = undefined;
    for (&samples) |*sample| sample.* = try allocator.alloc(u64, options.repetitions);
    var rows = try std.ArrayList(Row).initCapacity(
        allocator,
        (options.warmups + options.repetitions) * policies.len,
    );
    var rng = Statistics.Rng.init(options.seed);

    try runRounds(
        allocator,
        io,
        graph,
        inputs,
        oracle,
        &llvm_session,
        &metal_session,
        plans,
        options.warmups,
        true,
        &rng,
        &rows,
        null,
        input_size,
    );
    try runRounds(
        allocator,
        io,
        graph,
        inputs,
        oracle,
        &llvm_session,
        &metal_session,
        plans,
        options.repetitions,
        false,
        &rng,
        &rows,
        &samples,
        input_size,
    );

    const summaries = try allocator.alloc(NamedSummary, policies.len);
    for (policies, summaries, 0..) |policy, *summary, index| {
        summary.* = .{
            .configuration = @tagName(policy),
            .statistics = try Statistics.summarize(
                allocator,
                samples[index],
                options.bootstrap_iterations,
                options.seed ^ (@as(u64, index) + 0x1000),
            ),
        };
    }
    const effects = try allocator.alloc(NamedEffect, policies.len - 1);
    for (policies[1..], effects, 1..) |policy, *effect, index| {
        effect.* = .{
            .baseline = @tagName(Scheduler.Policy.cpu_only),
            .treatment = @tagName(policy),
            .statistics = try Statistics.pairedEffect(
                allocator,
                samples[0],
                samples[index],
                options.bootstrap_iterations,
                options.seed ^ (@as(u64, index) + 0x2000),
            ),
        };
    }

    const program_name = std.fs.path.stem(source_path);
    const directory = try std.fs.path.join(allocator, &.{ "results", program_name });
    try std.Io.Dir.cwd().createDirPath(io, directory);
    const timestamp = std.Io.Clock.real.now(io).nanoseconds;
    const csv_path = try std.fs.path.join(allocator, &.{
        directory,
        try std.fmt.allocPrint(allocator, "schedulers-{d}.csv", .{timestamp}),
    });
    const json_path = try std.fs.path.join(allocator, &.{
        directory,
        try std.fmt.allocPrint(allocator, "schedulers-{d}.json", .{timestamp}),
    });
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
        metal_session.shader_compilation_ns,
        cost_model,
        rows.items,
        summaries,
        effects,
        plans,
        if (calibration_sha256) |*hash| hash[0..] else null,
    );
    return .{
        .csv_path = csv_path,
        .json_path = json_path,
        .summaries = summaries,
        .effects = effects,
        .plans = plans,
    };
}

fn buildPlans(
    allocator: std.mem.Allocator,
    io: std.Io,
    graph: GraphIR.ProgramIR,
    costs: []const Scheduler.TaskCost,
    planning_repetitions: usize,
) ![]NamedPlan {
    const result = try allocator.alloc(NamedPlan, policies.len);
    for (policies, result) |policy, *named| {
        const plan = try Scheduler.schedule(allocator, graph, graph.pipelines[0], policy, costs, .{
            .gpu_available = true,
            .gpu_threshold_elements = 65_536,
            .guarded_gpu_minimum_elements = 65_536,
            .guarded_required_speedup = 1.25,
        });
        named.* = .{
            .configuration = @tagName(policy),
            .planning_ns = try medianPlanningTime(allocator, io, graph, policy, costs, planning_repetitions),
            .planning_sample_count = planning_repetitions,
            .estimated_total_ns = plan.estimated_total_ns,
            .device_switches = plan.device_switches,
            .assignments = plan.assignments,
        };
    }
    return result;
}

fn medianPlanningTime(
    allocator: std.mem.Allocator,
    io: std.Io,
    graph: GraphIR.ProgramIR,
    policy: Scheduler.Policy,
    costs: []const Scheduler.TaskCost,
    repetitions: usize,
) !u64 {
    const samples = try allocator.alloc(u64, repetitions);
    for (samples) |*sample| {
        var trial_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        const start = std.Io.Clock.Timestamp.now(io, .awake);
        _ = try Scheduler.schedule(trial_arena.allocator(), graph, graph.pipelines[0], policy, costs, .{
            .gpu_available = true,
            .gpu_threshold_elements = 65_536,
            .guarded_gpu_minimum_elements = 65_536,
            .guarded_required_speedup = 1.25,
        });
        sample.* = @intCast(start.untilNow(io).raw.nanoseconds);
        trial_arena.deinit();
    }
    std.mem.sort(u64, samples, {}, std.sort.asc(u64));
    const middle = samples.len / 2;
    return if (samples.len % 2 == 1)
        samples[middle]
    else
        (samples[middle - 1] / 2) + (samples[middle] / 2) +
            @as(u64, @intCast((samples[middle - 1] % 2 + samples[middle] % 2) / 2));
}

fn runRounds(
    allocator: std.mem.Allocator,
    io: std.Io,
    graph: GraphIR.ProgramIR,
    inputs: []const Cpu.Input,
    oracle: Cpu.Result,
    llvm_session: *Llvm.Session,
    metal_session: *Metal.Session,
    named_plans: []const NamedPlan,
    count: usize,
    is_warmup: bool,
    rng: *Statistics.Rng,
    rows: *std.ArrayList(Row),
    samples: ?*[policies.len][]u64,
    input_size: usize,
) !void {
    for (0..count) |repetition| {
        var order: [policies.len]usize = undefined;
        for (&order, 0..) |*entry, index| entry.* = index;
        shuffle(&order, rng);
        for (order, 0..) |configuration_index, order_index| {
            var trial_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
            defer trial_arena.deinit();
            const trial_allocator = trial_arena.allocator();
            const named_plan = named_plans[configuration_index];
            const execution = try Scheduled.execute(
                trial_allocator,
                io,
                graph,
                inputs,
                .{
                    .policy = policies[configuration_index],
                    .assignments = named_plan.assignments,
                    .estimated_total_ns = named_plan.estimated_total_ns,
                    .device_switches = named_plan.device_switches,
                },
                llvm_session,
                metal_session,
            );
            const comparison = try Llvm.compare(oracle, execution.result, 1e-5, 1e-4);
            if (!comparison.passed) {
                log.err(
                    "{s} failed correctness at input size {d}: max absolute error={d}, max relative error={d}",
                    .{
                        named_plan.configuration,
                        input_size,
                        comparison.max_absolute_error,
                        comparison.max_relative_error,
                    },
                );
                return error.CorrectnessValidationFailed;
            }
            if (!is_warmup) samples.?[configuration_index][repetition] = execution.end_to_end_ns;
            try rows.append(allocator, .{
                .configuration = named_plan.configuration,
                .repetition = repetition,
                .order_index = order_index,
                .is_warmup = is_warmup,
                .input_size = input_size,
                .end_to_end_ns = execution.end_to_end_ns,
                .cpu_kernel_ns = execution.cpu_kernel_ns,
                .gpu_host_ns = execution.gpu_host_ns,
                .gpu_device_ns = execution.gpu_device_ns,
                .device_switches = execution.device_switches,
                .metal_buffer_allocations = execution.residency.metal_buffer_allocations,
                .host_to_gpu_synchronizations = execution.residency.host_to_gpu_synchronizations,
                .gpu_to_host_synchronizations = execution.residency.gpu_to_host_synchronizations,
                .resident_gpu_input_reuses = execution.residency.resident_gpu_input_reuses,
                .buffer_allocation_ns = execution.residency.buffer_allocation_ns,
                .host_to_gpu_ns = execution.residency.host_to_gpu_ns,
                .gpu_to_host_ns = execution.residency.gpu_to_host_ns,
                .correct = comparison.passed,
                .max_absolute_error = comparison.max_absolute_error,
                .max_relative_error = comparison.max_relative_error,
            });
        }
    }
}

fn shuffle(order: []usize, rng: *Statistics.Rng) void {
    var index = order.len;
    while (index > 1) {
        index -= 1;
        const other: usize = @intCast(rng.next() % (index + 1));
        std.mem.swap(usize, &order[index], &order[other]);
    }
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

fn writeCsv(allocator: std.mem.Allocator, io: std.Io, path: []const u8, rows: []const Row) !void {
    var output: std.Io.Writer.Allocating = .init(allocator);
    try output.writer.writeAll(
        "configuration,repetition,order_index,is_warmup,input_size,end_to_end_ns,cpu_kernel_ns,gpu_host_ns,gpu_device_ns,device_switches,metal_buffer_allocations,host_to_gpu_synchronizations,gpu_to_host_synchronizations,resident_gpu_input_reuses,buffer_allocation_ns,host_to_gpu_ns,gpu_to_host_ns,correct,max_absolute_error,max_relative_error\n",
    );
    for (rows) |row| try output.writer.print("{s},{d},{d},{s},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{s},{d},{d}\n", .{
        row.configuration,
        row.repetition,
        row.order_index,
        if (row.is_warmup) "true" else "false",
        row.input_size,
        row.end_to_end_ns,
        row.cpu_kernel_ns,
        row.gpu_host_ns,
        row.gpu_device_ns,
        row.device_switches,
        row.metal_buffer_allocations,
        row.host_to_gpu_synchronizations,
        row.gpu_to_host_synchronizations,
        row.resident_gpu_input_reuses,
        row.buffer_allocation_ns,
        row.host_to_gpu_ns,
        row.gpu_to_host_ns,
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
    options: Benchmark.Options,
    original_task_count: usize,
    executable_task_count: usize,
    original_buffer_count: usize,
    executable_buffer_count: usize,
    compilation_ns: u64,
    library_load_ns: u64,
    shader_compilation_ns: u64,
    cost_model: Scheduler.CostModel,
    rows: []const Row,
    summaries: []const NamedSummary,
    effects: []const NamedEffect,
    plans: []const NamedPlan,
    calibration_sha256: ?[]const u8,
) !void {
    const value = .{
        .schema_version = 1,
        .experiment = "scheduler_comparison",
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
        .cost_model = cost_model,
        .cost_source = if (options.calibration_path == null) "analytical defaults" else "hardware calibration",
        .calibration_path = options.calibration_path,
        .calibration_sha256 = calibration_sha256,
        .compilation_ns = compilation_ns,
        .library_load_ns = library_load_ns,
        .shader_compilation_ns = shader_compilation_ns,
        .platform_memory_model = "Apple unified memory",
        .methodology = .{
            .clock = "monotonic awake clock",
            .randomization = "within-round Fisher-Yates shuffle",
            .confidence_level = 0.95,
            .confidence_interval = "deterministic percentile bootstrap",
            .effect_size = "paired Cohen's dz",
            .effect_ratio = "paired baseline mean / treatment mean",
            .cpu_sum = "ordered f64 accumulator rounded once to f32",
            .metal_sum = "power-of-two f32 threadgroup tree with at most 256 lanes",
            .absolute_tolerance = 1e-5,
            .relative_tolerance = 1e-4,
        },
        .configurations = policies,
        .plans = plans,
        .raw_measurements = rows,
        .summaries = summaries,
        .effects = effects,
    };
    var output: std.Io.Writer.Allocating = .init(allocator);
    try output.writer.print("{f}\n", .{std.json.fmt(value, .{ .whitespace = .indent_2 })});
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = output.written() });
}

test "scheduler benchmark randomization is deterministic" {
    var first = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7 };
    var second = first;
    var rng_a = Statistics.Rng.init(42);
    var rng_b = Statistics.Rng.init(42);
    shuffle(&first, &rng_a);
    shuffle(&second, &rng_b);
    try std.testing.expectEqualSlices(usize, &first, &second);
}
