//! Aggregate, randomized study of event-driven execution across input sizes
//! and bounded CPU worker counts for one structurally fixed pipeline DAG.

const std = @import("std");
const GraphIR = @import("../ir/tir.zig");
const Dag = @import("../runtime/dag.zig");
const Cpu = @import("../runtime/cpu.zig");
const Llvm = @import("../runtime/llvm.zig");
const Metal = @import("../runtime/metal.zig");
const Concurrent = @import("../runtime/concurrent.zig");
const Scheduler = @import("../scheduler/scheduler.zig");
const Benchmark = @import("../benchmark/runner.zig");
const Statistics = @import("../benchmark/statistics.zig");

pub const Options = struct {
    sizes: []const usize,
    workers: []const usize,
    warmups: usize = 5,
    repetitions: usize = 20,
    bootstrap_iterations: usize = 2000,
    seed: u64 = 0x48544f5f434f4e43,
};

pub const Row = struct {
    input_size: usize,
    dag_width: usize,
    workers: usize,
    repetition: usize,
    order_index: usize,
    is_warmup: bool,
    end_to_end_ns: u64,
    observed_overlap_ns: u64,
    backpressure_events: usize,
    maximum_deferred_cpu_tasks: usize,
    early_successor_releases: usize,
    completion_waits: usize,
    correct: bool,
};

pub const Observation = struct {
    input_size: usize,
    dag_width: usize,
    workers: usize,
    sample_count: usize,
    mean_ns: f64,
    ci_low_ns: f64,
    ci_high_ns: f64,
    coefficient_of_variation: f64,
    speedup_vs_one_worker: f64,
    speedup_ci_low: f64,
    speedup_ci_high: f64,
    paired_cohens_dz: ?f64,
};

pub const Result = struct {
    directory: []const u8,
    raw_csv_path: []const u8,
    summary_csv_path: []const u8,
    json_path: []const u8,
    plot_path: []const u8,
    observations: []const Observation,
};

const default_sizes = [_]usize{ 16_384, 65_536, 262_144, 1_048_576 };
const default_workers = [_]usize{ 1, 2, 4 };

pub fn parseArguments(allocator: std.mem.Allocator, arguments: []const []const u8) !Options {
    var options = Options{ .sizes = &default_sizes, .workers = &default_workers };
    for (arguments) |argument| {
        if (optionValue(argument, "--sizes=")) |value| {
            options.sizes = try parseList(allocator, value);
        } else if (optionValue(argument, "--workers=")) |value| {
            options.workers = try parseList(allocator, value);
        } else if (optionValue(argument, "--warmups=")) |value| {
            options.warmups = try parseUnsigned(usize, value);
        } else if (optionValue(argument, "--repetitions=")) |value| {
            options.repetitions = try parseUnsigned(usize, value);
        } else if (optionValue(argument, "--bootstrap=")) |value| {
            options.bootstrap_iterations = try parseUnsigned(usize, value);
        } else if (optionValue(argument, "--seed=")) |value| {
            options.seed = try parseUnsigned(u64, value);
        } else return error.UnknownConcurrencyStudyOption;
    }
    if (options.sizes.len < 2 or options.workers.len < 2 or
        options.repetitions < 2 or options.bootstrap_iterations < 100)
        return error.InvalidConcurrencyStudyOptions;
    var has_baseline = false;
    for (options.workers) |workers| if (workers == 1) {
        has_baseline = true;
    };
    if (!has_baseline) return error.MissingOneWorkerBaseline;
    return options;
}

pub fn run(
    allocator: std.mem.Allocator,
    io: std.Io,
    source_path: []const u8,
    graph: GraphIR.ProgramIR,
    library_path: []const u8,
    metal_source: []const u8,
    options: Options,
) !Result {
    const analysis = try Dag.analyze(allocator, graph.pipelines[0]);
    var llvm_session = try Llvm.Session.init(allocator, io, library_path);
    defer llvm_session.deinit();
    var metal_session = try Metal.Session.init(allocator, io, metal_source);
    defer metal_session.deinit();
    var rows = try std.ArrayList(Row).initCapacity(
        allocator,
        options.sizes.len * options.workers.len * (options.warmups + options.repetitions),
    );
    var observations = try std.ArrayList(Observation).initCapacity(allocator, options.sizes.len * options.workers.len);
    var rng = Statistics.Rng.init(options.seed);

    for (options.sizes, 0..) |size, size_index| {
        const inputs = try Benchmark.generateInputs(allocator, graph, size);
        var oracle_interpreter = Cpu.Interpreter.init(allocator);
        const oracle = try oracle_interpreter.execute(graph, inputs);
        const costs = try Scheduler.estimateCosts(allocator, graph, size, .{});
        const plan = try Scheduler.schedule(allocator, graph, graph.pipelines[0], .cost_based, costs, .{ .gpu_available = true });
        const pools = try allocator.alloc(Concurrent.WorkerPool, options.workers.len);
        var initialized: usize = 0;
        defer for (pools[0..initialized]) |*pool| pool.deinit();
        for (options.workers, pools) |requested, *pool| {
            pool.* = try Concurrent.WorkerPool.init(
                allocator,
                io,
                Concurrent.recommendedWorkerCount(graph, plan, requested),
            );
            initialized += 1;
        }
        const samples = try allocator.alloc([]u64, options.workers.len);
        for (samples) |*worker_samples| worker_samples.* = try allocator.alloc(u64, options.repetitions);
        const order = try allocator.alloc(usize, options.workers.len);
        const total_rounds = options.warmups + options.repetitions;

        for (0..total_rounds) |round| {
            for (order, 0..) |*entry, index| entry.* = index;
            shuffle(order, &rng);
            for (order, 0..) |worker_index, order_index| {
                var run_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
                defer run_arena.deinit();
                const execution = try Concurrent.executeWithPool(
                    run_arena.allocator(),
                    io,
                    graph,
                    inputs,
                    plan,
                    &llvm_session,
                    &metal_session,
                    &pools[worker_index],
                );
                const comparison = try Llvm.compare(oracle, execution.result, 1e-5, 1e-4);
                if (!comparison.passed) return error.CorrectnessValidationFailed;
                const warmup = round < options.warmups;
                const repetition = if (warmup) round else round - options.warmups;
                try rows.append(allocator, .{
                    .input_size = size,
                    .dag_width = analysis.maximum_ready_width,
                    .workers = options.workers[worker_index],
                    .repetition = repetition,
                    .order_index = order_index,
                    .is_warmup = warmup,
                    .end_to_end_ns = execution.metrics.end_to_end_ns,
                    .observed_overlap_ns = execution.metrics.overlap_ns,
                    .backpressure_events = execution.metrics.worker_backpressure_events,
                    .maximum_deferred_cpu_tasks = execution.metrics.maximum_deferred_cpu_tasks,
                    .early_successor_releases = execution.metrics.early_successor_releases,
                    .completion_waits = execution.metrics.completion_waits,
                    .correct = true,
                });
                if (!warmup) samples[worker_index][repetition] = execution.metrics.end_to_end_ns;
            }
        }

        const baseline_index = indexOfOneWorker(options.workers);
        for (options.workers, 0..) |workers, worker_index| {
            const summary = try Statistics.summarize(
                allocator,
                samples[worker_index],
                options.bootstrap_iterations,
                options.seed ^ @as(u64, @intCast(size_index * 31 + worker_index + 1)),
            );
            const effect = try Statistics.pairedEffect(
                allocator,
                samples[baseline_index],
                samples[worker_index],
                options.bootstrap_iterations,
                options.seed ^ @as(u64, @intCast(size_index * 67 + worker_index + 1)),
            );
            try observations.append(allocator, .{
                .input_size = size,
                .dag_width = analysis.maximum_ready_width,
                .workers = workers,
                .sample_count = summary.sample_count,
                .mean_ns = summary.mean_ns,
                .ci_low_ns = summary.mean_ci_low_ns,
                .ci_high_ns = summary.mean_ci_high_ns,
                .coefficient_of_variation = summary.coefficient_of_variation,
                .speedup_vs_one_worker = effect.speedup_ratio,
                .speedup_ci_low = effect.speedup_ci_low,
                .speedup_ci_high = effect.speedup_ci_high,
                .paired_cohens_dz = effect.paired_cohens_dz,
            });
        }
    }

    const directory = try std.fs.path.join(allocator, &.{
        "results",                                                                                "concurrency-studies", std.fs.path.stem(source_path),
        try std.fmt.allocPrint(allocator, "study-{d}", .{std.Io.Clock.real.now(io).nanoseconds}),
    });
    try std.Io.Dir.cwd().createDirPath(io, directory);
    const raw_csv = try std.fs.path.join(allocator, &.{ directory, "raw.csv" });
    const summary_csv = try std.fs.path.join(allocator, &.{ directory, "summary.csv" });
    const json_path = try std.fs.path.join(allocator, &.{ directory, "study.json" });
    const plot_path = try std.fs.path.join(allocator, &.{ directory, "plot.vega.json" });
    try writeRawCsv(allocator, io, raw_csv, rows.items);
    try writeSummaryCsv(allocator, io, summary_csv, observations.items);
    try writeJson(allocator, io, json_path, source_path, options, analysis.maximum_ready_width, rows.items, observations.items);
    try writePlot(allocator, io, plot_path);
    return .{ .directory = directory, .raw_csv_path = raw_csv, .summary_csv_path = summary_csv, .json_path = json_path, .plot_path = plot_path, .observations = try observations.toOwnedSlice(allocator) };
}

fn writeRawCsv(allocator: std.mem.Allocator, io: std.Io, path: []const u8, rows: []const Row) !void {
    var output: std.Io.Writer.Allocating = .init(allocator);
    try output.writer.writeAll("input_size,dag_width,workers,repetition,order_index,is_warmup,end_to_end_ns,observed_overlap_ns,backpressure_events,maximum_deferred_cpu_tasks,early_successor_releases,completion_waits,correct\n");
    for (rows) |row| try output.writer.print("{d},{d},{d},{d},{d},{s},{d},{d},{d},{d},{d},{d},{s}\n", .{
        row.input_size,                         row.dag_width,        row.workers,                          row.repetition,          row.order_index,
        if (row.is_warmup) "true" else "false", row.end_to_end_ns,    row.observed_overlap_ns,              row.backpressure_events, row.maximum_deferred_cpu_tasks,
        row.early_successor_releases,           row.completion_waits, if (row.correct) "true" else "false",
    });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = output.written() });
}

fn writeSummaryCsv(allocator: std.mem.Allocator, io: std.Io, path: []const u8, rows: []const Observation) !void {
    var output: std.Io.Writer.Allocating = .init(allocator);
    try output.writer.writeAll("input_size,dag_width,workers,sample_count,mean_ns,ci_low_ns,ci_high_ns,coefficient_of_variation,speedup_vs_one_worker,speedup_ci_low,speedup_ci_high,paired_cohens_dz\n");
    for (rows) |row| try output.writer.print("{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{?d}\n", .{
        row.input_size,      row.dag_width,        row.workers,                  row.sample_count,          row.mean_ns,
        row.ci_low_ns,       row.ci_high_ns,       row.coefficient_of_variation, row.speedup_vs_one_worker, row.speedup_ci_low,
        row.speedup_ci_high, row.paired_cohens_dz,
    });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = output.written() });
}

fn writeJson(allocator: std.mem.Allocator, io: std.Io, path: []const u8, source: []const u8, options: Options, dag_width: usize, raw: []const Row, summaries: []const Observation) !void {
    const value = .{
        .schema_version = 1,
        .experiment = "aggregate_concurrency",
        .source_path = source,
        .structural_dag_width = dag_width,
        .options = options,
        .methodology = .{
            .configuration_order = "worker counts shuffled independently within every warm-up and measured repetition",
            .baseline = "one worker",
            .confidence_interval = "95% paired nonparametric bootstrap",
            .dag_width_note = "structural width is measured from the selected source DAG; compare study files from multiple DAG sources for width analysis",
        },
        .raw_measurements = raw,
        .summaries = summaries,
    };
    var output: std.Io.Writer.Allocating = .init(allocator);
    try output.writer.print("{f}\n", .{std.json.fmt(value, .{ .whitespace = .indent_2 })});
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = output.written() });
}

fn writePlot(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !void {
    const specification = .{
        .@"$schema" = "https://vega.github.io/schema/vega-lite/v5.json",
        .description = "HTO bounded-worker performance by input size and structural DAG width",
        .data = .{ .url = "summary.csv", .format = .{ .type = "csv" } },
        .mark = .{ .type = "line", .point = true },
        .encoding = .{
            .x = .{ .field = "input_size", .type = "quantitative", .scale = .{ .type = "log" }, .title = "Input elements" },
            .y = .{ .field = "mean_ns", .type = "quantitative", .scale = .{ .type = "log" }, .title = "Mean execution time (ns)" },
            .color = .{ .field = "workers", .type = "nominal", .title = "CPU workers" },
            .column = .{ .field = "dag_width", .type = "ordinal", .title = "Structural DAG width" },
            .tooltip = &.{
                .{ .field = "input_size", .type = "quantitative" },
                .{ .field = "dag_width", .type = "ordinal" },
                .{ .field = "workers", .type = "nominal" },
                .{ .field = "mean_ns", .type = "quantitative" },
                .{ .field = "speedup_vs_one_worker", .type = "quantitative" },
            },
        },
    };
    var output: std.Io.Writer.Allocating = .init(allocator);
    try output.writer.print("{f}\n", .{std.json.fmt(specification, .{ .whitespace = .indent_2 })});
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = output.written() });
}

fn shuffle(values: []usize, rng: *Statistics.Rng) void {
    var index = values.len;
    while (index > 1) {
        index -= 1;
        const other = rng.index(index + 1);
        std.mem.swap(usize, &values[index], &values[other]);
    }
}

fn indexOfOneWorker(workers: []const usize) usize {
    for (workers, 0..) |value, index| if (value == 1) return index;
    return 0;
}

fn parseList(allocator: std.mem.Allocator, value: []const u8) ![]const usize {
    var result = try std.ArrayList(usize).initCapacity(allocator, 0);
    var parts = std.mem.splitScalar(u8, value, ',');
    while (parts.next()) |part| {
        const parsed = try parseUnsigned(usize, part);
        if (parsed == 0) return error.InvalidConcurrencyStudyOptions;
        for (result.items) |existing| if (existing == parsed) return error.InvalidConcurrencyStudyOptions;
        try result.append(allocator, parsed);
    }
    return result.toOwnedSlice(allocator);
}

fn optionValue(argument: []const u8, prefix: []const u8) ?[]const u8 {
    return if (std.mem.startsWith(u8, argument, prefix)) argument[prefix.len..] else null;
}

fn parseUnsigned(comptime T: type, value: []const u8) !T {
    if (value.len == 0) return error.InvalidConcurrencyStudyOptions;
    return std.fmt.parseUnsigned(T, value, 10) catch error.InvalidConcurrencyStudyOptions;
}

test "concurrency study parses size and worker sweeps" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const options = try parseArguments(arena.allocator(), &.{
        "--sizes=1024,4096", "--workers=1,2", "--repetitions=3", "--bootstrap=100",
    });
    try std.testing.expectEqualSlices(usize, &.{ 1024, 4096 }, options.sizes);
    try std.testing.expectEqualSlices(usize, &.{ 1, 2 }, options.workers);
}
