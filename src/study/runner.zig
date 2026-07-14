const std = @import("std");
const builtin = @import("builtin");
const GraphIR = @import("../ir/tir.zig");
const Cpu = @import("../runtime/cpu.zig");
const Metal = @import("../runtime/metal.zig");
const Benchmark = @import("../benchmark/runner.zig");
const SchedulerBenchmark = @import("../benchmark/schedulers.zig");
const Scheduler = @import("../scheduler/scheduler.zig");
const build_options = @import("build_options");

pub const Options = struct {
    sizes: []const usize,
    warmups: usize = 10,
    repetitions: usize = 30,
    bootstrap_iterations: usize = 5000,
    seed: u64 = 0x48544f5f53545544,
    calibration_path: ?[]const u8 = null,
    fusion: bool = false,
};

pub const ParsedArguments = struct { options: Options };

pub const Environment = struct {
    os: []const u8,
    architecture: []const u8,
    zig_version: []const u8,
    operating_system_version: []const u8,
    cpu: []const u8,
    gpu: []const u8,
    llvm_version: []const u8,
};

pub const RunLink = struct {
    input_size: usize,
    csv_path: []const u8,
    json_path: []const u8,
    csv_sha256: []const u8,
    json_sha256: []const u8,
};

pub const Observation = struct {
    input_size: usize,
    configuration: []const u8,
    mean_ns: f64,
    ci_low_ns: f64,
    ci_high_ns: f64,
    planning_ns: u64,
    planning_sample_count: usize,
    estimated_total_ns: u64,
    empirical_best_configuration: []const u8,
    empirical_best_mean_ns: f64,
    regret_ns: f64,
    regret_ratio: f64,
    best_static_device: ?[]const u8,
    selected_device: ?[]const u8,
    wrong_device_selection: ?bool,
};

pub const Result = struct {
    directory: []const u8,
    summary_csv_path: []const u8,
    manifest_json_path: []const u8,
    plot_spec_path: []const u8,
    timing_svg_path: []const u8,
    observations: []const Observation,
};

const default_sizes = [_]usize{ 1_024, 4_096, 16_384, 65_536, 262_144, 1_048_576 };

pub fn parseArguments(allocator: std.mem.Allocator, arguments: []const []const u8) !ParsedArguments {
    var options = Options{ .sizes = &default_sizes };
    for (arguments) |argument| {
        if (optionValue(argument, "--sizes=")) |value| {
            options.sizes = try parseSizes(allocator, value);
        } else if (optionValue(argument, "--warmups=")) |value| {
            options.warmups = try parseUnsigned(usize, value);
        } else if (optionValue(argument, "--repetitions=")) |value| {
            options.repetitions = try parseUnsigned(usize, value);
        } else if (optionValue(argument, "--bootstrap=")) |value| {
            options.bootstrap_iterations = try parseUnsigned(usize, value);
        } else if (optionValue(argument, "--seed=")) |value| {
            options.seed = try parseUnsigned(u64, value);
        } else if (optionValue(argument, "--calibration=")) |value| {
            if (value.len == 0) return error.InvalidStudyOptions;
            options.calibration_path = value;
        } else if (optionValue(argument, "--fusion=")) |value| {
            options.fusion = if (std.mem.eql(u8, value, "on"))
                true
            else if (std.mem.eql(u8, value, "off"))
                false
            else
                return error.InvalidStudyOptions;
        } else {
            return error.UnknownStudyOption;
        }
    }
    if (options.sizes.len < 2 or options.repetitions < 2 or options.bootstrap_iterations < 100)
        return error.InvalidStudyOptions;
    if (options.fusion and options.calibration_path != null) return error.FusionCalibrationNotAvailable;
    return .{ .options = options };
}

pub fn run(
    allocator: std.mem.Allocator,
    io: std.Io,
    source_path: []const u8,
    graph: GraphIR.ProgramIR,
    oracle_graph: GraphIR.ProgramIR,
    library_path: []const u8,
    metal_source: []const u8,
    artifact_manifest_path: []const u8,
    compilation_ns: u64,
    options: Options,
) !Result {
    if (options.calibration_path) |path| {
        const loaded = try @import("../calibration/runner.zig").loadModels(allocator, io, path);
        for (options.sizes) |evaluation_size| for (loaded.training_sizes) |training_size| {
            if (evaluation_size == training_size) return error.TrainingEvaluationSizeOverlap;
        };
    }
    var observations = try std.ArrayList(Observation).initCapacity(allocator, options.sizes.len * 6);
    const links = try allocator.alloc(RunLink, options.sizes.len);
    for (options.sizes, links) |size, *link| {
        const inputs = try Benchmark.generateInputs(allocator, graph, size);
        const benchmark_options = Benchmark.Options{
            .warmups = options.warmups,
            .repetitions = options.repetitions,
            .bootstrap_iterations = options.bootstrap_iterations,
            .seed = options.seed ^ @as(u64, @intCast(size)),
            .generated_input_size = size,
            .calibration_path = options.calibration_path,
            .fusion = options.fusion,
        };
        const result = try SchedulerBenchmark.run(
            allocator,
            io,
            source_path,
            graph,
            oracle_graph,
            library_path,
            metal_source,
            compilation_ns,
            inputs,
            benchmark_options,
        );
        link.* = .{
            .input_size = size,
            .csv_path = result.csv_path,
            .json_path = result.json_path,
            .csv_sha256 = try hashFile(allocator, io, result.csv_path),
            .json_sha256 = try hashFile(allocator, io, result.json_path),
        };
        try appendObservations(allocator, graph, size, result, &observations);
    }

    const program_name = std.fs.path.stem(source_path);
    const timestamp = std.Io.Clock.real.now(io).nanoseconds;
    const directory = try std.fs.path.join(allocator, &.{
        "results",
        "studies",
        program_name,
        try std.fmt.allocPrint(allocator, "study-{d}", .{timestamp}),
    });
    try std.Io.Dir.cwd().createDirPath(io, directory);
    const summary_csv_path = try std.fs.path.join(allocator, &.{ directory, "summary.csv" });
    const manifest_json_path = try std.fs.path.join(allocator, &.{ directory, "study.json" });
    const plot_spec_path = try std.fs.path.join(allocator, &.{ directory, "plot.vega.json" });
    const timing_svg_path = try std.fs.path.join(allocator, &.{ directory, "timing.svg" });
    try writeSummaryCsv(allocator, io, summary_csv_path, observations.items);
    const environment = try collectEnvironment(allocator, io);
    try writeManifest(
        allocator,
        io,
        manifest_json_path,
        source_path,
        artifact_manifest_path,
        options,
        environment,
        links,
        observations.items,
    );
    try writePlotSpec(allocator, io, plot_spec_path);
    try writeTimingSvg(allocator, io, timing_svg_path, observations.items);
    return .{
        .directory = directory,
        .summary_csv_path = summary_csv_path,
        .manifest_json_path = manifest_json_path,
        .plot_spec_path = plot_spec_path,
        .timing_svg_path = timing_svg_path,
        .observations = try observations.toOwnedSlice(allocator),
    };
}

fn appendObservations(
    allocator: std.mem.Allocator,
    graph: GraphIR.ProgramIR,
    size: usize,
    result: SchedulerBenchmark.Result,
    observations: *std.ArrayList(Observation),
) !void {
    const best_summary = empiricalBest(result.summaries);
    const cpu_mean = findSummary(result.summaries, "cpu_only").statistics.mean_ns;
    const gpu_mean = findSummary(result.summaries, "gpu_only").statistics.mean_ns;
    const best_device: Scheduler.Device = if (cpu_mean <= gpu_mean) .cpu else .gpu;
    const single_task = singleExecutableTask(graph);
    for (result.summaries) |summary| {
        const plan = findPlan(result.plans, summary.configuration);
        const selected = if (single_task) |task_id| selectedDevice(plan, task_id) else null;
        const regret = @max(0, summary.statistics.mean_ns - best_summary.statistics.mean_ns);
        try observations.append(allocator, .{
            .input_size = size,
            .configuration = summary.configuration,
            .mean_ns = summary.statistics.mean_ns,
            .ci_low_ns = summary.statistics.mean_ci_low_ns,
            .ci_high_ns = summary.statistics.mean_ci_high_ns,
            .planning_ns = plan.planning_ns,
            .planning_sample_count = plan.planning_sample_count,
            .estimated_total_ns = plan.estimated_total_ns,
            .empirical_best_configuration = best_summary.configuration,
            .empirical_best_mean_ns = best_summary.statistics.mean_ns,
            .regret_ns = regret,
            .regret_ratio = summary.statistics.mean_ns / best_summary.statistics.mean_ns,
            .best_static_device = if (single_task != null) @tagName(best_device) else null,
            .selected_device = if (selected) |device| @tagName(device) else null,
            .wrong_device_selection = if (selected) |device| device != best_device else null,
        });
    }
}

fn empiricalBest(summaries: []const SchedulerBenchmark.NamedSummary) SchedulerBenchmark.NamedSummary {
    var best = summaries[0];
    for (summaries[1..]) |summary| if (summary.statistics.mean_ns < best.statistics.mean_ns) {
        best = summary;
    };
    return best;
}

fn findSummary(summaries: []const SchedulerBenchmark.NamedSummary, name: []const u8) SchedulerBenchmark.NamedSummary {
    for (summaries) |summary| if (std.mem.eql(u8, summary.configuration, name)) return summary;
    unreachable;
}

fn findPlan(plans: []const SchedulerBenchmark.NamedPlan, name: []const u8) SchedulerBenchmark.NamedPlan {
    for (plans) |plan| if (std.mem.eql(u8, plan.configuration, name)) return plan;
    unreachable;
}

fn singleExecutableTask(graph: GraphIR.ProgramIR) ?GraphIR.TaskId {
    var found: ?GraphIR.TaskId = null;
    for (graph.pipelines[0].tasks) |task_id| {
        if (graph.taskById(task_id).operations.len == 0) continue;
        if (found != null) return null;
        found = task_id;
    }
    return found;
}

fn selectedDevice(plan: SchedulerBenchmark.NamedPlan, task_id: GraphIR.TaskId) ?Scheduler.Device {
    for (plan.assignments) |assignment| if (assignment.task_id == task_id) return assignment.device;
    return null;
}

fn collectEnvironment(allocator: std.mem.Allocator, io: std.Io) !Environment {
    const llvm_config = try std.fs.path.join(allocator, &.{ build_options.llvm_prefix, "bin", "llvm-config" });
    return .{
        .os = @tagName(builtin.os.tag),
        .architecture = @tagName(builtin.cpu.arch),
        .zig_version = builtin.zig_version_string,
        .operating_system_version = try commandOutput(allocator, io, &.{ "sw_vers", "-productVersion" }),
        .cpu = try commandOutput(allocator, io, &.{ "sysctl", "-n", "machdep.cpu.brand_string" }),
        .gpu = try Metal.deviceName(allocator),
        .llvm_version = try commandOutput(allocator, io, &.{ llvm_config, "--version" }),
    };
}

fn commandOutput(allocator: std.mem.Allocator, io: std.Io, argv: []const []const u8) ![]const u8 {
    const result = std.process.run(allocator, io, .{
        .argv = argv,
        .stdout_limit = .limited(64 * 1024),
        .stderr_limit = .limited(64 * 1024),
    }) catch return allocator.dupe(u8, "unknown");
    switch (result.term) {
        .exited => |code| if (code != 0) return allocator.dupe(u8, "unknown"),
        else => return allocator.dupe(u8, "unknown"),
    }
    const trimmed = std.mem.trim(u8, result.stdout, " \t\r\n");
    return if (trimmed.len == 0) allocator.dupe(u8, "unknown") else allocator.dupe(u8, trimmed);
}

fn writeSummaryCsv(allocator: std.mem.Allocator, io: std.Io, path: []const u8, rows: []const Observation) !void {
    var output: std.Io.Writer.Allocating = .init(allocator);
    try output.writer.writeAll("input_size,configuration,mean_ns,ci_low_ns,ci_high_ns,planning_ns,planning_sample_count,estimated_total_ns,empirical_best_configuration,empirical_best_mean_ns,regret_ns,regret_ratio,best_static_device,selected_device,wrong_device_selection\n");
    for (rows) |row| try output.writer.print("{d},{s},{d},{d},{d},{d},{d},{d},{s},{d},{d},{d},{s},{s},{s}\n", .{
        row.input_size,
        row.configuration,
        row.mean_ns,
        row.ci_low_ns,
        row.ci_high_ns,
        row.planning_ns,
        row.planning_sample_count,
        row.estimated_total_ns,
        row.empirical_best_configuration,
        row.empirical_best_mean_ns,
        row.regret_ns,
        row.regret_ratio,
        row.best_static_device orelse "",
        row.selected_device orelse "",
        if (row.wrong_device_selection) |wrong| if (wrong) "true" else "false" else "",
    });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = output.written() });
}

fn writeManifest(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    source_path: []const u8,
    artifact_manifest_path: []const u8,
    options: Options,
    environment: Environment,
    links: []const RunLink,
    observations: []const Observation,
) !void {
    const value = .{
        .schema_version = 1,
        .experiment = "scheduler_size_sweep",
        .source_path = source_path,
        .artifact_manifest_path = artifact_manifest_path,
        .artifact_manifest_sha256 = try hashFile(allocator, io, artifact_manifest_path),
        .options = options,
        .environment = environment,
        .methodology = .{
            .training_evaluation_separation = "calibration data must be produced separately",
            .randomization = "eight policy orders randomized independently within every size and round",
            .regret = "observed policy mean minus best observed policy mean at the same size",
            .wrong_device_scope = "reported only when the pipeline contains one executable task",
            .raw_data = "each linked scheduler JSON contains every warm-up and measured observation",
        },
        .runs = links,
        .observations = observations,
    };
    var output: std.Io.Writer.Allocating = .init(allocator);
    try output.writer.print("{f}\n", .{std.json.fmt(value, .{ .whitespace = .indent_2 })});
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = output.written() });
}

fn hashFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ![]const u8 {
    const contents = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
    var digest: [std.crypto.hash.sha2.Sha256.digest_length]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(contents, &digest, .{});
    const encoded = std.fmt.bytesToHex(digest, .lower);
    return allocator.dupe(u8, &encoded);
}

const VegaSpec = struct {
    @"$schema": []const u8,
    description: []const u8,
    data: struct { url: []const u8, format: struct { type: []const u8 } },
    mark: struct { type: []const u8, point: bool },
    encoding: struct {
        x: struct { field: []const u8, type: []const u8, scale: struct { type: []const u8 } },
        y: struct { field: []const u8, type: []const u8, scale: struct { type: []const u8 } },
        color: struct { field: []const u8, type: []const u8 },
        tooltip: []const struct { field: []const u8, type: []const u8 },
    },
};

fn writePlotSpec(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !void {
    const spec = VegaSpec{
        .@"$schema" = "https://vega.github.io/schema/vega-lite/v5.json",
        .description = "HTO scheduler mean execution time across input sizes",
        .data = .{ .url = "summary.csv", .format = .{ .type = "csv" } },
        .mark = .{ .type = "line", .point = true },
        .encoding = .{
            .x = .{ .field = "input_size", .type = "quantitative", .scale = .{ .type = "log" } },
            .y = .{ .field = "mean_ns", .type = "quantitative", .scale = .{ .type = "log" } },
            .color = .{ .field = "configuration", .type = "nominal" },
            .tooltip = &.{
                .{ .field = "input_size", .type = "quantitative" },
                .{ .field = "configuration", .type = "nominal" },
                .{ .field = "mean_ns", .type = "quantitative" },
                .{ .field = "regret_ns", .type = "quantitative" },
            },
        },
    };
    var output: std.Io.Writer.Allocating = .init(allocator);
    try output.writer.print("{f}\n", .{std.json.fmt(spec, .{ .whitespace = .indent_2 })});
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = output.written() });
}

fn writeTimingSvg(allocator: std.mem.Allocator, io: std.Io, path: []const u8, rows: []const Observation) !void {
    const width: f64 = 1000;
    const height: f64 = 600;
    const left: f64 = 90;
    const right: f64 = 220;
    const top: f64 = 50;
    const bottom: f64 = 75;
    const plot_width = width - left - right;
    const plot_height = height - top - bottom;
    var min_size: f64 = @floatFromInt(rows[0].input_size);
    var max_size = min_size;
    var min_time = rows[0].ci_low_ns;
    var max_time = rows[0].ci_high_ns;
    for (rows) |row| {
        min_size = @min(min_size, @as(f64, @floatFromInt(row.input_size)));
        max_size = @max(max_size, @as(f64, @floatFromInt(row.input_size)));
        min_time = @min(min_time, @max(1, row.ci_low_ns));
        max_time = @max(max_time, row.ci_high_ns);
    }
    const x_min = @log(min_size);
    const x_range = @max(1e-9, @log(max_size) - x_min);
    const y_min = @log(@max(1, min_time));
    const y_range = @max(1e-9, @log(@max(1, max_time)) - y_min);

    var output: std.Io.Writer.Allocating = .init(allocator);
    try output.writer.print(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"1000\" height=\"600\" viewBox=\"0 0 1000 600\">\n" ++
            "<rect width=\"1000\" height=\"600\" fill=\"white\"/>\n" ++
            "<style>text{{font-family:system-ui,sans-serif;fill:#172033}} .axis{{stroke:#172033;stroke-width:1.5}} .grid{{stroke:#d9dfeb;stroke-width:1}}</style>\n" ++
            "<text x=\"500\" y=\"28\" text-anchor=\"middle\" font-size=\"20\" font-weight=\"600\">HTO scheduler execution-time sweep</text>\n" ++
            "<line class=\"axis\" x1=\"{d}\" y1=\"{d}\" x2=\"{d}\" y2=\"{d}\"/>\n" ++
            "<line class=\"axis\" x1=\"{d}\" y1=\"{d}\" x2=\"{d}\" y2=\"{d}\"/>\n",
        .{ left, top + plot_height, left + plot_width, top + plot_height, left, top, left, top + plot_height },
    );
    for (0..5) |tick| {
        const fraction = @as(f64, @floatFromInt(tick)) / 4.0;
        const y = top + plot_height * fraction;
        const value = @exp(y_min + y_range * (1.0 - fraction));
        try output.writer.print(
            "<line class=\"grid\" x1=\"{d:.2}\" y1=\"{d:.2}\" x2=\"{d:.2}\" y2=\"{d:.2}\"/><text x=\"{d:.2}\" y=\"{d:.2}\" text-anchor=\"end\" font-size=\"12\">{d:.0}</text>\n",
            .{ left, y, left + plot_width, y, left - 8, y + 4, value },
        );
    }
    const configurations = [_][]const u8{ "cpu_only", "gpu_only", "threshold", "cost_based", "guarded_cost", "locality_aware", "heft", "cpop" };
    const colors = [_][]const u8{ "#2563eb", "#dc2626", "#7c3aed", "#059669", "#0891b2", "#d97706", "#db2777", "#4f46e5" };
    for (configurations, colors, 0..) |configuration, color, config_index| {
        try output.writer.print("<polyline fill=\"none\" stroke=\"{s}\" stroke-width=\"2.5\" points=\"", .{color});
        for (rows) |row| {
            if (!std.mem.eql(u8, row.configuration, configuration)) continue;
            const x = left + (@log(@as(f64, @floatFromInt(row.input_size))) - x_min) / x_range * plot_width;
            const y = top + (1.0 - (@log(@max(1, row.mean_ns)) - y_min) / y_range) * plot_height;
            try output.writer.print("{d:.2},{d:.2} ", .{ x, y });
        }
        try output.writer.writeAll("\"/>\n");
        for (rows) |row| {
            if (!std.mem.eql(u8, row.configuration, configuration)) continue;
            const x = left + (@log(@as(f64, @floatFromInt(row.input_size))) - x_min) / x_range * plot_width;
            const y = top + (1.0 - (@log(@max(1, row.mean_ns)) - y_min) / y_range) * plot_height;
            const ci_top = top + (1.0 - (@log(@max(1, row.ci_high_ns)) - y_min) / y_range) * plot_height;
            const ci_bottom = top + (1.0 - (@log(@max(1, row.ci_low_ns)) - y_min) / y_range) * plot_height;
            try output.writer.print(
                "<line x1=\"{d:.2}\" y1=\"{d:.2}\" x2=\"{d:.2}\" y2=\"{d:.2}\" stroke=\"{s}\"/><circle cx=\"{d:.2}\" cy=\"{d:.2}\" r=\"4\" fill=\"{s}\"/>\n",
                .{ x, ci_top, x, ci_bottom, color, x, y, color },
            );
        }
        const legend_y = top + @as(f64, @floatFromInt(config_index)) * 28;
        try output.writer.print(
            "<line x1=\"{d}\" y1=\"{d:.2}\" x2=\"{d}\" y2=\"{d:.2}\" stroke=\"{s}\" stroke-width=\"3\"/><text x=\"{d}\" y=\"{d:.2}\" font-size=\"13\">{s}</text>\n",
            .{ left + plot_width + 25, legend_y, left + plot_width + 55, legend_y, color, left + plot_width + 65, legend_y + 4, configuration },
        );
    }
    try output.writer.print(
        "<text x=\"{d}\" y=\"{d}\" text-anchor=\"middle\" font-size=\"14\">Input elements (log scale)</text>\n" ++
            "<text x=\"18\" y=\"{d}\" text-anchor=\"middle\" font-size=\"14\" transform=\"rotate(-90 18 {d})\">Mean nanoseconds (log scale)</text>\n" ++
            "<text x=\"{d}\" y=\"{d}\" font-size=\"11\">Sizes: {d:.0}–{d:.0}; vertical bars are bootstrap 95% CIs</text>\n</svg>\n",
        .{ left + plot_width / 2, height - 25, top + plot_height / 2, top + plot_height / 2, left, height - 7, min_size, max_size },
    );
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = output.written() });
}

fn parseSizes(allocator: std.mem.Allocator, value: []const u8) ![]usize {
    var sizes = try std.ArrayList(usize).initCapacity(allocator, 0);
    var parts = std.mem.splitScalar(u8, value, ',');
    while (parts.next()) |part| {
        const size = try parseUnsigned(usize, part);
        if (size == 0) return error.InvalidStudyOptions;
        try sizes.append(allocator, size);
    }
    return sizes.toOwnedSlice(allocator);
}

fn optionValue(argument: []const u8, prefix: []const u8) ?[]const u8 {
    if (!std.mem.startsWith(u8, argument, prefix)) return null;
    return argument[prefix.len..];
}

fn parseUnsigned(comptime T: type, value: []const u8) !T {
    if (value.len == 0) return error.InvalidStudyOptions;
    return std.fmt.parseUnsigned(T, value, 10) catch error.InvalidStudyOptions;
}

const testing = std.testing;

test "study options parse a deterministic size sweep" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const parsed = try parseArguments(arena.allocator(), &.{
        "--sizes=1024,4096,16384",
        "--warmups=3",
        "--repetitions=10",
        "--bootstrap=500",
        "--seed=42",
    });
    try testing.expectEqualSlices(usize, &.{ 1024, 4096, 16384 }, parsed.options.sizes);
    try testing.expectEqual(@as(usize, 3), parsed.options.warmups);
    try testing.expectEqual(@as(u64, 42), parsed.options.seed);
}

test "study regret identifies the empirical best policy" {
    const summaries = [_]SchedulerBenchmark.NamedSummary{
        .{ .configuration = "cpu_only", .statistics = .{ .sample_count = 2, .mean_ns = 100, .median_ns = 100, .standard_deviation_ns = 0, .coefficient_of_variation = 0, .minimum_ns = 100, .maximum_ns = 100, .confidence_level = 0.95, .mean_ci_low_ns = 100, .mean_ci_high_ns = 100 } },
        .{ .configuration = "gpu_only", .statistics = .{ .sample_count = 2, .mean_ns = 50, .median_ns = 50, .standard_deviation_ns = 0, .coefficient_of_variation = 0, .minimum_ns = 50, .maximum_ns = 50, .confidence_level = 0.95, .mean_ci_low_ns = 50, .mean_ci_high_ns = 50 } },
    };
    try testing.expectEqualStrings("gpu_only", empiricalBest(&summaries).configuration);
}
