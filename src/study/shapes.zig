const std = @import("std");
const GraphIR = @import("../ir/tir.zig");
const ShapeBindings = @import("../ir/shapes.zig");
const Benchmark = @import("../benchmark/runner.zig");
const SchedulerBenchmark = @import("../benchmark/schedulers.zig");
const Scheduler = @import("../scheduler/scheduler.zig");
const Calibration = @import("../calibration/runner.zig");

pub const MatrixShape = struct { m: u64, k: u64, n: u64 };

pub const Options = struct {
    shapes: []const MatrixShape,
    warmups: usize = 10,
    repetitions: usize = 30,
    bootstrap_iterations: usize = 2000,
    seed: u64 = 0x48544f5f53485045,
    calibration_path: ?[]const u8 = null,
};

pub const Observation = struct {
    shape_index: usize,
    m: u64,
    k: u64,
    n: u64,
    input_elements: u64,
    output_elements: u64,
    estimated_operations: u64,
    configuration: []const u8,
    mean_ns: f64,
    ci_low_ns: f64,
    ci_high_ns: f64,
    planning_ns: u64,
    estimated_total_ns: u64,
    prediction_absolute_error_ns: f64,
    prediction_error_ratio: f64,
    device_switches: usize,
    empirical_best_configuration: []const u8,
    regret_ns: f64,
    regret_ratio: f64,
    best_static_device: []const u8,
    selected_device: []const u8,
    wrong_device_selection: bool,
    raw_csv: []const u8,
    raw_json: []const u8,
};

pub const Result = struct {
    directory: []const u8,
    csv_path: []const u8,
    json_path: []const u8,
    plot_path: []const u8,
    svg_path: []const u8,
    observations: []const Observation,
};

pub fn parseArguments(allocator: std.mem.Allocator, arguments: []const []const u8) !Options {
    var options = Options{ .shapes = &.{} };
    for (arguments) |argument| {
        if (optionValue(argument, "--shapes=")) |value| {
            options.shapes = try parseShapes(allocator, value);
        } else if (optionValue(argument, "--warmups=")) |value| {
            options.warmups = try parseUnsigned(usize, value);
        } else if (optionValue(argument, "--repetitions=")) |value| {
            options.repetitions = try parseUnsigned(usize, value);
        } else if (optionValue(argument, "--bootstrap=")) |value| {
            options.bootstrap_iterations = try parseUnsigned(usize, value);
        } else if (optionValue(argument, "--seed=")) |value| {
            options.seed = try parseUnsigned(u64, value);
        } else if (optionValue(argument, "--calibration=")) |value| {
            if (value.len == 0) return error.InvalidShapeStudyOptions;
            options.calibration_path = value;
        } else return error.UnknownShapeStudyOption;
    }
    if (options.shapes.len < 2 or options.repetitions < 2 or options.bootstrap_iterations < 100)
        return error.InvalidShapeStudyOptions;
    return options;
}

pub fn run(
    allocator: std.mem.Allocator,
    io: std.Io,
    source_path: []const u8,
    source_graph: GraphIR.ProgramIR,
    library_path: []const u8,
    metal_source: []const u8,
    compilation_ns: u64,
    options: Options,
) !Result {
    if (options.calibration_path) |path| {
        const loaded = try Calibration.loadModels(allocator, io, path);
        for (options.shapes) |evaluation| for (loaded.training_shapes) |training| {
            if (evaluation.m == training.m and evaluation.k == training.k and evaluation.n == training.n)
                return error.TrainingEvaluationShapeOverlap;
        };
    }
    var observations = try std.ArrayList(Observation).initCapacity(allocator, options.shapes.len * 6);
    for (options.shapes, 0..) |shape, shape_index| {
        var graph = try ShapeBindings.cloneProgram(allocator, source_graph);
        const bindings = [_]ShapeBindings.Binding{
            .{ .name = "m", .value = shape.m },
            .{ .name = "k", .value = shape.k },
            .{ .name = "n", .value = shape.n },
        };
        try ShapeBindings.bindProgram(allocator, &graph, &bindings);
        const inputs = try Benchmark.generateInputs(allocator, graph, 1);
        const benchmark_options = Benchmark.Options{
            .warmups = options.warmups,
            .repetitions = options.repetitions,
            .bootstrap_iterations = options.bootstrap_iterations,
            .seed = options.seed ^ @as(u64, @intCast(shape_index + 1)),
            .dimension_bindings = &bindings,
            .calibration_path = options.calibration_path,
        };
        const result = try SchedulerBenchmark.run(
            allocator,
            io,
            source_path,
            graph,
            graph,
            library_path,
            metal_source,
            compilation_ns,
            inputs,
            benchmark_options,
        );
        const input_elements = shape.m *| shape.k +| shape.k *| shape.n;
        const output_elements = shape.m *| shape.n;
        const operations = shape.m *| shape.k *| shape.n *| 2;
        const best = empiricalBest(result.summaries);
        const cpu_mean = findSummary(result.summaries, "cpu_only").statistics.mean_ns;
        const gpu_mean = findSummary(result.summaries, "gpu_only").statistics.mean_ns;
        const best_device: Scheduler.Device = if (cpu_mean <= gpu_mean) .cpu else .gpu;
        for (result.summaries) |summary| {
            const plan = findPlan(result.plans, summary.configuration);
            const selected = selectedDevice(graph, plan);
            const prediction_error = @abs(@as(f64, @floatFromInt(plan.estimated_total_ns)) - summary.statistics.mean_ns);
            try observations.append(allocator, .{
                .shape_index = shape_index,
                .m = shape.m,
                .k = shape.k,
                .n = shape.n,
                .input_elements = input_elements,
                .output_elements = output_elements,
                .estimated_operations = operations,
                .configuration = summary.configuration,
                .mean_ns = summary.statistics.mean_ns,
                .ci_low_ns = summary.statistics.mean_ci_low_ns,
                .ci_high_ns = summary.statistics.mean_ci_high_ns,
                .planning_ns = plan.planning_ns,
                .estimated_total_ns = plan.estimated_total_ns,
                .prediction_absolute_error_ns = prediction_error,
                .prediction_error_ratio = prediction_error / @max(1, summary.statistics.mean_ns),
                .device_switches = plan.device_switches,
                .empirical_best_configuration = best.configuration,
                .regret_ns = @max(0, summary.statistics.mean_ns - best.statistics.mean_ns),
                .regret_ratio = summary.statistics.mean_ns / @max(1, best.statistics.mean_ns),
                .best_static_device = @tagName(best_device),
                .selected_device = @tagName(selected),
                .wrong_device_selection = selected != best_device,
                .raw_csv = result.csv_path,
                .raw_json = result.json_path,
            });
        }
    }

    const timestamp = std.Io.Clock.real.now(io).nanoseconds;
    const directory = try std.fs.path.join(allocator, &.{
        "results",                                                    "shape-studies", std.fs.path.stem(source_path),
        try std.fmt.allocPrint(allocator, "study-{d}", .{timestamp}),
    });
    try std.Io.Dir.cwd().createDirPath(io, directory);
    const csv_path = try std.fs.path.join(allocator, &.{ directory, "summary.csv" });
    const json_path = try std.fs.path.join(allocator, &.{ directory, "study.json" });
    const plot_path = try std.fs.path.join(allocator, &.{ directory, "plot.vega.json" });
    const svg_path = try std.fs.path.join(allocator, &.{ directory, "timing.svg" });
    try writeCsv(allocator, io, csv_path, observations.items);
    try writeJson(allocator, io, json_path, source_path, options, observations.items);
    try writePlot(allocator, io, plot_path);
    try writeSvg(allocator, io, svg_path, observations.items, options.shapes);
    return .{
        .directory = directory,
        .csv_path = csv_path,
        .json_path = json_path,
        .plot_path = plot_path,
        .svg_path = svg_path,
        .observations = try observations.toOwnedSlice(allocator),
    };
}

fn parseShapes(allocator: std.mem.Allocator, value: []const u8) ![]const MatrixShape {
    var shapes = try std.ArrayList(MatrixShape).initCapacity(allocator, 0);
    var iterator = std.mem.splitScalar(u8, value, ',');
    while (iterator.next()) |item| {
        var dimensions = std.mem.splitScalar(u8, item, 'x');
        const m = try parseUnsigned(u64, dimensions.next() orelse return error.InvalidShapeStudyOptions);
        const k = try parseUnsigned(u64, dimensions.next() orelse return error.InvalidShapeStudyOptions);
        const n = try parseUnsigned(u64, dimensions.next() orelse return error.InvalidShapeStudyOptions);
        if (dimensions.next() != null or m == 0 or k == 0 or n == 0) return error.InvalidShapeStudyOptions;
        try shapes.append(allocator, .{ .m = m, .k = k, .n = n });
    }
    return shapes.toOwnedSlice(allocator);
}

fn findPlan(plans: []const SchedulerBenchmark.NamedPlan, name: []const u8) SchedulerBenchmark.NamedPlan {
    for (plans) |plan| if (std.mem.eql(u8, plan.configuration, name)) return plan;
    unreachable;
}

fn findSummary(summaries: []const SchedulerBenchmark.NamedSummary, name: []const u8) SchedulerBenchmark.NamedSummary {
    for (summaries) |summary| if (std.mem.eql(u8, summary.configuration, name)) return summary;
    unreachable;
}

fn empiricalBest(summaries: []const SchedulerBenchmark.NamedSummary) SchedulerBenchmark.NamedSummary {
    var best = summaries[0];
    for (summaries[1..]) |summary| if (summary.statistics.mean_ns < best.statistics.mean_ns) {
        best = summary;
    };
    return best;
}

fn selectedDevice(graph: GraphIR.ProgramIR, plan: SchedulerBenchmark.NamedPlan) Scheduler.Device {
    for (plan.assignments) |assignment| if (graph.taskById(assignment.task_id).operations.len != 0)
        return assignment.device;
    return .cpu;
}

fn writeCsv(allocator: std.mem.Allocator, io: std.Io, path: []const u8, rows: []const Observation) !void {
    var output: std.Io.Writer.Allocating = .init(allocator);
    try output.writer.writeAll("shape_index,m,k,n,input_elements,output_elements,estimated_operations,configuration,mean_ns,ci_low_ns,ci_high_ns,planning_ns,estimated_total_ns,prediction_absolute_error_ns,prediction_error_ratio,device_switches,empirical_best_configuration,regret_ns,regret_ratio,best_static_device,selected_device,wrong_device_selection,raw_csv,raw_json\n");
    for (rows) |row| try output.writer.print("{d},{d},{d},{d},{d},{d},{d},{s},{d},{d},{d},{d},{d},{d},{d},{d},{s},{d},{d},{s},{s},{s},{s},{s}\n", .{
        row.shape_index,          row.m,                            row.k,                      row.n,                                               row.input_elements,               row.output_elements,
        row.estimated_operations, row.configuration,                row.mean_ns,                row.ci_low_ns,                                       row.ci_high_ns,                   row.planning_ns,
        row.estimated_total_ns,   row.prediction_absolute_error_ns, row.prediction_error_ratio, row.device_switches,                                 row.empirical_best_configuration, row.regret_ns,
        row.regret_ratio,         row.best_static_device,           row.selected_device,        if (row.wrong_device_selection) "true" else "false", row.raw_csv,                      row.raw_json,
    });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = output.written() });
}

fn writePlot(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !void {
    const spec = .{
        .@"$schema" = "https://vega.github.io/schema/vega-lite/v5.json",
        .description = "HTO scheduler performance across matrix shapes",
        .data = .{ .url = "summary.csv", .format = .{ .type = "csv" } },
        .mark = .{ .type = "line", .point = true },
        .encoding = .{
            .x = .{ .field = "shape_index", .type = "ordinal", .title = "Matrix shape index" },
            .y = .{ .field = "mean_ns", .type = "quantitative", .scale = .{ .type = "log" }, .title = "Mean nanoseconds" },
            .color = .{ .field = "configuration", .type = "nominal" },
            .tooltip = &.{
                .{ .field = "m", .type = "quantitative" },                      .{ .field = "k", .type = "quantitative" },
                .{ .field = "n", .type = "quantitative" },                      .{ .field = "configuration", .type = "nominal" },
                .{ .field = "mean_ns", .type = "quantitative" },                .{ .field = "regret_ns", .type = "quantitative" },
                .{ .field = "prediction_error_ratio", .type = "quantitative" },
            },
        },
    };
    var output: std.Io.Writer.Allocating = .init(allocator);
    try output.writer.print("{f}\n", .{std.json.fmt(spec, .{ .whitespace = .indent_2 })});
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = output.written() });
}

fn writeSvg(allocator: std.mem.Allocator, io: std.Io, path: []const u8, rows: []const Observation, shapes: []const MatrixShape) !void {
    const left: f64 = 85;
    const top: f64 = 50;
    const plot_width: f64 = 690;
    const plot_height: f64 = 450;
    var min_time = @max(1, rows[0].ci_low_ns);
    var max_time = rows[0].ci_high_ns;
    for (rows) |row| {
        min_time = @min(min_time, @max(1, row.ci_low_ns));
        max_time = @max(max_time, row.ci_high_ns);
    }
    const y_min = @log(min_time);
    const y_range = @max(1e-9, @log(@max(1, max_time)) - y_min);
    var output: std.Io.Writer.Allocating = .init(allocator);
    try output.writer.print("<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"1000\" height=\"600\" viewBox=\"0 0 1000 600\"><rect width=\"1000\" height=\"600\" fill=\"white\"/><style>text{{font-family:system-ui,sans-serif;fill:#172033}} .axis{{stroke:#172033;stroke-width:1.5}}</style><text x=\"500\" y=\"28\" text-anchor=\"middle\" font-size=\"20\" font-weight=\"600\">HTO matrix shape scheduler study</text><line class=\"axis\" x1=\"85\" y1=\"500\" x2=\"775\" y2=\"500\"/><line class=\"axis\" x1=\"85\" y1=\"50\" x2=\"85\" y2=\"500\"/>\n", .{});
    for (0..5) |tick| {
        const fraction = @as(f64, @floatFromInt(tick)) / 4.0;
        const y = top + plot_height * fraction;
        const value = @exp(y_min + y_range * (1.0 - fraction));
        try output.writer.print("<line x1=\"85\" y1=\"{d:.2}\" x2=\"775\" y2=\"{d:.2}\" stroke=\"#d9dfeb\"/><text x=\"76\" y=\"{d:.2}\" text-anchor=\"end\" font-size=\"11\">{d:.0}</text>\n", .{ y, y, y + 4, value });
    }
    const names = [_][]const u8{ "cpu_only", "gpu_only", "threshold", "cost_based", "guarded_cost", "locality_aware", "heft", "cpop" };
    const colors = [_][]const u8{ "#2563eb", "#dc2626", "#7c3aed", "#059669", "#0891b2", "#d97706", "#db2777", "#4f46e5" };
    for (names, colors, 0..) |name, color, series| {
        try output.writer.print("<polyline fill=\"none\" stroke=\"{s}\" stroke-width=\"2.5\" points=\"", .{color});
        for (rows) |row| if (std.mem.eql(u8, row.configuration, name)) {
            const x = left + (@as(f64, @floatFromInt(row.shape_index)) + 0.5) / @as(f64, @floatFromInt(shapes.len)) * plot_width;
            const y = top + (1 - (@log(@max(1, row.mean_ns)) - y_min) / y_range) * plot_height;
            try output.writer.print("{d:.2},{d:.2} ", .{ x, y });
        };
        try output.writer.writeAll("\"/>\n");
        for (rows) |row| if (std.mem.eql(u8, row.configuration, name)) {
            const x = left + (@as(f64, @floatFromInt(row.shape_index)) + 0.5) / @as(f64, @floatFromInt(shapes.len)) * plot_width;
            const y = top + (1 - (@log(@max(1, row.mean_ns)) - y_min) / y_range) * plot_height;
            const ci_top = top + (1 - (@log(@max(1, row.ci_high_ns)) - y_min) / y_range) * plot_height;
            const ci_bottom = top + (1 - (@log(@max(1, row.ci_low_ns)) - y_min) / y_range) * plot_height;
            try output.writer.print("<line x1=\"{d:.2}\" y1=\"{d:.2}\" x2=\"{d:.2}\" y2=\"{d:.2}\" stroke=\"{s}\"/><circle cx=\"{d:.2}\" cy=\"{d:.2}\" r=\"4\" fill=\"{s}\"/>\n", .{ x, ci_top, x, ci_bottom, color, x, y, color });
        };
        const legend_y = top + @as(f64, @floatFromInt(series)) * 27;
        try output.writer.print("<line x1=\"805\" y1=\"{d}\" x2=\"835\" y2=\"{d}\" stroke=\"{s}\" stroke-width=\"3\"/><text x=\"845\" y=\"{d}\" font-size=\"13\">{s}</text>\n", .{ legend_y, legend_y, color, legend_y + 4, name });
    }
    for (shapes, 0..) |shape, index| {
        const x = left + (@as(f64, @floatFromInt(index)) + 0.5) / @as(f64, @floatFromInt(shapes.len)) * plot_width;
        try output.writer.print("<text x=\"{d:.2}\" y=\"522\" text-anchor=\"middle\" font-size=\"11\">{d}×{d}×{d}</text>\n", .{ x, shape.m, shape.k, shape.n });
    }
    try output.writer.writeAll("<text x=\"430\" y=\"565\" text-anchor=\"middle\" font-size=\"14\">Matrix shape (M×K×N)</text><text x=\"18\" y=\"275\" text-anchor=\"middle\" font-size=\"14\" transform=\"rotate(-90 18 275)\">Mean nanoseconds (log scale)</text></svg>\n");
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = output.written() });
}

fn writeJson(allocator: std.mem.Allocator, io: std.Io, path: []const u8, source_path: []const u8, options: Options, rows: []const Observation) !void {
    var output: std.Io.Writer.Allocating = .init(allocator);
    try output.writer.print("{f}\n", .{std.json.fmt(.{
        .schema_version = 1,
        .experiment = "matrix_shape_study",
        .source_path = source_path,
        .options = options,
        .observations = rows,
    }, .{ .whitespace = .indent_2 })});
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = output.written() });
}

fn optionValue(argument: []const u8, prefix: []const u8) ?[]const u8 {
    return if (std.mem.startsWith(u8, argument, prefix)) argument[prefix.len..] else null;
}

fn parseUnsigned(comptime T: type, value: []const u8) !T {
    if (value.len == 0) return error.InvalidShapeStudyOptions;
    return std.fmt.parseUnsigned(T, value, 10) catch error.InvalidShapeStudyOptions;
}

const testing = std.testing;

test "matrix shape study parses reproducible shape lists" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const options = try parseArguments(arena.allocator(), &.{
        "--shapes=64x32x16,128x64x256",
        "--repetitions=2",
        "--bootstrap=100",
        "--seed=42",
    });
    try testing.expectEqual(@as(usize, 2), options.shapes.len);
    try testing.expectEqual(@as(u64, 32), options.shapes[0].k);
    try testing.expectEqual(@as(u64, 256), options.shapes[1].n);
    try testing.expectEqual(@as(u64, 42), options.seed);
}
