//! Reproducible, multi-program evaluation used to produce paper artifacts.
//!
//! This module intentionally composes the normal scheduler and concurrency
//! runners. Consequently, publication results use the same warm-up policy,
//! randomized execution order, correctness oracle, confidence intervals, and
//! effect-size calculations as interactive experiments.

const std = @import("std");
const Lexer = @import("../lexer/lexer.zig").Lexer;
const Parser = @import("../parser/parser.zig").Parser;
const Analyzer = @import("../semantic/analyzer.zig").Analyzer;
const Diagnostics = @import("../diagnostics.zig");
const GraphIR = @import("../ir/tir.zig");
const KernelIR = @import("../ir/kernel.zig");
const ArtifactBuilder = @import("../artifact/builder.zig");
const MetalCodegen = @import("../codegen/metal.zig");
const Study = @import("runner.zig");
const Concurrency = @import("concurrency.zig");
const ShapeStudy = @import("shapes.zig");
const Calibration = @import("../calibration/runner.zig");

pub const Result = struct {
    preset: []const u8,
    directory: []const u8,
    regret_csv_path: []const u8,
    concurrency_csv_path: []const u8,
    manifest_path: []const u8,
    checksums_path: []const u8,
    regret_svg_path: []const u8,
    concurrency_svg_path: []const u8,
};

const Preset = struct {
    name: []const u8,
    scheduler_programs: []const []const u8,
    concurrency_programs: []const []const u8,
    sizes: []const usize,
    concurrency_sizes: []const usize,
    workers: []const usize,
    warmups: usize,
    repetitions: usize,
    bootstrap_iterations: usize,
    seed: u64,
    calibrated: bool = false,
    calibration_sizes: []const usize = &.{},
};

const quick_sizes = [_]usize{ 16_384, 65_536 };
const publication_sizes = [_]usize{ 1_024, 4_096, 16_384, 65_536, 262_144, 1_048_576 };
const publication_concurrency_sizes = [_]usize{ 16_384, 65_536, 262_144 };
const calibration_sizes = [_]usize{ 512, 2_048, 8_192, 32_768, 131_072, 524_288, 2_097_152 };
const publication_matrix_shapes = [_]ShapeStudy.MatrixShape{
    .{ .m = 16, .k = 32, .n = 16 },
    .{ .m = 32, .k = 64, .n = 16 },
    .{ .m = 64, .k = 64, .n = 64 },
    .{ .m = 128, .k = 64, .n = 128 },
};
const calibration_matrix_shapes = [_]Calibration.MatrixShape{
    .{ .m = 24, .k = 16, .n = 32 },
    .{ .m = 48, .k = 32, .n = 24 },
    .{ .m = 96, .k = 48, .n = 64 },
    .{ .m = 160, .k = 80, .n = 96 },
};
const quick_workers = [_]usize{ 1, 2 };
const publication_workers = [_]usize{ 1, 2, 4, 8 };
const quick_scheduler_programs = [_][]const u8{"examples/research/vector_addition_auto.hto"};
const publication_scheduler_programs = [_][]const u8{
    "examples/research/vector_addition_auto.hto",
    "examples/reduction_sum.hto",
    "examples/saxpy_pipeline.hto",
};
const concurrency_programs = [_][]const u8{
    "examples/vector_addition.hto",
    "examples/gallery/event_driven_release.hto",
    "examples/gallery/bounded_workers.hto",
};

const RegretRow = struct {
    program: []const u8,
    case_label: []const u8,
    input_size: usize,
    configuration: []const u8,
    mean_ns: f64,
    ci_low_ns: f64,
    ci_high_ns: f64,
    empirical_best_configuration: []const u8,
    regret_ns: f64,
    regret_ratio: f64,
    wrong_device_selection: ?bool,
};

const ConcurrencyRow = struct {
    program: []const u8,
    input_size: usize,
    dag_width: usize,
    workers: usize,
    sample_count: usize,
    mean_ns: f64,
    ci_low_ns: f64,
    ci_high_ns: f64,
    speedup_vs_one_worker: f64,
    speedup_ci_low: f64,
    speedup_ci_high: f64,
    paired_cohens_dz: ?f64,
};

const Substudy = struct {
    kind: []const u8,
    program: []const u8,
    directory: []const u8,
    manifest_path: []const u8,
    manifest_sha256: []const u8,
};

pub fn run(allocator: std.mem.Allocator, io: std.Io, arguments: []const []const u8) !Result {
    const preset = try parsePreset(arguments);
    const timestamp = std.Io.Clock.real.now(io).nanoseconds;
    const directory = try std.fs.path.join(allocator, &.{
        "results",                                                         "publication", preset.name,
        try std.fmt.allocPrint(allocator, "evaluation-{d}", .{timestamp}),
    });
    try std.Io.Dir.cwd().createDirPath(io, directory);

    var regret_rows = try std.ArrayList(RegretRow).initCapacity(allocator, 0);
    var concurrency_rows = try std.ArrayList(ConcurrencyRow).initCapacity(allocator, 0);
    var substudies = try std.ArrayList(Substudy).initCapacity(allocator, 0);

    for (preset.scheduler_programs, 0..) |path, program_index| {
        const compiled = try compileProgram(allocator, io, path);
        const calibration_path: ?[]const u8 = if (preset.calibrated) calibrated: {
            const calibration = try Calibration.run(
                allocator,
                io,
                path,
                compiled.graph,
                compiled.artifacts.library,
                compiled.metal_source,
                compiled.compilation_ns,
                .{
                    .sizes = preset.calibration_sizes,
                    .warmups = 5,
                    .repetitions = 15,
                    .seed = preset.seed ^ 0x545241494e ^ @as(u64, @intCast(program_index + 1)),
                },
            );
            try substudies.append(allocator, .{
                .kind = "calibration",
                .program = path,
                .directory = std.fs.path.dirname(calibration.json_path) orelse ".",
                .manifest_path = calibration.json_path,
                .manifest_sha256 = try hashFile(allocator, io, calibration.json_path),
            });
            break :calibrated calibration.json_path;
        } else null;
        const study_result = try Study.run(
            allocator,
            io,
            path,
            compiled.graph,
            compiled.graph,
            compiled.artifacts.library,
            compiled.metal_source,
            compiled.artifacts.manifest,
            compiled.compilation_ns,
            .{
                .sizes = preset.sizes,
                .warmups = preset.warmups,
                .repetitions = preset.repetitions,
                .bootstrap_iterations = preset.bootstrap_iterations,
                .seed = preset.seed ^ @as(u64, @intCast(program_index + 1)),
                .calibration_path = calibration_path,
            },
        );
        for (study_result.observations) |row| try regret_rows.append(allocator, .{
            .program = std.fs.path.stem(path),
            .case_label = try std.fmt.allocPrint(allocator, "n={d}", .{row.input_size}),
            .input_size = row.input_size,
            .configuration = row.configuration,
            .mean_ns = row.mean_ns,
            .ci_low_ns = row.ci_low_ns,
            .ci_high_ns = row.ci_high_ns,
            .empirical_best_configuration = row.empirical_best_configuration,
            .regret_ns = row.regret_ns,
            .regret_ratio = row.regret_ratio,
            .wrong_device_selection = row.wrong_device_selection,
        });
        try substudies.append(allocator, .{
            .kind = "scheduler",
            .program = path,
            .directory = study_result.directory,
            .manifest_path = study_result.manifest_json_path,
            .manifest_sha256 = try hashFile(allocator, io, study_result.manifest_json_path),
        });
    }

    if (std.mem.eql(u8, preset.name, "publication") or preset.calibrated) {
        const path = "examples/rectangular_matrix_multiplication.hto";
        const compiled = try compileProgram(allocator, io, path);
        const shape_calibration_path: ?[]const u8 = if (preset.calibrated) calibrated: {
            const calibration = try Calibration.runShapes(
                allocator,
                io,
                path,
                compiled.graph,
                compiled.artifacts.library,
                compiled.metal_source,
                compiled.compilation_ns,
                .{
                    .shapes = &calibration_matrix_shapes,
                    .warmups = 5,
                    .repetitions = 15,
                    .seed = preset.seed ^ 0x534850545241494e,
                },
            );
            try substudies.append(allocator, .{
                .kind = "shape_calibration",
                .program = path,
                .directory = std.fs.path.dirname(calibration.json_path) orelse ".",
                .manifest_path = calibration.json_path,
                .manifest_sha256 = try hashFile(allocator, io, calibration.json_path),
            });
            break :calibrated calibration.json_path;
        } else null;
        const shape_result = try ShapeStudy.run(
            allocator,
            io,
            path,
            compiled.graph,
            compiled.artifacts.library,
            compiled.metal_source,
            compiled.compilation_ns,
            .{
                .shapes = &publication_matrix_shapes,
                .warmups = preset.warmups,
                .repetitions = preset.repetitions,
                .bootstrap_iterations = preset.bootstrap_iterations,
                .seed = preset.seed ^ 0x534841504553,
                .calibration_path = shape_calibration_path,
            },
        );
        for (shape_result.observations) |row| try regret_rows.append(allocator, .{
            .program = std.fs.path.stem(path),
            .case_label = try std.fmt.allocPrint(allocator, "{d}x{d}x{d}", .{ row.m, row.k, row.n }),
            .input_size = @intCast(row.estimated_operations),
            .configuration = row.configuration,
            .mean_ns = row.mean_ns,
            .ci_low_ns = row.ci_low_ns,
            .ci_high_ns = row.ci_high_ns,
            .empirical_best_configuration = row.empirical_best_configuration,
            .regret_ns = row.regret_ns,
            .regret_ratio = row.regret_ratio,
            .wrong_device_selection = row.wrong_device_selection,
        });
        try substudies.append(allocator, .{
            .kind = "scheduler_shape",
            .program = path,
            .directory = shape_result.directory,
            .manifest_path = shape_result.json_path,
            .manifest_sha256 = try hashFile(allocator, io, shape_result.json_path),
        });
    }

    for (preset.concurrency_programs, 0..) |path, program_index| {
        const compiled = try compileProgram(allocator, io, path);
        const study_result = try Concurrency.run(
            allocator,
            io,
            path,
            compiled.graph,
            compiled.artifacts.library,
            compiled.metal_source,
            .{
                .sizes = preset.concurrency_sizes,
                .workers = preset.workers,
                .warmups = preset.warmups,
                .repetitions = preset.repetitions,
                .bootstrap_iterations = preset.bootstrap_iterations,
                .seed = preset.seed ^ 0x434f4e43 ^ @as(u64, @intCast(program_index + 1)),
            },
        );
        for (study_result.observations) |row| try concurrency_rows.append(allocator, .{
            .program = std.fs.path.stem(path),
            .input_size = row.input_size,
            .dag_width = row.dag_width,
            .workers = row.workers,
            .sample_count = row.sample_count,
            .mean_ns = row.mean_ns,
            .ci_low_ns = row.ci_low_ns,
            .ci_high_ns = row.ci_high_ns,
            .speedup_vs_one_worker = row.speedup_vs_one_worker,
            .speedup_ci_low = row.speedup_ci_low,
            .speedup_ci_high = row.speedup_ci_high,
            .paired_cohens_dz = row.paired_cohens_dz,
        });
        try substudies.append(allocator, .{
            .kind = "concurrency",
            .program = path,
            .directory = study_result.directory,
            .manifest_path = study_result.json_path,
            .manifest_sha256 = try hashFile(allocator, io, study_result.json_path),
        });
    }

    const regret_csv = try pathIn(allocator, directory, "scheduler-regret.csv");
    const concurrency_csv = try pathIn(allocator, directory, "concurrency-summary.csv");
    const regret_spec = try pathIn(allocator, directory, "scheduler-regret.vega.json");
    const concurrency_spec = try pathIn(allocator, directory, "concurrency-scaling.vega.json");
    const regret_svg = try pathIn(allocator, directory, "scheduler-regret.svg");
    const concurrency_svg = try pathIn(allocator, directory, "concurrency-scaling.svg");
    const manifest = try pathIn(allocator, directory, "evaluation.json");
    const checksums = try pathIn(allocator, directory, "checksums.sha256");
    try writeRegretCsv(allocator, io, regret_csv, regret_rows.items);
    try writeConcurrencyCsv(allocator, io, concurrency_csv, concurrency_rows.items);
    try writeSpecs(allocator, io, regret_spec, concurrency_spec);
    try writeRegretSvg(allocator, io, regret_svg, regret_rows.items);
    try writeConcurrencySvg(allocator, io, concurrency_svg, concurrency_rows.items);
    try writeManifest(allocator, io, manifest, preset, substudies.items, regret_rows.items, concurrency_rows.items);
    try writeChecksums(allocator, io, checksums, &.{ regret_csv, concurrency_csv, regret_spec, concurrency_spec, regret_svg, concurrency_svg, manifest });
    return .{ .preset = preset.name, .directory = directory, .regret_csv_path = regret_csv, .concurrency_csv_path = concurrency_csv, .manifest_path = manifest, .checksums_path = checksums, .regret_svg_path = regret_svg, .concurrency_svg_path = concurrency_svg };
}

const Compiled = struct {
    graph: GraphIR.ProgramIR,
    artifacts: ArtifactBuilder.Result,
    metal_source: []const u8,
    compilation_ns: u64,
};

fn compileProgram(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !Compiled {
    const source = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
    const scanner = try Lexer.init(allocator, source);
    const parser = try Parser.init(allocator, scanner);
    const program = try parser.parse();
    var reporter = try Diagnostics.Reporter.init(allocator);
    var analyzer = Analyzer.init(allocator, &reporter);
    if (!try analyzer.analyze(program)) {
        reporter.render(path, source);
        return error.SemanticAnalysisFailed;
    }
    var graph_builder = GraphIR.Builder.init(allocator);
    const graph = try graph_builder.lowerProgram(program);
    const kernels = try KernelIR.lower(allocator, graph);
    var metal: std.Io.Writer.Allocating = .init(allocator);
    try MetalCodegen.render(kernels, &metal.writer);
    const start = std.Io.Clock.Timestamp.now(io, .awake);
    const artifacts = try ArtifactBuilder.build(allocator, io, path, source, kernels);
    return .{
        .graph = graph,
        .artifacts = artifacts,
        .metal_source = try allocator.dupe(u8, metal.written()),
        .compilation_ns = @intCast(start.untilNow(io).raw.nanoseconds),
    };
}

fn parsePreset(arguments: []const []const u8) !Preset {
    var name: []const u8 = "quick";
    for (arguments) |argument| {
        if (std.mem.startsWith(u8, argument, "--preset=")) name = argument["--preset=".len..] else return error.UnknownPublicationOption;
    }
    if (std.mem.eql(u8, name, "quick")) return .{
        .name = "quick",
        .scheduler_programs = &quick_scheduler_programs,
        .concurrency_programs = &concurrency_programs,
        .sizes = &quick_sizes,
        .concurrency_sizes = &quick_sizes,
        .workers = &quick_workers,
        .warmups = 1,
        .repetitions = 3,
        .bootstrap_iterations = 200,
        .seed = 0x48544f5f51554943,
    };
    if (std.mem.eql(u8, name, "publication")) return .{
        .name = "publication",
        .scheduler_programs = &publication_scheduler_programs,
        .concurrency_programs = &concurrency_programs,
        .sizes = &publication_sizes,
        .concurrency_sizes = &publication_concurrency_sizes,
        .workers = &publication_workers,
        .warmups = 10,
        .repetitions = 30,
        .bootstrap_iterations = 5000,
        .seed = 0x48544f5f50415052,
    };
    if (std.mem.eql(u8, name, "calibrated")) return .{
        .name = "calibrated",
        .scheduler_programs = &publication_scheduler_programs,
        .concurrency_programs = &.{},
        .sizes = &publication_sizes,
        .concurrency_sizes = &.{},
        .workers = &.{},
        .warmups = 10,
        .repetitions = 30,
        .bootstrap_iterations = 5000,
        .seed = 0x48544f5f43414c44,
        .calibrated = true,
        .calibration_sizes = &calibration_sizes,
    };
    return error.UnknownPublicationPreset;
}

fn pathIn(allocator: std.mem.Allocator, directory: []const u8, name: []const u8) ![]const u8 {
    return std.fs.path.join(allocator, &.{ directory, name });
}

fn writeRegretCsv(allocator: std.mem.Allocator, io: std.Io, path: []const u8, rows: []const RegretRow) !void {
    var out: std.Io.Writer.Allocating = .init(allocator);
    try out.writer.writeAll("program,case_label,input_size_or_estimated_operations,configuration,mean_ns,ci_low_ns,ci_high_ns,empirical_best_configuration,regret_ns,regret_ratio,wrong_device_selection\n");
    for (rows) |r| try out.writer.print("{s},{s},{d},{s},{d},{d},{d},{s},{d},{d},{s}\n", .{ r.program, r.case_label, r.input_size, r.configuration, r.mean_ns, r.ci_low_ns, r.ci_high_ns, r.empirical_best_configuration, r.regret_ns, r.regret_ratio, if (r.wrong_device_selection) |v| if (v) "true" else "false" else "" });
    try writeFile(io, path, out.written());
}

fn writeConcurrencyCsv(allocator: std.mem.Allocator, io: std.Io, path: []const u8, rows: []const ConcurrencyRow) !void {
    var out: std.Io.Writer.Allocating = .init(allocator);
    try out.writer.writeAll("program,input_size,dag_width,workers,sample_count,mean_ns,ci_low_ns,ci_high_ns,speedup_vs_one_worker,speedup_ci_low,speedup_ci_high,paired_cohens_dz\n");
    for (rows) |r| try out.writer.print("{s},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{?d}\n", .{ r.program, r.input_size, r.dag_width, r.workers, r.sample_count, r.mean_ns, r.ci_low_ns, r.ci_high_ns, r.speedup_vs_one_worker, r.speedup_ci_low, r.speedup_ci_high, r.paired_cohens_dz });
    try writeFile(io, path, out.written());
}

fn writeSpecs(allocator: std.mem.Allocator, io: std.Io, regret: []const u8, concurrency: []const u8) !void {
    const r = .{ .@"$schema" = "https://vega.github.io/schema/vega-lite/v5.json", .description = "Scheduler regret across held-out program-size cases", .data = .{ .url = "scheduler-regret.csv" }, .mark = .{ .type = "bar" }, .encoding = .{ .x = .{ .field = "configuration", .type = "nominal" }, .y = .{ .aggregate = "mean", .field = "regret_ratio", .type = "quantitative" }, .color = .{ .field = "program", .type = "nominal" } } };
    const c = .{ .@"$schema" = "https://vega.github.io/schema/vega-lite/v5.json", .description = "CPU worker speedup across multiple structural DAG widths", .data = .{ .url = "concurrency-summary.csv" }, .mark = .{ .type = "line", .point = true }, .encoding = .{ .x = .{ .field = "workers", .type = "ordinal" }, .y = .{ .field = "speedup_vs_one_worker", .type = "quantitative" }, .color = .{ .field = "program", .type = "nominal" }, .column = .{ .field = "input_size", .type = "ordinal" } } };
    var out: std.Io.Writer.Allocating = .init(allocator);
    try out.writer.print("{f}\n", .{std.json.fmt(r, .{ .whitespace = .indent_2 })});
    try writeFile(io, regret, out.written());
    out = .init(allocator);
    try out.writer.print("{f}\n", .{std.json.fmt(c, .{ .whitespace = .indent_2 })});
    try writeFile(io, concurrency, out.written());
}

fn writeRegretSvg(allocator: std.mem.Allocator, io: std.Io, path: []const u8, rows: []const RegretRow) !void {
    const configs = [_][]const u8{ "cpu_only", "gpu_only", "threshold", "cost_based", "guarded_cost", "locality_aware", "heft", "cpop" };
    var out: std.Io.Writer.Allocating = .init(allocator);
    try svgStart(&out.writer, "Mean scheduler regret across program-size cases", "Mean regret ratio (1.0 is oracle)");
    var maximum: f64 = 1;
    var means: [configs.len]f64 = @splat(0);
    var counts: [configs.len]usize = @splat(0);
    for (rows) |row| for (configs, 0..) |name, i| if (std.mem.eql(u8, row.configuration, name)) {
        means[i] += row.regret_ratio;
        counts[i] += 1;
    };
    for (&means, counts) |*mean, count| {
        if (count > 0) mean.* /= @floatFromInt(count);
        maximum = @max(maximum, mean.*);
    }
    for (configs, means, 0..) |name, mean, i| {
        const x = 100.0 + @as(f64, @floatFromInt(i)) * 145.0;
        const h = 380.0 * mean / maximum;
        try out.writer.print("<rect x=\"{d}\" y=\"{d}\" width=\"95\" height=\"{d}\" fill=\"#2563eb\"/><text x=\"{d}\" y=\"525\" text-anchor=\"middle\" font-size=\"12\">{s}</text><text x=\"{d}\" y=\"{d}\" text-anchor=\"middle\" font-size=\"12\">{d:.3}</text>\n", .{ x, 480.0 - h, h, x + 47.5, name, x + 47.5, 468.0 - h, mean });
    }
    try svgEnd(&out.writer);
    try writeFile(io, path, out.written());
}

fn writeConcurrencySvg(allocator: std.mem.Allocator, io: std.Io, path: []const u8, rows: []const ConcurrencyRow) !void {
    var out: std.Io.Writer.Allocating = .init(allocator);
    try svgStart(&out.writer, "Concurrency speedup by DAG and worker count", "Mean speedup versus one worker");
    const colors = [_][]const u8{ "#2563eb", "#dc2626", "#059669" };
    for (concurrency_programs, colors, 0..) |program_path, color, pi| {
        const program = std.fs.path.stem(program_path);
        var previous: ?struct { x: f64, y: f64 } = null;
        for (publication_workers) |workers| {
            var sum: f64 = 0;
            var count: usize = 0;
            for (rows) |row| if (std.mem.eql(u8, row.program, program) and row.workers == workers) {
                sum += row.speedup_vs_one_worker;
                count += 1;
            };
            if (count == 0) continue;
            const mean = sum / @as(f64, @floatFromInt(count));
            const x = 110.0 + @as(f64, @floatFromInt(workers - 1)) / 7.0 * 620.0;
            const y = 480.0 - @min(3.0, mean) / 3.0 * 380.0;
            if (previous) |p| try out.writer.print("<line x1=\"{d}\" y1=\"{d}\" x2=\"{d}\" y2=\"{d}\" stroke=\"{s}\" stroke-width=\"3\"/>\n", .{ p.x, p.y, x, y, color });
            try out.writer.print("<circle cx=\"{d}\" cy=\"{d}\" r=\"5\" fill=\"{s}\"/><text x=\"760\" y=\"{d}\" fill=\"{s}\" font-size=\"13\">{s}</text>\n", .{ x, y, color, 110.0 + @as(f64, @floatFromInt(pi)) * 24.0, color, program });
            previous = .{ .x = x, .y = y };
        }
    }
    try svgEnd(&out.writer);
    try writeFile(io, path, out.written());
}

fn svgStart(writer: *std.Io.Writer, title: []const u8, ylabel: []const u8) !void {
    try writer.print("<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"900\" height=\"580\"><rect width=\"900\" height=\"580\" fill=\"white\"/><style>text{{font-family:system-ui,sans-serif;fill:#172033}}</style><text x=\"450\" y=\"35\" text-anchor=\"middle\" font-size=\"20\" font-weight=\"600\">{s}</text><line x1=\"80\" y1=\"480\" x2=\"800\" y2=\"480\" stroke=\"#172033\"/><line x1=\"80\" y1=\"75\" x2=\"80\" y2=\"480\" stroke=\"#172033\"/><text x=\"20\" y=\"280\" transform=\"rotate(-90 20 280)\" text-anchor=\"middle\" font-size=\"13\">{s}</text>\n", .{ title, ylabel });
}

fn svgEnd(writer: *std.Io.Writer) !void {
    try writer.writeAll("</svg>\n");
}

fn writeManifest(allocator: std.mem.Allocator, io: std.Io, path: []const u8, preset: Preset, substudies: []const Substudy, regrets: []const RegretRow, concurrency: []const ConcurrencyRow) !void {
    const value = .{ .schema_version = 1, .experiment = "hto_full_research_evaluation", .preset = preset, .methodology = .{ .scheduler_oracle = "minimum observed mean for the same program and input size", .regret_ratio = "policy mean divided by empirical oracle mean", .concurrency_baseline = "paired one-worker execution in the same randomized study", .raw_data = "preserved in the hash-linked substudy directories", .reproduction = "zig build run -- evaluate --preset=publication" }, .substudies = substudies, .scheduler_regret = regrets, .concurrency = concurrency };
    var out: std.Io.Writer.Allocating = .init(allocator);
    try out.writer.print("{f}\n", .{std.json.fmt(value, .{ .whitespace = .indent_2 })});
    try writeFile(io, path, out.written());
}

fn writeChecksums(allocator: std.mem.Allocator, io: std.Io, path: []const u8, files: []const []const u8) !void {
    var out: std.Io.Writer.Allocating = .init(allocator);
    for (files) |file| try out.writer.print("{s}  {s}\n", .{ try hashFile(allocator, io, file), std.fs.path.basename(file) });
    try writeFile(io, path, out.written());
}

fn hashFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ![]const u8 {
    const contents = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
    var digest: [std.crypto.hash.sha2.Sha256.digest_length]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(contents, &digest, .{});
    return allocator.dupe(u8, &std.fmt.bytesToHex(digest, .lower));
}

fn writeFile(io: std.Io, path: []const u8, contents: []const u8) !void {
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = contents });
}

test "publication presets distinguish verification from paper runs" {
    const quick = try parsePreset(&.{"--preset=quick"});
    const paper = try parsePreset(&.{"--preset=publication"});
    const calibrated = try parsePreset(&.{"--preset=calibrated"});
    try std.testing.expect(quick.repetitions < paper.repetitions);
    try std.testing.expect(quick.scheduler_programs.len < paper.scheduler_programs.len);
    try std.testing.expectEqualSlices(usize, &publication_sizes, paper.sizes);
    try std.testing.expectEqualSlices(usize, &publication_concurrency_sizes, paper.concurrency_sizes);
    try std.testing.expect(paper.sizes.len > paper.concurrency_sizes.len);
    try std.testing.expect(calibrated.calibrated);
    for (calibrated.sizes) |evaluation| for (calibrated.calibration_sizes) |training|
        try std.testing.expect(evaluation != training);
    try std.testing.expectError(error.UnknownPublicationPreset, parsePreset(&.{"--preset=unknown"}));
}
