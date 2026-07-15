//! Publication-oriented measurements for the concurrent CPU/Metal executor.
//!
//! Each repetition records both concurrent wall time and the sum of individual
//! task durations. Their paired ratio measures the overlap obtained by the
//! executor while preserving run-to-run noise in the statistical comparison.

const std = @import("std");
const GraphIR = @import("../ir/tir.zig");
const Cpu = @import("../runtime/cpu.zig");
const Llvm = @import("../runtime/llvm.zig");
const Metal = @import("../runtime/metal.zig");
const Concurrent = @import("../runtime/concurrent.zig");
const Scheduler = @import("../scheduler/scheduler.zig");
const Benchmark = @import("runner.zig");
const Statistics = @import("statistics.zig");

pub const Row = struct {
    repetition: usize,
    is_warmup: bool,
    input_size: usize,
    end_to_end_ns: u64,
    summed_task_work_ns: u64,
    observed_overlap_ns: u64,
    serial_work_speedup: f64,
    concurrent_waves: usize,
    maximum_ready_width: usize,
    cpu_tasks: usize,
    gpu_tasks: usize,
    metal_buffer_allocations: usize,
    host_to_gpu_synchronizations: usize,
    gpu_to_host_synchronizations: usize,
    resident_gpu_input_reuses: usize,
    host_to_gpu_ns: u64,
    gpu_to_host_ns: u64,
    metal_commands_submitted: usize,
    metal_completion_wait_ns: u64,
    worker_pool_size: usize,
    cpu_jobs_dispatched: usize,
    early_successor_releases: usize,
    completion_checks: usize,
    completion_waits: usize,
    worker_backpressure_events: usize,
    maximum_deferred_cpu_tasks: usize,
    correct: bool,
    max_absolute_error: f32,
    max_relative_error: f32,
};

pub const Result = struct {
    csv_path: []const u8,
    json_path: []const u8,
    wall_time: Statistics.Summary,
    serial_work: Statistics.Summary,
    overlap: Statistics.Summary,
    effect: Statistics.Effect,
};

pub fn run(
    allocator: std.mem.Allocator,
    io: std.Io,
    source_path: []const u8,
    graph: GraphIR.ProgramIR,
    inputs: []const Cpu.Input,
    reference: Cpu.Result,
    plan: Scheduler.Plan,
    llvm_session: *Llvm.Session,
    metal_session: *Metal.Session,
    options: Benchmark.Options,
) !Result {
    const total = options.warmups + options.repetitions;
    var rows = try std.ArrayList(Row).initCapacity(allocator, total);
    const wall_samples = try allocator.alloc(u64, options.repetitions);
    const work_samples = try allocator.alloc(u64, options.repetitions);
    const overlap_samples = try allocator.alloc(u64, options.repetitions);
    const input_size = inputElementCount(inputs);
    var worker_pool = try Concurrent.WorkerPool.init(
        allocator,
        io,
        Concurrent.recommendedWorkerCount(graph, plan, options.worker_count),
    );
    defer worker_pool.deinit();

    for (0..total) |round| {
        // A per-run arena prevents large result buffers from accumulating over
        // a long experiment. Sessions and input buffers remain persistent.
        var run_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer run_arena.deinit();
        const execution = try Concurrent.executeWithPool(
            run_arena.allocator(),
            io,
            graph,
            inputs,
            plan,
            llvm_session,
            metal_session,
            &worker_pool,
        );
        const comparison = try Llvm.compare(reference, execution.result, 1e-5, 1e-4);
        const warmup = round < options.warmups;
        const repetition = if (warmup) round else round - options.warmups;
        try rows.append(allocator, .{
            .repetition = repetition,
            .is_warmup = warmup,
            .input_size = input_size,
            .end_to_end_ns = execution.metrics.end_to_end_ns,
            .summed_task_work_ns = execution.metrics.serial_task_ns,
            .observed_overlap_ns = execution.metrics.overlap_ns,
            .serial_work_speedup = execution.metrics.speedup_over_serial_work,
            .concurrent_waves = execution.metrics.concurrent_waves,
            .maximum_ready_width = execution.metrics.maximum_wave_width,
            .cpu_tasks = execution.metrics.cpu_tasks,
            .gpu_tasks = execution.metrics.gpu_tasks,
            .metal_buffer_allocations = execution.metrics.residency.metal_buffer_allocations,
            .host_to_gpu_synchronizations = execution.metrics.residency.host_to_gpu_synchronizations,
            .gpu_to_host_synchronizations = execution.metrics.residency.gpu_to_host_synchronizations,
            .resident_gpu_input_reuses = execution.metrics.residency.resident_gpu_input_reuses,
            .host_to_gpu_ns = execution.metrics.residency.host_to_gpu_ns,
            .gpu_to_host_ns = execution.metrics.residency.gpu_to_host_ns,
            .metal_commands_submitted = execution.metrics.metal_commands_submitted,
            .metal_completion_wait_ns = execution.metrics.metal_completion_wait_ns,
            .worker_pool_size = execution.metrics.worker_pool_size,
            .cpu_jobs_dispatched = execution.metrics.cpu_jobs_dispatched,
            .early_successor_releases = execution.metrics.early_successor_releases,
            .completion_checks = execution.metrics.completion_checks,
            .completion_waits = execution.metrics.completion_waits,
            .worker_backpressure_events = execution.metrics.worker_backpressure_events,
            .maximum_deferred_cpu_tasks = execution.metrics.maximum_deferred_cpu_tasks,
            .correct = comparison.passed,
            .max_absolute_error = comparison.max_absolute_error,
            .max_relative_error = comparison.max_relative_error,
        });
        if (!comparison.passed) return error.CorrectnessValidationFailed;
        if (!warmup) {
            wall_samples[repetition] = execution.metrics.end_to_end_ns;
            work_samples[repetition] = execution.metrics.serial_task_ns;
            overlap_samples[repetition] = execution.metrics.overlap_ns;
        }
    }

    const wall = try Statistics.summarize(allocator, wall_samples, options.bootstrap_iterations, options.seed ^ 0xa501);
    const work = try Statistics.summarize(allocator, work_samples, options.bootstrap_iterations, options.seed ^ 0xa502);
    const overlap = try Statistics.summarize(allocator, overlap_samples, options.bootstrap_iterations, options.seed ^ 0xa503);
    const effect = try Statistics.pairedEffect(allocator, work_samples, wall_samples, options.bootstrap_iterations, options.seed ^ 0xa504);

    const directory = try std.fs.path.join(allocator, &.{ "results", std.fs.path.stem(source_path), "async" });
    try std.Io.Dir.cwd().createDirPath(io, directory);
    const timestamp = std.Io.Clock.real.now(io).nanoseconds;
    const csv_path = try std.fs.path.join(allocator, &.{ directory, try std.fmt.allocPrint(allocator, "measurements-{d}.csv", .{timestamp}) });
    const json_path = try std.fs.path.join(allocator, &.{ directory, try std.fmt.allocPrint(allocator, "benchmark-{d}.json", .{timestamp}) });
    try writeCsv(allocator, io, csv_path, rows.items);
    try writeJson(allocator, io, json_path, source_path, options, plan, rows.items, wall, work, overlap, effect);
    return .{ .csv_path = csv_path, .json_path = json_path, .wall_time = wall, .serial_work = work, .overlap = overlap, .effect = effect };
}

fn inputElementCount(inputs: []const Cpu.Input) usize {
    if (inputs.len == 0) return 0;
    return switch (inputs[0].value) {
        .f32_array => |values| values.len,
        .i32_array => |values| values.len,
        .u32_array => |values| values.len,
        .i64_array => |values| values.len,
        .u64_array => |values| values.len,
        .f64_array => |values| values.len,
        .f32_scalar, .i32_scalar, .u32_scalar, .i64_scalar, .u64_scalar, .f64_scalar => 1,
    };
}

fn writeCsv(allocator: std.mem.Allocator, io: std.Io, path: []const u8, rows: []const Row) !void {
    var output: std.Io.Writer.Allocating = .init(allocator);
    try output.writer.writeAll("repetition,is_warmup,input_size,end_to_end_ns,summed_task_work_ns,observed_overlap_ns,serial_work_speedup,parallel_ready_batches,maximum_ready_width,cpu_tasks,gpu_tasks,metal_buffer_allocations,host_to_gpu_synchronizations,gpu_to_host_synchronizations,resident_gpu_input_reuses,host_to_gpu_ns,gpu_to_host_ns,metal_commands_submitted,metal_completion_wait_ns,worker_pool_size,cpu_jobs_dispatched,early_successor_releases,completion_checks,completion_waits,worker_backpressure_events,maximum_deferred_cpu_tasks,correct,max_absolute_error,max_relative_error\n");
    for (rows) |row| try output.writer.print("{d},{s},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{s},{d},{d}\n", .{
        row.repetition,                   if (row.is_warmup) "true" else "false", row.input_size,
        row.end_to_end_ns,                row.summed_task_work_ns,                row.observed_overlap_ns,
        row.serial_work_speedup,          row.concurrent_waves,                   row.maximum_ready_width,
        row.cpu_tasks,                    row.gpu_tasks,                          row.metal_buffer_allocations,
        row.host_to_gpu_synchronizations, row.gpu_to_host_synchronizations,       row.resident_gpu_input_reuses,
        row.host_to_gpu_ns,               row.gpu_to_host_ns,                     row.metal_commands_submitted,
        row.metal_completion_wait_ns,     row.worker_pool_size,                   row.cpu_jobs_dispatched,
        row.early_successor_releases,     row.completion_checks,                  row.completion_waits,
        row.worker_backpressure_events,   row.maximum_deferred_cpu_tasks,         if (row.correct) "true" else "false",
        row.max_absolute_error,           row.max_relative_error,
    });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = output.written() });
}

fn writeJson(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    source_path: []const u8,
    options: Benchmark.Options,
    plan: Scheduler.Plan,
    rows: []const Row,
    wall: Statistics.Summary,
    work: Statistics.Summary,
    overlap: Statistics.Summary,
    effect: Statistics.Effect,
) !void {
    const value = .{
        .schema_version = 1,
        .experiment = "cpu_metal_async_overlap",
        .source_path = source_path,
        .options = options,
        .methodology = .{
            .paired_observations = true,
            .baseline = "summed_task_work_ns",
            .treatment = "concurrent_end_to_end_ns",
            .configuration_order = "single deterministic concurrent configuration",
            .confidence_interval = "95% paired nonparametric bootstrap",
        },
        .schedule = plan,
        .raw_measurements = rows,
        .summaries = .{ .concurrent_wall_time = wall, .summed_task_work = work, .observed_overlap = overlap },
        .effect = .{
            .speedup_ratio = effect.speedup_ratio,
            .speedup_ci_low = effect.speedup_ci_low,
            .speedup_ci_high = effect.speedup_ci_high,
            .paired_cohens_dz = effect.paired_cohens_dz,
        },
    };
    var output: std.Io.Writer.Allocating = .init(allocator);
    try output.writer.print("{f}\n", .{std.json.fmt(value, .{ .whitespace = .indent_2 })});
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = output.written() });
}
