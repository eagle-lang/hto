const std = @import("std");

const Lexer = @import("./lexer/lexer.zig").Lexer;
const TokenPrinter = @import("./tokens/printer.zig");
const Parser = @import("./parser/parser.zig").Parser;
const AstPrinter = @import("./ast/printer.zig");
const GraphIR = @import("./ir/tir.zig");
const ShapeBindings = @import("./ir/shapes.zig");
const Fusion = @import("./ir/fusion.zig");
const GraphPrinter = @import("./ir/printer.zig");
const Analyzer = @import("./semantic/analyzer.zig").Analyzer;
const Cli = @import("./cli.zig");
const Cpu = @import("./runtime/cpu.zig");
const KernelIR = @import("./ir/kernel.zig");
const LlvmBackend = @import("./backend/llvm.zig").Backend;
const ArtifactBuilder = @import("./artifact/builder.zig");
const LlvmRuntime = @import("./runtime/llvm.zig");
const Benchmark = @import("./benchmark/runner.zig");
const AsyncBenchmark = @import("./benchmark/async.zig");
const SchedulerBenchmark = @import("./benchmark/schedulers.zig");
const Calibration = @import("./calibration/runner.zig");
const MetalCodegen = @import("./codegen/metal.zig");
const MetalRuntime = @import("./runtime/metal.zig");
const Study = @import("./study/runner.zig");
const ShapeStudy = @import("./study/shapes.zig");
const ConcurrencyStudy = @import("./study/concurrency.zig");
const PublicationStudy = @import("./study/publication.zig");
const Pgm = @import("./adapters/pgm.zig");
const Scheduler = @import("./scheduler/scheduler.zig");
const ScheduledRuntime = @import("./runtime/scheduled.zig");
const ConcurrentRuntime = @import("./runtime/concurrent.zig");

const log = std.log.scoped(.root);

// Public module handles make the compiler phases available to embedders and
// ensure their unit tests are discovered by `zig build test`.
pub const diagnostics = @import("./diagnostics.zig");
pub const tokens = @import("./tokens/tokens.zig");
pub const token_printer = @import("./tokens/printer.zig");
pub const lexer = @import("./lexer/lexer.zig");
pub const ast = @import("./ast/ast.zig");
pub const ast_printer = @import("./ast/printer.zig");
pub const parser = @import("./parser/parser.zig");
pub const graph_ir = @import("./ir/tir.zig");
pub const shape_bindings = @import("./ir/shapes.zig");
pub const graph_fusion = @import("./ir/fusion.zig");
pub const semantic = @import("./semantic/analyzer.zig");
pub const cli = @import("./cli.zig");
pub const graph_printer = @import("./ir/printer.zig");
pub const cpu = @import("./runtime/cpu.zig");
pub const kernel_ir = @import("./ir/kernel.zig");
pub const llvm_backend = @import("./backend/llvm.zig");
pub const artifact_builder = @import("./artifact/builder.zig");
pub const llvm_runtime = @import("./runtime/llvm.zig");
pub const benchmark = @import("./benchmark/runner.zig");
pub const async_benchmark = @import("./benchmark/async.zig");
pub const benchmark_statistics = @import("./benchmark/statistics.zig");
pub const scheduler_benchmark = @import("./benchmark/schedulers.zig");
pub const calibration = @import("./calibration/runner.zig");
pub const scheduler = @import("./scheduler/scheduler.zig");
pub const metal_codegen = @import("./codegen/metal.zig");
pub const metal_runtime = @import("./runtime/metal.zig");
pub const scheduled_runtime = @import("./runtime/scheduled.zig");
pub const dag_runtime = @import("./runtime/dag.zig");
pub const concurrent_runtime = @import("./runtime/concurrent.zig");
pub const study = @import("./study/runner.zig");
pub const shape_study = @import("./study/shapes.zig");
pub const concurrency_study = @import("./study/concurrency.zig");
pub const publication_study = @import("./study/publication.zig");
/// Demo-only file adapter. Core HTO execution accepts typed buffers and has no
/// knowledge of images or the PGM file format.
pub const demo_pgm_adapter = @import("./adapters/pgm.zig");

pub fn Run(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(allocator);
    var stdout_buffer: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buffer);

    const invocation = Cli.parse(args) catch |err| {
        try Cli.writeUsage(&stdout.interface);
        try stdout.flush();
        return err;
    };
    if (invocation == .help) {
        try Cli.writeUsage(&stdout.interface);
        try stdout.flush();
        return;
    }

    if (invocation == .evaluate) {
        const result = try PublicationStudy.run(allocator, init.io, invocation.evaluate.arguments);
        try stdout.interface.print(
            \\Publication evaluation complete
            \\  preset:               {s}
            \\  directory:            {s}
            \\  scheduler regret:     {s}
            \\  concurrency summary:  {s}
            \\  manifest:             {s}
            \\  checksums:            {s}
            \\  final figures:        {s}, {s}
            \\
        , .{ result.preset, result.directory, result.regret_csv_path, result.concurrency_csv_path, result.manifest_path, result.checksums_path, result.regret_svg_path, result.concurrency_svg_path });
        try stdout.flush();
        return;
    }

    const path = switch (invocation) {
        .check => |value| value,
        .lexer => |value| value,
        .parser => |value| value,
        .ir => |value| value,
        .inspect => |value| value,
        .inspect_ast => |value| value,
        .emit_llvm => |value| value,
        .emit_metal => |value| value,
        .build => |value| value,
        .run => |value| value.path,
        .run_llvm => |value| value.path,
        .run_metal => |value| value.path,
        .run_async => |value| value.path,
        .benchmark => |value| value.path,
        .benchmark_async => |value| value.path,
        .benchmark_schedulers => |value| value.path,
        .calibrate => |value| value.path,
        .calibrate_shapes => |value| value.path,
        .study => |value| value.path,
        .study_shapes => |value| value.path,
        .study_concurrency => |value| value.path,
        .evaluate => unreachable,
        .image => |value| value.source_path,
        .help => unreachable,
    };
    const source = try readFile(init.io, allocator, path);

    if (invocation == .lexer) {
        const scanner = try Lexer.init(allocator, source);
        const token_stream = try scanner.scan();
        try TokenPrinter.render(token_stream.items, &stdout.interface);
        try stdout.flush();
        return;
    }

    const scanner = try Lexer.init(allocator, source);
    const syntax_parser = try Parser.init(allocator, scanner);
    const program = try syntax_parser.parse();

    if (invocation == .parser or invocation == .inspect_ast) {
        try AstPrinter.render(program, &stdout.interface);
        try stdout.flush();
        return;
    }

    var reporter = try diagnostics.Reporter.init(allocator);
    var analyzer = Analyzer.init(allocator, &reporter);
    if (!try analyzer.analyze(program)) {
        reporter.render(path, source);
        return error.SemanticAnalysisFailed;
    }

    var builder = GraphIR.Builder.init(allocator);
    var graph = try builder.lowerProgram(program);

    switch (invocation) {
        .check => try stdout.interface.print("checked {s}: {d} task(s), {d} buffer(s), {d} pipeline(s)\n", .{
            path, graph.tasks.len, graph.buffers.len, graph.pipelines.len,
        }),
        .ir, .inspect => try GraphPrinter.render(graph, &stdout.interface),
        .lexer, .parser, .inspect_ast => unreachable,
        .emit_llvm => {
            const kernels = try KernelIR.lower(allocator, graph);
            var backend = try LlvmBackend.init(allocator, path);
            defer backend.deinit();
            try backend.emit(kernels);
            try backend.optimize();
            const llvm_ir = try backend.toString(allocator);
            try stdout.interface.writeAll(llvm_ir);
        },
        .emit_metal => {
            const kernels = try KernelIR.lower(allocator, graph);
            try MetalCodegen.render(kernels, &stdout.interface);
        },
        .build => {
            const kernels = try KernelIR.lower(allocator, graph);
            const artifacts = try ArtifactBuilder.build(allocator, init.io, path, source, kernels);
            try stdout.interface.print(
                \\Built {s}
                \\  unoptimized IR: {s}
                \\  optimized IR:   {s}
                \\  object:         {s}
                \\  library:        {s}
                \\  manifest:       {s}
                \\
            , .{
                artifacts.directory,
                artifacts.unoptimized_ir,
                artifacts.optimized_ir,
                artifacts.object,
                artifacts.library,
                artifacts.manifest,
            });
        },
        .run => |run| {
            const prepared = try ShapeBindings.prepareArguments(allocator, run.inputs);
            try ShapeBindings.bindProgram(allocator, &graph, prepared.bindings);
            const inputs = try allocator.alloc(Cpu.Input, prepared.values.len);
            for (prepared.values, inputs) |assignment, *input| input.* = try Cpu.parseInputForGraph(allocator, graph, assignment);
            var interpreter = Cpu.Interpreter.init(allocator);
            const result = try interpreter.execute(graph, inputs);
            try Cpu.writeResult(result, &stdout.interface);
        },
        .run_llvm => |run| {
            const prepared = try ShapeBindings.prepareArguments(allocator, run.inputs);
            try ShapeBindings.bindProgram(allocator, &graph, prepared.bindings);
            const inputs = try allocator.alloc(Cpu.Input, prepared.values.len);
            for (prepared.values, inputs) |assignment, *input| input.* = try Cpu.parseInputForGraph(allocator, graph, assignment);

            var reference_interpreter = Cpu.Interpreter.init(allocator);
            const reference = try reference_interpreter.execute(graph, inputs);

            const kernels = try KernelIR.lower(allocator, graph);
            const compilation_start = std.Io.Clock.Timestamp.now(init.io, .awake);
            const artifacts = try ArtifactBuilder.build(allocator, init.io, path, source, kernels);
            const compilation_ns: u64 = @intCast(compilation_start.untilNow(init.io).raw.nanoseconds);
            const execution = try LlvmRuntime.execute(allocator, init.io, graph, artifacts.library, inputs);
            const comparison = try LlvmRuntime.compare(reference, execution.result, 1e-6, 1e-5);

            try Cpu.writeResult(execution.result, &stdout.interface);
            try stdout.interface.print(
                \\Correctness: {s}
                \\  max absolute error: {d}
                \\  max relative error: {d}
                \\Timings (nanoseconds)
                \\  compilation:  {d}
                \\  library load: {d}
                \\  kernel total: {d}
                \\
            , .{
                if (comparison.passed) "PASS" else "FAIL",
                comparison.max_absolute_error,
                comparison.max_relative_error,
                compilation_ns,
                execution.library_load_ns,
                execution.kernel_total_ns,
            });
            for (execution.task_timings) |timing| {
                try stdout.interface.print("  task {s}: {d}\n", .{ timing.task, timing.nanoseconds });
            }
            if (!comparison.passed) {
                try stdout.flush();
                return error.CorrectnessValidationFailed;
            }
        },
        .run_metal => |run| {
            const prepared = try ShapeBindings.prepareArguments(allocator, run.inputs);
            try ShapeBindings.bindProgram(allocator, &graph, prepared.bindings);
            const inputs = try allocator.alloc(Cpu.Input, prepared.values.len);
            for (prepared.values, inputs) |assignment, *input| input.* = try Cpu.parseInputForGraph(allocator, graph, assignment);

            var reference_interpreter = Cpu.Interpreter.init(allocator);
            const reference = try reference_interpreter.execute(graph, inputs);
            const kernels = try KernelIR.lower(allocator, graph);
            var metal_source: std.Io.Writer.Allocating = .init(allocator);
            try MetalCodegen.render(kernels, &metal_source.writer);
            var session = try MetalRuntime.Session.init(allocator, init.io, metal_source.written());
            defer session.deinit();
            const execution = try session.run(allocator, graph, inputs);
            const comparison = try LlvmRuntime.compare(reference, execution.result, 1e-6, 1e-5);

            try Cpu.writeResult(execution.result, &stdout.interface);
            try stdout.interface.print(
                \\Correctness: {s}
                \\  max absolute error: {d}
                \\  max relative error: {d}
                \\Timings (nanoseconds)
                \\  shader compilation: {d}
                \\  GPU total:          {d}
                \\
            , .{
                if (comparison.passed) "PASS" else "FAIL",
                comparison.max_absolute_error,
                comparison.max_relative_error,
                execution.shader_compilation_ns,
                execution.gpu_total_ns,
            });
            for (execution.task_timings) |timing| {
                try stdout.interface.print("  task {s}: host={d}, gpu={d}\n", .{
                    timing.task,
                    timing.host_ns,
                    timing.gpu_ns,
                });
            }
            if (!comparison.passed) {
                try stdout.flush();
                return error.CorrectnessValidationFailed;
            }
        },
        .run_async => |run| {
            if (!MetalRuntime.available()) return error.MetalUnavailable;
            const parsed_arguments = try Benchmark.parseArguments(allocator, run.inputs);
            try ShapeBindings.bindProgram(allocator, &graph, parsed_arguments.options.dimension_bindings);
            const inputs = try Benchmark.prepareInputs(allocator, graph, parsed_arguments);
            const generated_run = parsed_arguments.options.generated_input_size != null;

            var reference_interpreter = Cpu.Interpreter.init(allocator);
            const reference = try reference_interpreter.execute(graph, inputs);
            const kernels = try KernelIR.lower(allocator, graph);
            const artifacts = try ArtifactBuilder.build(allocator, init.io, path, source, kernels);
            var llvm_session = try LlvmRuntime.Session.init(allocator, init.io, artifacts.library);
            defer llvm_session.deinit();
            var metal_source: std.Io.Writer.Allocating = .init(allocator);
            try MetalCodegen.render(kernels, &metal_source.writer);
            var metal_session = try MetalRuntime.Session.init(allocator, init.io, metal_source.written());
            defer metal_session.deinit();
            const costs = try Scheduler.estimateCosts(allocator, graph, inputElementCount(inputs), .{});
            const plan = try Scheduler.schedule(
                allocator,
                graph,
                graph.pipelines[0],
                .cost_based,
                costs,
                .{ .gpu_available = true },
            );
            var worker_pool = try ConcurrentRuntime.WorkerPool.init(
                allocator,
                init.io,
                ConcurrentRuntime.recommendedWorkerCount(graph, plan, parsed_arguments.options.worker_count),
            );
            defer worker_pool.deinit();
            const execution = try ConcurrentRuntime.executeWithPool(
                allocator,
                init.io,
                graph,
                inputs,
                plan,
                &llvm_session,
                &metal_session,
                &worker_pool,
            );
            const comparison = try LlvmRuntime.compare(reference, execution.result, 1e-5, 1e-4);
            if (generated_run) {
                try stdout.interface.print("Result {s}: <{d} generated values>\n", .{
                    execution.result.name,
                    cpuValueElementCount(execution.result.value),
                });
            } else try Cpu.writeResult(execution.result, &stdout.interface);
            try stdout.interface.print(
                \\Correctness: {s}
                \\Concurrent execution
                \\  end-to-end:             {d} ns
                \\  summed task work:        {d} ns
                \\  observed overlap:        {d} ns
                \\  serial-work speedup:     {d:.4}x
                \\  parallel ready batches: {d}
                \\  maximum ready width:     {d}
                \\  CPU tasks:               {d}
                \\  GPU tasks:               {d}
                \\  Metal allocations:       {d}
                \\  host -> GPU syncs:       {d}
                \\  GPU -> host syncs:       {d}
                \\  resident GPU reuses:     {d}
                \\  Metal commands submitted:{d}
                \\  completion wait:         {d} ns
                \\  persistent worker pool:  {d} thread(s)
                \\  CPU jobs dispatched:     {d}
                \\  early successor releases:{d}
                \\  completion checks:       {d}
                \\  native completion waits:{d}
                \\  backpressure events:    {d}
                \\  max deferred CPU tasks: {d}
                \\
            , .{
                if (comparison.passed) "PASS" else "FAIL",
                execution.metrics.end_to_end_ns,
                execution.metrics.serial_task_ns,
                execution.metrics.overlap_ns,
                execution.metrics.speedup_over_serial_work,
                execution.metrics.concurrent_waves,
                execution.metrics.maximum_wave_width,
                execution.metrics.cpu_tasks,
                execution.metrics.gpu_tasks,
                execution.metrics.residency.metal_buffer_allocations,
                execution.metrics.residency.host_to_gpu_synchronizations,
                execution.metrics.residency.gpu_to_host_synchronizations,
                execution.metrics.residency.resident_gpu_input_reuses,
                execution.metrics.metal_commands_submitted,
                execution.metrics.metal_completion_wait_ns,
                execution.metrics.worker_pool_size,
                execution.metrics.cpu_jobs_dispatched,
                execution.metrics.early_successor_releases,
                execution.metrics.completion_checks,
                execution.metrics.completion_waits,
                execution.metrics.worker_backpressure_events,
                execution.metrics.maximum_deferred_cpu_tasks,
            });
            for (execution.task_timings) |timing| try stdout.interface.print(
                "  epoch {d} task {s} on {s}: {d} ns\n",
                .{ timing.dispatch_epoch, timing.task, @tagName(timing.device), timing.nanoseconds },
            );
            if (!comparison.passed) {
                try stdout.flush();
                return error.CorrectnessValidationFailed;
            }
        },
        .benchmark_async => |benchmark_invocation| {
            if (!MetalRuntime.available()) return error.MetalUnavailable;
            const parsed = try Benchmark.parseArguments(allocator, benchmark_invocation.arguments);
            try ShapeBindings.bindProgram(allocator, &graph, parsed.options.dimension_bindings);
            const inputs = try Benchmark.prepareInputs(allocator, graph, parsed);
            var reference_interpreter = Cpu.Interpreter.init(allocator);
            const reference = try reference_interpreter.execute(graph, inputs);
            const kernels = try KernelIR.lower(allocator, graph);
            const artifacts = try ArtifactBuilder.build(allocator, init.io, path, source, kernels);
            var llvm_session = try LlvmRuntime.Session.init(allocator, init.io, artifacts.library);
            defer llvm_session.deinit();
            var metal_source: std.Io.Writer.Allocating = .init(allocator);
            try MetalCodegen.render(kernels, &metal_source.writer);
            var metal_session = try MetalRuntime.Session.init(allocator, init.io, metal_source.written());
            defer metal_session.deinit();
            const costs = try Scheduler.estimateCosts(allocator, graph, inputElementCount(inputs), .{});
            const plan = try Scheduler.schedule(allocator, graph, graph.pipelines[0], .cost_based, costs, .{ .gpu_available = true });
            const result = try AsyncBenchmark.run(
                allocator,
                init.io,
                path,
                graph,
                inputs,
                reference,
                plan,
                &llvm_session,
                &metal_session,
                parsed.options,
            );
            try stdout.interface.print(
                \\Asynchronous CPU/Metal benchmark complete
                \\  measurements:          {s}
                \\  report:                {s}
                \\  concurrent mean:       {d:.2} ns
                \\  concurrent 95% CI:     [{d:.2}, {d:.2}] ns
                \\  mean observed overlap: {d:.2} ns
                \\  serial-work speedup:   {d:.4}x
                \\  speedup 95% CI:        [{d:.4}, {d:.4}]x
                \\  paired Cohen's dz:     {?d:.4}
                \\
            , .{
                result.csv_path,
                result.json_path,
                result.wall_time.mean_ns,
                result.wall_time.mean_ci_low_ns,
                result.wall_time.mean_ci_high_ns,
                result.overlap.mean_ns,
                result.effect.speedup_ratio,
                result.effect.speedup_ci_low,
                result.effect.speedup_ci_high,
                result.effect.paired_cohens_dz,
            });
        },
        .benchmark => |benchmark_invocation| {
            const parsed = try Benchmark.parseArguments(allocator, benchmark_invocation.arguments);
            try ShapeBindings.bindProgram(allocator, &graph, parsed.options.dimension_bindings);
            const execution_graph = if (parsed.options.fusion) fused: {
                const result = try Fusion.run(allocator, graph);
                if (result.fused_groups == 0) return error.NoFusibleMapChains;
                break :fused result.program;
            } else graph;
            const inputs = try Benchmark.prepareInputs(allocator, execution_graph, parsed);
            const kernels = try KernelIR.lower(allocator, execution_graph);
            const unfused_library: ?[]const u8 = if (parsed.options.fusion) baseline: {
                const unfused_kernels = try KernelIR.lower(allocator, graph);
                const unfused_artifacts = try ArtifactBuilder.build(allocator, init.io, path, source, unfused_kernels);
                break :baseline unfused_artifacts.library;
            } else null;
            const compilation_start = std.Io.Clock.Timestamp.now(init.io, .awake);
            const artifacts = try ArtifactBuilder.buildWithOptions(allocator, init.io, path, source, kernels, .{
                .fusion_enabled = parsed.options.fusion,
                .original_task_count = graph.tasks.len,
                .executable_task_count = execution_graph.tasks.len,
                .original_buffer_count = graph.buffers.len,
                .executable_buffer_count = execution_graph.buffers.len,
            });
            const compilation_ns: u64 = @intCast(compilation_start.untilNow(init.io).raw.nanoseconds);
            const result = try Benchmark.run(
                allocator,
                init.io,
                path,
                execution_graph,
                graph,
                artifacts.library,
                unfused_library,
                compilation_ns,
                inputs,
                parsed.options,
            );
            try stdout.interface.print(
                \\Benchmark complete
                \\  CSV:  {s}
                \\  JSON: {s}
                \\LLVM O3 end-to-end time
                \\  mean:   {d:.2} ns
                \\  median: {d:.2} ns
                \\  95% CI: [{d:.2}, {d:.2}] ns
                \\Effect versus Zig reference
                \\  speedup: {d:.4}x
                \\  95% CI:  [{d:.4}x, {d:.4}x]
                \\  paired Cohen's dz: {any}
                \\
            , .{
                result.csv_path,
                result.json_path,
                result.llvm_summary.mean_ns,
                result.llvm_summary.median_ns,
                result.llvm_summary.mean_ci_low_ns,
                result.llvm_summary.mean_ci_high_ns,
                result.effect.speedup_ratio,
                result.effect.speedup_ci_low,
                result.effect.speedup_ci_high,
                result.effect.paired_cohens_dz,
            });
            if (result.fusion_effect) |effect| try stdout.interface.print(
                \\Fusion effect (LLVM O3 unfused vs fused)
                \\  speedup: {d:.4}x
                \\  95% CI:  [{d:.4}x, {d:.4}x]
                \\  paired Cohen's dz: {any}
                \\
            , .{
                effect.speedup_ratio,
                effect.speedup_ci_low,
                effect.speedup_ci_high,
                effect.paired_cohens_dz,
            });
        },
        .benchmark_schedulers => |benchmark_invocation| {
            const parsed = try Benchmark.parseArguments(allocator, benchmark_invocation.arguments);
            try ShapeBindings.bindProgram(allocator, &graph, parsed.options.dimension_bindings);
            const execution_graph = if (parsed.options.fusion) fused: {
                const result = try Fusion.run(allocator, graph);
                if (result.fused_groups == 0) return error.NoFusibleMapChains;
                break :fused result.program;
            } else graph;
            const inputs = try Benchmark.prepareInputs(allocator, execution_graph, parsed);
            const kernels = try KernelIR.lower(allocator, execution_graph);
            var metal_source: std.Io.Writer.Allocating = .init(allocator);
            try MetalCodegen.render(kernels, &metal_source.writer);
            const compilation_start = std.Io.Clock.Timestamp.now(init.io, .awake);
            const artifacts = try ArtifactBuilder.buildWithOptions(allocator, init.io, path, source, kernels, .{
                .fusion_enabled = parsed.options.fusion,
                .original_task_count = graph.tasks.len,
                .executable_task_count = execution_graph.tasks.len,
                .original_buffer_count = graph.buffers.len,
                .executable_buffer_count = execution_graph.buffers.len,
            });
            const compilation_ns: u64 = @intCast(compilation_start.untilNow(init.io).raw.nanoseconds);
            const result = try SchedulerBenchmark.run(
                allocator,
                init.io,
                path,
                execution_graph,
                graph,
                artifacts.library,
                metal_source.written(),
                compilation_ns,
                inputs,
                parsed.options,
            );
            try stdout.interface.print(
                \\Scheduler benchmark complete
                \\  CSV:  {s}
                \\  JSON: {s}
                \\
            , .{ result.csv_path, result.json_path });
            for (result.summaries) |summary| {
                try stdout.interface.print(
                    "  {s}: mean={d:.2} ns, 95% CI=[{d:.2}, {d:.2}] ns\n",
                    .{
                        summary.configuration,
                        summary.statistics.mean_ns,
                        summary.statistics.mean_ci_low_ns,
                        summary.statistics.mean_ci_high_ns,
                    },
                );
            }
            try stdout.interface.writeAll("Effects versus CPU-only\n");
            for (result.effects) |effect| {
                try stdout.interface.print(
                    "  {s}: speedup={d:.4}x, 95% CI=[{d:.4}x, {d:.4}x], Cohen's dz={any}\n",
                    .{
                        effect.treatment,
                        effect.statistics.speedup_ratio,
                        effect.statistics.speedup_ci_low,
                        effect.statistics.speedup_ci_high,
                        effect.statistics.paired_cohens_dz,
                    },
                );
            }
        },
        .calibrate => |calibration_invocation| {
            const parsed = try Calibration.parseArguments(allocator, calibration_invocation.arguments);
            const kernels = try KernelIR.lower(allocator, graph);
            var metal_source: std.Io.Writer.Allocating = .init(allocator);
            try MetalCodegen.render(kernels, &metal_source.writer);
            const compilation_start = std.Io.Clock.Timestamp.now(init.io, .awake);
            const artifacts = try ArtifactBuilder.build(allocator, init.io, path, source, kernels);
            const compilation_ns: u64 = @intCast(compilation_start.untilNow(init.io).raw.nanoseconds);
            const result = try Calibration.run(
                allocator,
                init.io,
                path,
                graph,
                artifacts.library,
                metal_source.written(),
                compilation_ns,
                parsed.options,
            );
            try stdout.interface.print(
                \\Hardware calibration complete
                \\  CSV:  {s}
                \\  JSON: {s}
                \\
            , .{ result.csv_path, result.json_path });
            for (result.models) |model| {
                try stdout.interface.print(
                    "  {s} ({s}): resident crossover={any}, cold crossover={any} elements\n",
                    .{
                        model.task,
                        model.opcode,
                        model.resident_crossover_elements,
                        model.cold_crossover_elements,
                    },
                );
            }
        },
        .calibrate_shapes => |calibration_invocation| {
            const options = try Calibration.parseShapeArguments(allocator, calibration_invocation.arguments);
            const kernels = try KernelIR.lower(allocator, graph);
            var metal_source: std.Io.Writer.Allocating = .init(allocator);
            try MetalCodegen.render(kernels, &metal_source.writer);
            const compilation_start = std.Io.Clock.Timestamp.now(init.io, .awake);
            const artifacts = try ArtifactBuilder.build(allocator, init.io, path, source, kernels);
            const compilation_ns: u64 = @intCast(compilation_start.untilNow(init.io).raw.nanoseconds);
            const result = try Calibration.runShapes(
                allocator,
                init.io,
                path,
                graph,
                artifacts.library,
                metal_source.written(),
                compilation_ns,
                options,
            );
            try stdout.interface.print(
                \\Rectangular matrix calibration complete
                \\  CSV:  {s}
                \\  JSON: {s}
                \\  training shapes: {d}
                \\
            , .{ result.csv_path, result.json_path, options.shapes.len });
        },
        .study => |study_invocation| {
            const parsed = try Study.parseArguments(allocator, study_invocation.arguments);
            const execution_graph = if (parsed.options.fusion) fused: {
                const result = try Fusion.run(allocator, graph);
                if (result.fused_groups == 0) return error.NoFusibleMapChains;
                break :fused result.program;
            } else graph;
            const kernels = try KernelIR.lower(allocator, execution_graph);
            var metal_source: std.Io.Writer.Allocating = .init(allocator);
            try MetalCodegen.render(kernels, &metal_source.writer);
            const compilation_start = std.Io.Clock.Timestamp.now(init.io, .awake);
            const artifacts = try ArtifactBuilder.buildWithOptions(allocator, init.io, path, source, kernels, .{
                .fusion_enabled = parsed.options.fusion,
                .original_task_count = graph.tasks.len,
                .executable_task_count = execution_graph.tasks.len,
                .original_buffer_count = graph.buffers.len,
                .executable_buffer_count = execution_graph.buffers.len,
            });
            const compilation_ns: u64 = @intCast(compilation_start.untilNow(init.io).raw.nanoseconds);
            const result = try Study.run(
                allocator,
                init.io,
                path,
                execution_graph,
                graph,
                artifacts.library,
                metal_source.written(),
                artifacts.manifest,
                compilation_ns,
                parsed.options,
            );
            try stdout.interface.print(
                \\Study complete
                \\  directory: {s}
                \\  summary:   {s}
                \\  manifest:  {s}
                \\  plot spec: {s}
                \\  SVG chart: {s}
                \\
            , .{ result.directory, result.summary_csv_path, result.manifest_json_path, result.plot_spec_path, result.timing_svg_path });
        },
        .study_shapes => |shape_invocation| {
            const options = try ShapeStudy.parseArguments(allocator, shape_invocation.arguments);
            const kernels = try KernelIR.lower(allocator, graph);
            var metal_source: std.Io.Writer.Allocating = .init(allocator);
            try MetalCodegen.render(kernels, &metal_source.writer);
            const compilation_start = std.Io.Clock.Timestamp.now(init.io, .awake);
            const artifacts = try ArtifactBuilder.build(allocator, init.io, path, source, kernels);
            const compilation_ns: u64 = @intCast(compilation_start.untilNow(init.io).raw.nanoseconds);
            const result = try ShapeStudy.run(
                allocator,
                init.io,
                path,
                graph,
                artifacts.library,
                metal_source.written(),
                compilation_ns,
                options,
            );
            try stdout.interface.print(
                \\Matrix shape study complete
                \\  directory: {s}
                \\  CSV:       {s}
                \\  JSON:      {s}
                \\  plot spec: {s}
                \\  SVG chart: {s}
                \\  shapes:    {d}
                \\
            , .{ result.directory, result.csv_path, result.json_path, result.plot_path, result.svg_path, options.shapes.len });
        },
        .study_concurrency => |study_invocation| {
            if (!MetalRuntime.available()) return error.MetalUnavailable;
            const options = try ConcurrencyStudy.parseArguments(allocator, study_invocation.arguments);
            const kernels = try KernelIR.lower(allocator, graph);
            const artifacts = try ArtifactBuilder.build(allocator, init.io, path, source, kernels);
            var metal_source: std.Io.Writer.Allocating = .init(allocator);
            try MetalCodegen.render(kernels, &metal_source.writer);
            const result = try ConcurrencyStudy.run(
                allocator,
                init.io,
                path,
                graph,
                artifacts.library,
                metal_source.written(),
                options,
            );
            try stdout.interface.print(
                \\Concurrency study complete
                \\  directory: {s}
                \\  raw CSV:   {s}
                \\  summary:   {s}
                \\  JSON:      {s}
                \\  plot spec: {s}
                \\
            , .{ result.directory, result.raw_csv_path, result.summary_csv_path, result.json_path, result.plot_path });
            for (result.observations) |observation| try stdout.interface.print(
                "  size={d}, width={d}, workers={d}: mean={d:.2} ns, speedup-vs-1={d:.4}x\n",
                .{ observation.input_size, observation.dag_width, observation.workers, observation.mean_ns, observation.speedup_vs_one_worker },
            );
        },
        .image => |image_invocation| {
            const backend = try parseImageBackend(image_invocation.arguments);
            const image = try Pgm.read(allocator, init.io, image_invocation.input_path);
            const bindings = [_]ShapeBindings.Binding{
                .{ .name = "height", .value = @intCast(image.height) },
                .{ .name = "width", .value = @intCast(image.width) },
            };
            try ShapeBindings.bindProgram(allocator, &graph, &bindings);
            const inputs = [_]Cpu.Input{.{ .name = "pixels", .value = .{ .f32_array = image.pixels } }};
            var reference_interpreter = Cpu.Interpreter.init(allocator);
            const reference = try reference_interpreter.execute(graph, &inputs);
            const start = std.Io.Clock.Timestamp.now(init.io, .awake);
            var selected_device: []const u8 = "cpu";
            const result = switch (backend) {
                .cpu => reference,
                .llvm => result: {
                    const kernels = try KernelIR.lower(allocator, graph);
                    const artifacts = try ArtifactBuilder.build(allocator, init.io, path, source, kernels);
                    const execution = try LlvmRuntime.execute(allocator, init.io, graph, artifacts.library, &inputs);
                    if (!(try LlvmRuntime.compare(reference, execution.result, 1e-6, 1e-5)).passed)
                        return error.CorrectnessValidationFailed;
                    selected_device = "cpu-llvm";
                    break :result execution.result;
                },
                .metal => result: {
                    if (!MetalRuntime.available()) return error.MetalUnavailable;
                    const kernels = try KernelIR.lower(allocator, graph);
                    var metal_source: std.Io.Writer.Allocating = .init(allocator);
                    try MetalCodegen.render(kernels, &metal_source.writer);
                    var session = try MetalRuntime.Session.init(allocator, init.io, metal_source.written());
                    defer session.deinit();
                    const execution = try session.run(allocator, graph, &inputs);
                    if (!(try LlvmRuntime.compare(reference, execution.result, 1e-5, 1e-4)).passed)
                        return error.CorrectnessValidationFailed;
                    selected_device = "gpu-metal";
                    break :result execution.result;
                },
                .auto => result: {
                    if (!MetalRuntime.available()) break :result reference;
                    const kernels = try KernelIR.lower(allocator, graph);
                    const artifacts = try ArtifactBuilder.build(allocator, init.io, path, source, kernels);
                    var llvm_session = try LlvmRuntime.Session.init(allocator, init.io, artifacts.library);
                    defer llvm_session.deinit();
                    var metal_source: std.Io.Writer.Allocating = .init(allocator);
                    try MetalCodegen.render(kernels, &metal_source.writer);
                    var metal_session = try MetalRuntime.Session.init(allocator, init.io, metal_source.written());
                    defer metal_session.deinit();
                    const costs = try Scheduler.estimateCosts(allocator, graph, @intCast(image.pixels.len), .{});
                    const plan = try Scheduler.schedule(allocator, graph, graph.pipelines[0], .cost_based, costs, .{ .gpu_available = true });
                    const execution = try ScheduledRuntime.execute(allocator, init.io, graph, &inputs, plan, &llvm_session, &metal_session);
                    if (!(try LlvmRuntime.compare(reference, execution.result, 1e-5, 1e-4)).passed)
                        return error.CorrectnessValidationFailed;
                    for (plan.assignments) |assignment| if (graph.taskById(assignment.task_id).operations.len != 0) {
                        selected_device = if (assignment.device == .gpu) "gpu-metal" else "cpu-llvm";
                        break;
                    };
                    break :result execution.result;
                },
            };
            const pixels = switch (result.value) {
                .f32_array => |values| values,
                else => return error.UnsupportedType,
            };
            try Pgm.write(allocator, init.io, image_invocation.output_path, .{
                .width = image.width,
                .height = image.height,
                .max_value = image.max_value,
                .pixels = pixels,
            });
            try stdout.interface.print(
                \\PGM adapter demonstration complete
                \\  backend: {s}
                \\  dimensions: {d}x{d}
                \\  input:  {s}
                \\  output: {s}
                \\  end-to-end: {d} ns
                \\
            , .{ selected_device, image.width, image.height, image_invocation.input_path, image_invocation.output_path, start.untilNow(init.io).raw.nanoseconds });
        },
        .help, .evaluate => unreachable,
    }
    try stdout.flush();
}

fn readFile(io: std.Io, allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
}

fn inputElementCount(inputs: []const Cpu.Input) u64 {
    for (inputs) |input| return switch (input.value) {
        .f32_array => |values| @intCast(values.len),
        .i32_array => |values| @intCast(values.len),
        .u32_array => |values| @intCast(values.len),
        .i64_array => |values| @intCast(values.len),
        .u64_array => |values| @intCast(values.len),
        .f64_array => |values| @intCast(values.len),
        .f32_scalar, .i32_scalar, .u32_scalar, .i64_scalar, .u64_scalar, .f64_scalar => 1,
    };
    return 1;
}

fn cpuValueElementCount(value: Cpu.Value) usize {
    return switch (value) {
        .f32_array => |values| values.len,
        .i32_array => |values| values.len,
        .u32_array => |values| values.len,
        .i64_array => |values| values.len,
        .u64_array => |values| values.len,
        .f64_array => |values| values.len,
        .f32_scalar, .i32_scalar, .u32_scalar, .i64_scalar, .u64_scalar, .f64_scalar => 1,
    };
}

test {
    _ = diagnostics;
    _ = tokens;
    _ = token_printer;
    _ = lexer;
    _ = ast;
    _ = parser;
    _ = graph_ir;
    _ = graph_fusion;
    _ = semantic;
    _ = cli;
    _ = graph_printer;
    _ = cpu;
    _ = kernel_ir;
    _ = llvm_backend;
    _ = artifact_builder;
    _ = llvm_runtime;
    _ = benchmark;
    _ = async_benchmark;
    _ = benchmark_statistics;
    _ = scheduler_benchmark;
    _ = calibration;
    _ = scheduler;
    _ = metal_codegen;
    _ = metal_runtime;
    _ = scheduled_runtime;
    _ = dag_runtime;
    _ = concurrent_runtime;
    _ = study;
    _ = shape_study;
    _ = concurrency_study;
    _ = publication_study;
    _ = demo_pgm_adapter;
}

const ImageBackend = enum { auto, cpu, llvm, metal };

fn parseImageBackend(arguments: []const []const u8) !ImageBackend {
    if (arguments.len == 0) return .auto;
    if (arguments.len != 1 or !std.mem.startsWith(u8, arguments[0], "--backend=")) return error.InvalidImageOptions;
    const value = arguments[0]["--backend=".len..];
    inline for (std.meta.tags(ImageBackend)) |backend| if (std.mem.eql(u8, value, @tagName(backend))) return backend;
    return error.InvalidImageOptions;
}
