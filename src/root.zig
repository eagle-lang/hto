const std = @import("std");

const Lexer = @import("./lexer/lexer.zig").Lexer;
const Parser = @import("./parser/parser.zig").Parser;
const GraphIR = @import("./ir/tir.zig");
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
const SchedulerBenchmark = @import("./benchmark/schedulers.zig");
const Calibration = @import("./calibration/runner.zig");
const MetalCodegen = @import("./codegen/metal.zig");
const MetalRuntime = @import("./runtime/metal.zig");
const Study = @import("./study/runner.zig");

const log = std.log.scoped(.root);

// Public module handles make the compiler phases available to embedders and
// ensure their unit tests are discovered by `zig build test`.
pub const diagnostics = @import("./diagnostics.zig");
pub const tokens = @import("./tokens/tokens.zig");
pub const lexer = @import("./lexer/lexer.zig");
pub const ast = @import("./ast/ast.zig");
pub const parser = @import("./parser/parser.zig");
pub const graph_ir = @import("./ir/tir.zig");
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
pub const benchmark_statistics = @import("./benchmark/statistics.zig");
pub const scheduler_benchmark = @import("./benchmark/schedulers.zig");
pub const calibration = @import("./calibration/runner.zig");
pub const scheduler = @import("./scheduler/scheduler.zig");
pub const metal_codegen = @import("./codegen/metal.zig");
pub const metal_runtime = @import("./runtime/metal.zig");
pub const scheduled_runtime = @import("./runtime/scheduled.zig");
pub const study = @import("./study/runner.zig");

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

    const path = switch (invocation) {
        .check => |value| value,
        .inspect => |value| value,
        .emit_llvm => |value| value,
        .emit_metal => |value| value,
        .build => |value| value,
        .run => |value| value.path,
        .run_llvm => |value| value.path,
        .run_metal => |value| value.path,
        .benchmark => |value| value.path,
        .benchmark_schedulers => |value| value.path,
        .calibrate => |value| value.path,
        .study => |value| value.path,
        .help => unreachable,
    };
    const source = try readFile(init.io, allocator, path);

    // create the lexer.
    const scanner = try Lexer.init(allocator, source);
    const syntax_parser = try Parser.init(allocator, scanner);
    const program = try syntax_parser.parse();

    var reporter = try diagnostics.Reporter.init(allocator);
    var analyzer = Analyzer.init(allocator, &reporter);
    if (!try analyzer.analyze(program)) {
        reporter.render(path, source);
        return error.SemanticAnalysisFailed;
    }

    var builder = GraphIR.Builder.init(allocator);
    const graph = try builder.lowerProgram(program);

    switch (invocation) {
        .check => try stdout.interface.print("checked {s}: {d} task(s), {d} buffer(s), {d} pipeline(s)\n", .{
            path, graph.tasks.len, graph.buffers.len, graph.pipelines.len,
        }),
        .inspect => try GraphPrinter.render(graph, &stdout.interface),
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
            const inputs = try allocator.alloc(Cpu.Input, run.inputs.len);
            for (run.inputs, inputs) |assignment, *input| input.* = try Cpu.parseInputForGraph(allocator, graph, assignment);
            var interpreter = Cpu.Interpreter.init(allocator);
            const result = try interpreter.execute(graph, inputs);
            try Cpu.writeResult(result, &stdout.interface);
        },
        .run_llvm => |run| {
            const inputs = try allocator.alloc(Cpu.Input, run.inputs.len);
            for (run.inputs, inputs) |assignment, *input| input.* = try Cpu.parseInputForGraph(allocator, graph, assignment);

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
            const inputs = try allocator.alloc(Cpu.Input, run.inputs.len);
            for (run.inputs, inputs) |assignment, *input| input.* = try Cpu.parseInputForGraph(allocator, graph, assignment);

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
        .benchmark => |benchmark_invocation| {
            const parsed = try Benchmark.parseArguments(allocator, benchmark_invocation.arguments);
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
        .help => unreachable,
    }
    try stdout.flush();
}

fn readFile(io: std.Io, allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
}

test {
    _ = diagnostics;
    _ = tokens;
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
    _ = benchmark_statistics;
    _ = scheduler_benchmark;
    _ = calibration;
    _ = scheduler;
    _ = metal_codegen;
    _ = metal_runtime;
    _ = scheduled_runtime;
    _ = study;
}
