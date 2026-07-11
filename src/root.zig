const std = @import("std");

const Lexer = @import("./lexer/lexer.zig").Lexer;
const Parser = @import("./parser/parser.zig").Parser;
const GraphIR = @import("./ir/tir.zig");
const GraphPrinter = @import("./ir/printer.zig");
const Analyzer = @import("./semantic/analyzer.zig").Analyzer;
const Cli = @import("./cli.zig");
const Cpu = @import("./runtime/cpu.zig");
const KernelIR = @import("./ir/kernel.zig");
const LlvmBackend = @import("./backend/llvm.zig").Backend;
const ArtifactBuilder = @import("./artifact/builder.zig");
const LlvmRuntime = @import("./runtime/llvm.zig");

const log = std.log.scoped(.root);

// Public module handles make the compiler phases available to embedders and
// ensure their unit tests are discovered by `zig build test`.
pub const diagnostics = @import("./diagnostics.zig");
pub const tokens = @import("./tokens/tokens.zig");
pub const lexer = @import("./lexer/lexer.zig");
pub const ast = @import("./ast/ast.zig");
pub const parser = @import("./parser/parser.zig");
pub const graph_ir = @import("./ir/tir.zig");
pub const semantic = @import("./semantic/analyzer.zig");
pub const cli = @import("./cli.zig");
pub const graph_printer = @import("./ir/printer.zig");
pub const cpu = @import("./runtime/cpu.zig");
pub const kernel_ir = @import("./ir/kernel.zig");
pub const llvm_backend = @import("./backend/llvm.zig");
pub const artifact_builder = @import("./artifact/builder.zig");
pub const llvm_runtime = @import("./runtime/llvm.zig");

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
        .build => |value| value,
        .run => |value| value.path,
        .run_llvm => |value| value.path,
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
            for (run.inputs, inputs) |assignment, *input| input.* = try Cpu.parseInput(allocator, assignment);
            var interpreter = Cpu.Interpreter.init(allocator);
            const result = try interpreter.execute(graph, inputs);
            try Cpu.writeResult(result, &stdout.interface);
        },
        .run_llvm => |run| {
            const inputs = try allocator.alloc(Cpu.Input, run.inputs.len);
            for (run.inputs, inputs) |assignment, *input| input.* = try Cpu.parseInput(allocator, assignment);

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
    _ = semantic;
    _ = cli;
    _ = graph_printer;
    _ = cpu;
    _ = kernel_ir;
    _ = llvm_backend;
    _ = artifact_builder;
    _ = llvm_runtime;
}
