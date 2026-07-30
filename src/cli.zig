const std = @import("std");

pub const Invocation = union(enum) {
    help,
    check: []const u8,
    lexer: []const u8,
    parser: []const u8,
    ir: []const u8,
    inspect: []const u8,
    inspect_ast: []const u8,
    emit_llvm: []const u8,
    emit_metal: []const u8,
    build: []const u8,
    run: Run,
    run_llvm: Run,
    run_metal: Run,
    run_async: Run,
    benchmark: Benchmark,
    benchmark_async: Benchmark,
    benchmark_schedulers: Benchmark,
    calibrate: Benchmark,
    calibrate_shapes: Benchmark,
    study: Benchmark,
    study_shapes: Benchmark,
    study_concurrency: Benchmark,
    evaluate: Publication,
    image: Image,

    pub const Run = struct {
        path: []const u8,
        inputs: []const []const u8,
    };

    pub const Benchmark = struct {
        path: []const u8,
        arguments: []const []const u8,
    };

    pub const Image = struct {
        source_path: []const u8,
        input_path: []const u8,
        output_path: []const u8,
        arguments: []const []const u8,
    };

    pub const Publication = struct {
        arguments: []const []const u8,
    };
};

pub const ParseError = error{InvalidArguments};

/// Parses the small stable command surface. A lone file path remains shorthand
/// for `hto check <file>` so existing development commands keep working.
pub fn parse(args: []const []const u8) ParseError!Invocation {
    // Publication evaluation operates on the versioned program suite, so it
    // deliberately does not accept one source path like the single-DAG tools.
    if (args.len >= 2 and std.mem.eql(u8, args[1], "evaluate")) return .{
        .evaluate = .{ .arguments = args[2..] },
    };
    if (args.len == 2) {
        if (std.mem.eql(u8, args[1], "--help") or std.mem.eql(u8, args[1], "-h")) return .help;
        return .{ .check = args[1] };
    }
    if (args.len >= 3) {
        if (args.len == 3 and std.mem.eql(u8, args[1], "check")) return .{ .check = args[2] };
        if (args.len == 3 and std.mem.eql(u8, args[1], "lexer")) return .{ .lexer = args[2] };
        if (args.len == 3 and std.mem.eql(u8, args[1], "parser")) return .{ .parser = args[2] };
        if (args.len == 3 and std.mem.eql(u8, args[1], "ir")) return .{ .ir = args[2] };
        if (args.len == 3 and std.mem.eql(u8, args[1], "inspect")) return .{ .inspect = args[2] };
        if (args.len == 3 and std.mem.eql(u8, args[1], "inspect-ast")) return .{ .inspect_ast = args[2] };
        if (args.len == 3 and std.mem.eql(u8, args[1], "emit-llvm")) return .{ .emit_llvm = args[2] };
        if (args.len == 3 and std.mem.eql(u8, args[1], "emit-metal")) return .{ .emit_metal = args[2] };
        if (args.len == 3 and std.mem.eql(u8, args[1], "build")) return .{ .build = args[2] };
        if (std.mem.eql(u8, args[1], "run")) return .{ .run = .{ .path = args[2], .inputs = args[3..] } };
        if (std.mem.eql(u8, args[1], "run-llvm")) return .{ .run_llvm = .{ .path = args[2], .inputs = args[3..] } };
        if (std.mem.eql(u8, args[1], "run-metal")) return .{ .run_metal = .{ .path = args[2], .inputs = args[3..] } };
        if (std.mem.eql(u8, args[1], "run-async")) return .{ .run_async = .{ .path = args[2], .inputs = args[3..] } };
        if (std.mem.eql(u8, args[1], "benchmark")) return .{ .benchmark = .{ .path = args[2], .arguments = args[3..] } };
        if (std.mem.eql(u8, args[1], "benchmark-async")) return .{
            .benchmark_async = .{ .path = args[2], .arguments = args[3..] },
        };
        if (std.mem.eql(u8, args[1], "benchmark-schedulers")) return .{
            .benchmark_schedulers = .{ .path = args[2], .arguments = args[3..] },
        };
        if (std.mem.eql(u8, args[1], "calibrate")) return .{
            .calibrate = .{ .path = args[2], .arguments = args[3..] },
        };
        if (std.mem.eql(u8, args[1], "calibrate-shapes")) return .{
            .calibrate_shapes = .{ .path = args[2], .arguments = args[3..] },
        };
        if (std.mem.eql(u8, args[1], "study")) return .{
            .study = .{ .path = args[2], .arguments = args[3..] },
        };
        if (std.mem.eql(u8, args[1], "study-shapes")) return .{
            .study_shapes = .{ .path = args[2], .arguments = args[3..] },
        };
        if (std.mem.eql(u8, args[1], "study-concurrency")) return .{
            .study_concurrency = .{ .path = args[2], .arguments = args[3..] },
        };
        // `image` remains a compatibility alias for early demo scripts. The
        // canonical name makes the command's non-core role explicit.
        if (args.len >= 5 and (std.mem.eql(u8, args[1], "demo-pgm") or std.mem.eql(u8, args[1], "image"))) return .{
            .image = .{ .source_path = args[2], .input_path = args[3], .output_path = args[4], .arguments = args[5..] },
        };
    }
    return ParseError.InvalidArguments;
}

pub fn writeUsage(writer: *std.Io.Writer) std.Io.Writer.Error!void {
    try writer.writeAll(
        \\Usage:
        \\  hto check <source.hto>    Validate a program
        \\  hto lexer <source.hto>    Print the token stream produced by the lexer
        \\  hto parser <source.hto>   Print the abstract syntax tree produced by the parser
        \\  hto ir <source.hto>       Print the lowered buffer-aware Graph IR
        \\  hto inspect <source.hto>  Print its buffer-aware task graph
        \\  hto inspect-ast <source.hto>
        \\                            Print the parsed abstract syntax tree
        \\  hto emit-llvm <source.hto>
        \\                            Emit verified, optimized LLVM IR
        \\  hto emit-metal <source.hto>
        \\                            Emit Metal Shading Language
        \\  hto build <source.hto>    Build LLVM IR, object, library, and manifest
        \\  hto run <source.hto> name=1,2,...
        \\                            Execute one pipeline on the CPU
        \\                            Symbolic shapes: --dim=name=value
        \\  hto run-llvm <source.hto> name=1,2,...
        \\                            Build and execute optimized LLVM kernels
        \\  hto run-metal <source.hto> name=1,2,...
        \\                            Compile and execute Metal GPU kernels
        \\  hto run-async <source.hto> [--size=N | name=1,2,...]
        \\                            Overlap ready LLVM CPU and Metal GPU tasks
        \\                            Optional bounded pool: --workers=N
        \\  hto benchmark <source.hto> [options] [name=1,2,...]
        \\                            Compare Zig reference and LLVM O3
        \\                            Accepts --dim=name=value with explicit inputs
        \\  hto benchmark-async <source.hto> [options] [name=1,2,...]
        \\                            Measure CPU/Metal overlap with paired statistics
        \\                            Accepts --workers=N for backpressure studies
        \\  hto benchmark-schedulers <source.hto> [options] [name=1,2,...]
        \\                            Compare eight CPU/Metal scheduling policies
        \\  hto calibrate <source.hto> [--sizes=N,...] [options]
        \\                            Fit CPU/Metal hardware cost coefficients
        \\  hto calibrate-shapes <source.hto> --shapes=MxKxN,... [options]
        \\                            Fit rectangular matrix cost coefficients
        \\  hto study <source.hto> [--sizes=N,...] [options]
        \\                            Run an aggregate eight-policy size sweep
        \\  hto study-shapes <source.hto> --shapes=MxKxN,... [options]
        \\                            Compare schedulers across matrix shapes
        \\  hto study-concurrency <source.hto> [--sizes=N,...] [--workers=N,...]
        \\                            Randomized worker-count and DAG-width study
        \\  hto evaluate [--preset=quick|publication|calibrated]
        \\                            Run the reproducible multi-DAG publication suite
        \\  hto demo-pgm <source.hto> <input.pgm> <output.pgm> [--backend=auto|cpu|llvm|metal]
        \\                            Run the optional PGM buffer-adapter demo
        \\  hto <source.hto>          Shorthand for `hto check`
        \\
    );
}

/// Stable process exit categories make shell scripts and CI consumers depend
/// on documented failure classes instead of Zig's internal error names.
pub fn exitCode(err: anyerror) u8 {
    return switch (err) {
        error.InvalidArguments => 2,
        error.FileNotFound, error.AccessDenied, error.NotDir => 3,
        error.SemanticAnalysisFailed,
        error.UnexpectedToken,
        error.ExpectedToken,
        error.InvalidType,
        error.InvalidShape,
        => 4,
        error.InvalidInput,
        error.MissingInput,
        error.UnknownInput,
        error.DuplicateInput,
        error.MismatchedLengths,
        error.UnresolvedShape,
        error.InvalidDimensionBinding,
        error.DuplicateDimensionBinding,
        error.UnknownDimension,
        error.DimensionValueConflict,
        => 5,
        error.MetalUnavailable => 6,
        error.CorrectnessValidationFailed => 7,
        error.TrainingEvaluationShapeOverlap => 8,
        error.TrainingEvaluationSizeOverlap => 8,
        error.InvalidImageOptions,
        error.InvalidPgm,
        error.UnsupportedMaxValue,
        error.PixelCountMismatch,
        => 9,
        else => 1,
    };
}

/// Prints a concise recovery-oriented message. Detailed compiler diagnostics
/// are emitted at the source location before this summary is reached.
pub fn writeError(writer: *std.Io.Writer, err: anyerror) std.Io.Writer.Error!void {
    const message = switch (err) {
        error.InvalidArguments => "invalid command or arguments; run `hto --help` for usage",
        error.FileNotFound => "source file was not found",
        error.AccessDenied => "permission denied while accessing a required file",
        error.SemanticAnalysisFailed => "program failed semantic analysis; fix the diagnostics above",
        error.InvalidInput => "an input assignment is malformed or has the wrong scalar type",
        error.MissingInput => "one or more required external buffers were not provided",
        error.UnknownInput => "an input name is not an external buffer in this pipeline",
        error.DuplicateInput => "the same external buffer was provided more than once",
        error.MismatchedLengths => "runtime buffer lengths do not satisfy the declared shapes",
        error.UnresolvedShape => "runtime values are insufficient to resolve a symbolic shape",
        error.InvalidDimensionBinding => "a dimension must use `--dim=name=positive_integer`",
        error.DuplicateDimensionBinding => "a symbolic dimension was bound more than once",
        error.UnknownDimension => "a dimension binding does not name any symbol in the program",
        error.DimensionValueConflict => "a symbolic dimension was assigned conflicting values",
        error.MetalUnavailable => "Metal GPU execution is unavailable on this host; use the CPU/LLVM commands or run on a Metal-capable Mac",
        error.ShaderCompilationFailed => "Metal rejected the generated shader; inspect `hto emit-metal` output",
        error.LibraryOpenFailed => "the generated native library could not be loaded",
        error.MissingSymbol => "a generated kernel symbol is missing from the native library",
        error.LinkFailed => "LLVM artifact linking failed; verify the pinned LLVM 21 toolchain",
        error.CorrectnessValidationFailed => "backend output differs from the CPU reference result",
        error.InvalidBenchmarkOptions,
        error.InvalidCalibrationOptions,
        error.InvalidStudyOptions,
        error.InvalidShapeStudyOptions,
        => "invalid experiment options; run `hto --help` and check the research documentation",
        error.UnknownShapeStudyOption => "unknown matrix shape study option",
        error.TrainingEvaluationShapeOverlap => "an evaluation shape also appears in the calibration training set",
        error.TrainingEvaluationSizeOverlap => "an evaluation size also appears in the calibration training set",
        error.InvalidImageOptions => "invalid image options; choose --backend=auto, cpu, llvm, or metal",
        error.InvalidPgm => "input is not a valid P2 or 8-bit P5 grayscale PGM",
        error.UnsupportedMaxValue => "PGM maximum values above 255 are not supported",
        error.PixelCountMismatch => "PGM raster length does not match its declared dimensions",
        else => null,
    };
    if (message) |value| {
        try writer.print("hto: {s} ({s})\n", .{ value, @errorName(err) });
    } else {
        try writer.print("hto: operation failed ({s})\n", .{@errorName(err)});
    }
}

test "CLI parses compiler stages, inspection aliases, and shorthand commands" {
    const testing = std.testing;
    const lexer = try parse(&.{ "hto", "lexer", "program.hto" });
    try testing.expectEqualStrings("program.hto", lexer.lexer);
    const parser = try parse(&.{ "hto", "parser", "program.hto" });
    try testing.expectEqualStrings("program.hto", parser.parser);
    const ir = try parse(&.{ "hto", "ir", "program.hto" });
    try testing.expectEqualStrings("program.hto", ir.ir);
    const inspect = try parse(&.{ "hto", "inspect", "program.hto" });
    try testing.expectEqualStrings("program.hto", inspect.inspect);
    const inspect_ast = try parse(&.{ "hto", "inspect-ast", "program.hto" });
    try testing.expectEqualStrings("program.hto", inspect_ast.inspect_ast);
    const shorthand = try parse(&.{ "hto", "program.hto" });
    try testing.expectEqualStrings("program.hto", shorthand.check);
    const run = try parse(&.{ "hto", "run", "program.hto", "a=1,2" });
    try testing.expectEqualStrings("a=1,2", run.run.inputs[0]);
    const run_llvm = try parse(&.{ "hto", "run-llvm", "program.hto", "a=1,2" });
    try testing.expectEqualStrings("a=1,2", run_llvm.run_llvm.inputs[0]);
    const run_metal = try parse(&.{ "hto", "run-metal", "program.hto", "a=1,2" });
    try testing.expectEqualStrings("a=1,2", run_metal.run_metal.inputs[0]);
    const run_async = try parse(&.{ "hto", "run-async", "program.hto", "a=1,2" });
    try testing.expectEqualStrings("a=1,2", run_async.run_async.inputs[0]);
    const benchmark = try parse(&.{ "hto", "benchmark", "program.hto", "--size=1024" });
    try testing.expectEqualStrings("--size=1024", benchmark.benchmark.arguments[0]);
    const async_benchmark = try parse(&.{ "hto", "benchmark-async", "program.hto", "--size=1024" });
    try testing.expectEqualStrings("--size=1024", async_benchmark.benchmark_async.arguments[0]);
    const schedulers = try parse(&.{ "hto", "benchmark-schedulers", "program.hto", "--size=1024" });
    try testing.expectEqualStrings("--size=1024", schedulers.benchmark_schedulers.arguments[0]);
    const calibrate = try parse(&.{ "hto", "calibrate", "program.hto", "--sizes=1024,4096" });
    try testing.expectEqualStrings("--sizes=1024,4096", calibrate.calibrate.arguments[0]);
    const calibrate_shapes = try parse(&.{ "hto", "calibrate-shapes", "program.hto", "--shapes=16x32x8,32x16x64" });
    try testing.expectEqualStrings("--shapes=16x32x8,32x16x64", calibrate_shapes.calibrate_shapes.arguments[0]);
    const study = try parse(&.{ "hto", "study", "program.hto", "--sizes=1024,4096" });
    try testing.expectEqualStrings("--sizes=1024,4096", study.study.arguments[0]);
    const shapes = try parse(&.{ "hto", "study-shapes", "program.hto", "--shapes=64x64x64,128x64x256" });
    try testing.expectEqualStrings("--shapes=64x64x64,128x64x256", shapes.study_shapes.arguments[0]);
    const concurrency = try parse(&.{ "hto", "study-concurrency", "program.hto", "--workers=1,2,4" });
    try testing.expectEqualStrings("--workers=1,2,4", concurrency.study_concurrency.arguments[0]);
    const evaluation = try parse(&.{ "hto", "evaluate", "--preset=quick" });
    try testing.expectEqualStrings("--preset=quick", evaluation.evaluate.arguments[0]);
    const default_evaluation = try parse(&.{ "hto", "evaluate" });
    try testing.expectEqual(@as(usize, 0), default_evaluation.evaluate.arguments.len);
    const image = try parse(&.{ "hto", "demo-pgm", "blur.hto", "input.pgm", "output.pgm", "--backend=metal" });
    try testing.expectEqualStrings("input.pgm", image.image.input_path);
    const image_alias = try parse(&.{ "hto", "image", "blur.hto", "input.pgm", "output.pgm" });
    try testing.expectEqualStrings("output.pgm", image_alias.image.output_path);
    const emit_llvm = try parse(&.{ "hto", "emit-llvm", "program.hto" });
    try testing.expectEqualStrings("program.hto", emit_llvm.emit_llvm);
    const emit_metal = try parse(&.{ "hto", "emit-metal", "program.hto" });
    try testing.expectEqualStrings("program.hto", emit_metal.emit_metal);
    const build = try parse(&.{ "hto", "build", "program.hto" });
    try testing.expectEqualStrings("program.hto", build.build);
    try testing.expectError(ParseError.InvalidArguments, parse(&.{"hto"}));
}

test "CLI exposes stable failure exit categories" {
    const testing = std.testing;
    try testing.expectEqual(@as(u8, 2), exitCode(error.InvalidArguments));
    try testing.expectEqual(@as(u8, 3), exitCode(error.FileNotFound));
    try testing.expectEqual(@as(u8, 5), exitCode(error.MissingInput));
    try testing.expectEqual(@as(u8, 6), exitCode(error.MetalUnavailable));
    try testing.expectEqual(@as(u8, 7), exitCode(error.CorrectnessValidationFailed));
    try testing.expectEqual(@as(u8, 1), exitCode(error.UnexpectedReliabilityFailure));
}
