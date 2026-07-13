const std = @import("std");

pub const Invocation = union(enum) {
    help,
    check: []const u8,
    inspect: []const u8,
    emit_llvm: []const u8,
    emit_metal: []const u8,
    build: []const u8,
    run: Run,
    run_llvm: Run,
    run_metal: Run,
    benchmark: Benchmark,
    benchmark_schedulers: Benchmark,
    calibrate: Benchmark,
    study: Benchmark,

    pub const Run = struct {
        path: []const u8,
        inputs: []const []const u8,
    };

    pub const Benchmark = struct {
        path: []const u8,
        arguments: []const []const u8,
    };
};

pub const ParseError = error{InvalidArguments};

/// Parses the small stable command surface. A lone file path remains shorthand
/// for `hto check <file>` so existing development commands keep working.
pub fn parse(args: []const []const u8) ParseError!Invocation {
    if (args.len == 2) {
        if (std.mem.eql(u8, args[1], "--help") or std.mem.eql(u8, args[1], "-h")) return .help;
        return .{ .check = args[1] };
    }
    if (args.len >= 3) {
        if (args.len == 3 and std.mem.eql(u8, args[1], "check")) return .{ .check = args[2] };
        if (args.len == 3 and std.mem.eql(u8, args[1], "inspect")) return .{ .inspect = args[2] };
        if (args.len == 3 and std.mem.eql(u8, args[1], "emit-llvm")) return .{ .emit_llvm = args[2] };
        if (args.len == 3 and std.mem.eql(u8, args[1], "emit-metal")) return .{ .emit_metal = args[2] };
        if (args.len == 3 and std.mem.eql(u8, args[1], "build")) return .{ .build = args[2] };
        if (std.mem.eql(u8, args[1], "run")) return .{ .run = .{ .path = args[2], .inputs = args[3..] } };
        if (std.mem.eql(u8, args[1], "run-llvm")) return .{ .run_llvm = .{ .path = args[2], .inputs = args[3..] } };
        if (std.mem.eql(u8, args[1], "run-metal")) return .{ .run_metal = .{ .path = args[2], .inputs = args[3..] } };
        if (std.mem.eql(u8, args[1], "benchmark")) return .{ .benchmark = .{ .path = args[2], .arguments = args[3..] } };
        if (std.mem.eql(u8, args[1], "benchmark-schedulers")) return .{
            .benchmark_schedulers = .{ .path = args[2], .arguments = args[3..] },
        };
        if (std.mem.eql(u8, args[1], "calibrate")) return .{
            .calibrate = .{ .path = args[2], .arguments = args[3..] },
        };
        if (std.mem.eql(u8, args[1], "study")) return .{
            .study = .{ .path = args[2], .arguments = args[3..] },
        };
    }
    return ParseError.InvalidArguments;
}

pub fn writeUsage(writer: *std.Io.Writer) std.Io.Writer.Error!void {
    try writer.writeAll(
        \\Usage:
        \\  hto check <source.hto>    Validate a program
        \\  hto inspect <source.hto>  Print its buffer-aware task graph
        \\  hto emit-llvm <source.hto>
        \\                            Emit verified, optimized LLVM IR
        \\  hto emit-metal <source.hto>
        \\                            Emit Metal Shading Language
        \\  hto build <source.hto>    Build LLVM IR, object, library, and manifest
        \\  hto run <source.hto> name=1,2,...
        \\                            Execute one pipeline on the CPU
        \\  hto run-llvm <source.hto> name=1,2,...
        \\                            Build and execute optimized LLVM kernels
        \\  hto run-metal <source.hto> name=1,2,...
        \\                            Compile and execute Metal GPU kernels
        \\  hto benchmark <source.hto> [options] [name=1,2,...]
        \\                            Compare Zig reference and LLVM O3
        \\  hto benchmark-schedulers <source.hto> [options] [name=1,2,...]
        \\                            Compare five CPU/Metal scheduling policies
        \\  hto calibrate <source.hto> [--sizes=N,...] [options]
        \\                            Fit CPU/Metal hardware cost coefficients
        \\  hto study <source.hto> [--sizes=N,...] [options]
        \\                            Run an aggregate five-policy size sweep
        \\  hto <source.hto>          Shorthand for `hto check`
        \\
    );
}

test "CLI parses check, inspect, and shorthand commands" {
    const testing = std.testing;
    const inspect = try parse(&.{ "hto", "inspect", "program.hto" });
    try testing.expectEqualStrings("program.hto", inspect.inspect);
    const shorthand = try parse(&.{ "hto", "program.hto" });
    try testing.expectEqualStrings("program.hto", shorthand.check);
    const run = try parse(&.{ "hto", "run", "program.hto", "a=1,2" });
    try testing.expectEqualStrings("a=1,2", run.run.inputs[0]);
    const run_llvm = try parse(&.{ "hto", "run-llvm", "program.hto", "a=1,2" });
    try testing.expectEqualStrings("a=1,2", run_llvm.run_llvm.inputs[0]);
    const run_metal = try parse(&.{ "hto", "run-metal", "program.hto", "a=1,2" });
    try testing.expectEqualStrings("a=1,2", run_metal.run_metal.inputs[0]);
    const benchmark = try parse(&.{ "hto", "benchmark", "program.hto", "--size=1024" });
    try testing.expectEqualStrings("--size=1024", benchmark.benchmark.arguments[0]);
    const schedulers = try parse(&.{ "hto", "benchmark-schedulers", "program.hto", "--size=1024" });
    try testing.expectEqualStrings("--size=1024", schedulers.benchmark_schedulers.arguments[0]);
    const calibrate = try parse(&.{ "hto", "calibrate", "program.hto", "--sizes=1024,4096" });
    try testing.expectEqualStrings("--sizes=1024,4096", calibrate.calibrate.arguments[0]);
    const study = try parse(&.{ "hto", "study", "program.hto", "--sizes=1024,4096" });
    try testing.expectEqualStrings("--sizes=1024,4096", study.study.arguments[0]);
    const emit_llvm = try parse(&.{ "hto", "emit-llvm", "program.hto" });
    try testing.expectEqualStrings("program.hto", emit_llvm.emit_llvm);
    const emit_metal = try parse(&.{ "hto", "emit-metal", "program.hto" });
    try testing.expectEqualStrings("program.hto", emit_metal.emit_metal);
    const build = try parse(&.{ "hto", "build", "program.hto" });
    try testing.expectEqualStrings("program.hto", build.build);
    try testing.expectError(ParseError.InvalidArguments, parse(&.{"hto"}));
}
