const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const llvm_prefix = b.option(
        []const u8,
        "llvm-prefix",
        "Pinned LLVM installation prefix (requires LLVM 21.x)",
    ) orelse "/opt/homebrew/opt/llvm";

    const mod = b.addModule("hto", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
    });
    const build_options = b.addOptions();
    build_options.addOption([]const u8, "llvm_prefix", llvm_prefix);
    mod.addOptions("build_options", build_options);
    configureLlvm(b, mod, llvm_prefix);
    if (target.result.os.tag == .macos) {
        configureMetal(b, mod);
    } else {
        configureMetalStub(b, mod);
    }

    const exe = b.addExecutable(.{
        .name = "hto",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "hto", .module = mod },
            },
        }),
    });

    b.installArtifact(exe);

    const run_step = b.step("run", "Run the app");

    const run_cmd = b.addRunArtifact(exe);
    run_step.dependOn(&run_cmd.step);

    run_cmd.step.dependOn(b.getInstallStep());

    if (b.args) |args| {
        run_cmd.addArgs(args);
    }

    const mod_tests = b.addTest(.{
        .root_module = mod,
    });

    const run_mod_tests = b.addRunArtifact(mod_tests);

    const exe_tests = b.addTest(.{
        .root_module = exe.root_module,
    });

    const run_exe_tests = b.addRunArtifact(exe_tests);

    const test_step = b.step("test", "Run tests");
    test_step.dependOn(&run_mod_tests.step);
    test_step.dependOn(&run_exe_tests.step);
    const conformance_step = b.step("conformance", "Run HTO structured-language conformance fixtures");
    conformance_step.dependOn(&run_mod_tests.step);

    // These black-box checks exercise argument parsing, file I/O, the complete
    // frontend, graph rendering, and LLVM emission through the installed CLI.
    const cli_check = b.addRunArtifact(exe);
    cli_check.addArgs(&.{ "check", "examples/vector_addition.hto" });
    cli_check.expectStdOutEqual("checked examples/vector_addition.hto: 2 task(s), 3 buffer(s), 1 pipeline(s)\n");
    test_step.dependOn(&cli_check.step);

    const cli_inspect = b.addRunArtifact(exe);
    cli_inspect.addArgs(&.{ "inspect", "examples/vector_addition.hto" });
    cli_inspect.expectStdOutEqual(
        \\External buffers: a, b
        \\
        \\Task vec_add
        \\  inputs:  a, b
        \\  output:  output
        \\
        \\Task save
        \\  input:   output
        \\
        \\Dependency
        \\  vec_add --output--> save
        \\
    );
    test_step.dependOn(&cli_inspect.step);

    const cli_invalid = b.addRunArtifact(exe);
    cli_invalid.expectExitCode(2);
    cli_invalid.expectStdErrEqual("hto: invalid command or arguments; run `hto --help` for usage (InvalidArguments)\n");
    test_step.dependOn(&cli_invalid.step);

    const cli_missing_file = b.addRunArtifact(exe);
    cli_missing_file.addArgs(&.{ "check", "examples/does-not-exist.hto" });
    cli_missing_file.expectExitCode(3);
    cli_missing_file.expectStdErrEqual("hto: source file was not found (FileNotFound)\n");
    test_step.dependOn(&cli_missing_file.step);

    const cli_rectangular = b.addRunArtifact(exe);
    cli_rectangular.addArgs(&.{
        "run",
        "examples/rectangular_matrix_multiplication.hto",
        "--dim=m=2",
        "--dim=k=3",
        "--dim=n=4",
        "a=1,2,3,4,5,6",
        "b=1,2,3,4,5,6,7,8,9,10,11,12",
    });
    cli_rectangular.expectStdOutEqual("Result output: [38, 44, 50, 56, 83, 98, 113, 128]\n");
    test_step.dependOn(&cli_rectangular.step);

    const cli_blur = b.addRunArtifact(exe);
    cli_blur.addArgs(&.{
        "run",                      "examples/image_blur.hto", "--dim=height=3", "--dim=width=3",
        "pixels=1,2,3,4,5,6,7,8,9",
    });
    cli_blur.expectStdOutEqual("Result output: [2.3333333, 3, 3.6666667, 4.3333335, 5, 5.6666665, 6.3333335, 7, 7.6666665]\n");
    test_step.dependOn(&cli_blur.step);

    const practical_examples = [_]struct { path: []const u8, summary: []const u8 }{
        .{ .path = "examples/saxpy_pipeline.hto", .summary = "checked examples/saxpy_pipeline.hto: 3 task(s), 5 buffer(s), 1 pipeline(s)\n" },
        .{ .path = "examples/reduction_sum.hto", .summary = "checked examples/reduction_sum.hto: 2 task(s), 2 buffer(s), 1 pipeline(s)\n" },
        .{ .path = "examples/image_enhancement.hto", .summary = "checked examples/image_enhancement.hto: 4 task(s), 7 buffer(s), 1 pipeline(s)\n" },
        .{ .path = "examples/image_energy.hto", .summary = "checked examples/image_energy.hto: 3 task(s), 3 buffer(s), 1 pipeline(s)\n" },
        .{ .path = "examples/image_blur.hto", .summary = "checked examples/image_blur.hto: 2 task(s), 2 buffer(s), 1 pipeline(s)\n" },
        .{ .path = "examples/gallery/signal_energy.hto", .summary = "checked examples/gallery/signal_energy.hto: 3 task(s), 3 buffer(s), 1 pipeline(s)\n" },
        .{ .path = "examples/gallery/portfolio_value.hto", .summary = "checked examples/gallery/portfolio_value.hto: 3 task(s), 4 buffer(s), 1 pipeline(s)\n" },
        .{ .path = "examples/gallery/particle_update.hto", .summary = "checked examples/gallery/particle_update.hto: 3 task(s), 5 buffer(s), 1 pipeline(s)\n" },
        .{ .path = "examples/gallery/dense_layer.hto", .summary = "checked examples/gallery/dense_layer.hto: 3 task(s), 5 buffer(s), 1 pipeline(s)\n" },
        .{ .path = "examples/gallery/field_relaxation.hto", .summary = "checked examples/gallery/field_relaxation.hto: 4 task(s), 4 buffer(s), 1 pipeline(s)\n" },
        .{ .path = "examples/gallery/fork_join.hto", .summary = "checked examples/gallery/fork_join.hto: 5 task(s), 5 buffer(s), 1 pipeline(s)\n" },
        .{ .path = "examples/gallery/event_driven_release.hto", .summary = "checked examples/gallery/event_driven_release.hto: 6 task(s), 6 buffer(s), 1 pipeline(s)\n" },
        .{ .path = "examples/gallery/bounded_workers.hto", .summary = "checked examples/gallery/bounded_workers.hto: 6 task(s), 6 buffer(s), 1 pipeline(s)\n" },
        .{ .path = "examples/conformance/nested_functions.hto", .summary = "checked examples/conformance/nested_functions.hto: 2 task(s), 4 buffer(s), 1 pipeline(s)\n" },
        .{ .path = "examples/conformance/nested_loops.hto", .summary = "checked examples/conformance/nested_loops.hto: 2 task(s), 2 buffer(s), 1 pipeline(s)\n" },
        .{ .path = "examples/conformance/branching.hto", .summary = "checked examples/conformance/branching.hto: 2 task(s), 2 buffer(s), 1 pipeline(s)\n" },
        .{ .path = "examples/structured_wide_scalars.hto", .summary = "checked examples/structured_wide_scalars.hto: 2 task(s), 3 buffer(s), 1 pipeline(s)\n" },
        .{ .path = "examples/structured_i64.hto", .summary = "checked examples/structured_i64.hto: 2 task(s), 3 buffer(s), 1 pipeline(s)\n" },
    };
    for (practical_examples) |example| {
        const check = b.addRunArtifact(exe);
        check.addArgs(&.{ "check", example.path });
        check.expectStdOutEqual(example.summary);
        test_step.dependOn(&check.step);
    }

    // Structured-language execution checks validate observable semantics, not
    // merely acceptance by the frontend.
    const structured_cases = [_]struct {
        args: []const []const u8,
        expected: []const u8,
    }{
        .{
            .args = &.{ "run", "examples/conformance/nested_functions.hto", "input=-2,3,-4", "scale=2", "bias=1" },
            .expected = "Result output: [0, 7, 0]\n",
        },
        .{
            .args = &.{ "run", "examples/conformance/nested_loops.hto", "input=1,2,-3" },
            .expected = "Result output: [4, 8, -12]\n",
        },
        .{
            .args = &.{ "run", "examples/conformance/branching.hto", "input=-9,0,12" },
            .expected = "Result output: [-1, 0, 1]\n",
        },
        .{
            .args = &.{ "run", "examples/structured_wide_scalars.hto", "samples=1.5,-2,4", "offset=0.5" },
            .expected = "Result output: [2.75, 4.5, 16.5]\n",
        },
        .{
            .args = &.{ "run", "examples/structured_i64.hto", "input=3000000000,-4,7", "scale=2" },
            .expected = "Result output: [6000000000, -8, 14]\n",
        },
    };
    for (structured_cases) |case| {
        const run_case = b.addRunArtifact(exe);
        run_case.addArgs(case.args);
        run_case.expectStdOutEqual(case.expected);
        test_step.dependOn(&run_case.step);
        conformance_step.dependOn(&run_case.step);
    }

    const invalid_cases = [_][]const u8{
        "examples/conformance/invalid_missing_assignment.hto",
        "examples/conformance/invalid_unknown_function.hto",
        "examples/conformance/invalid_function_return.hto",
        "examples/conformance/invalid_gpu_structure.hto",
    };
    for (invalid_cases) |path| {
        const reject_case = b.addRunArtifact(exe);
        reject_case.addArgs(&.{ "check", path });
        reject_case.expectExitCode(4);
        test_step.dependOn(&reject_case.step);
        conformance_step.dependOn(&reject_case.step);
    }
}

fn configureLlvm(b: *std.Build, module: *std.Build.Module, prefix: []const u8) void {
    module.addIncludePath(.{ .cwd_relative = b.fmt("{s}/include", .{prefix}) });
    module.addLibraryPath(.{ .cwd_relative = b.fmt("{s}/lib", .{prefix}) });
    module.linkSystemLibrary("LLVM-21", .{});
}

fn configureMetal(b: *std.Build, module: *std.Build.Module) void {
    module.addCSourceFile(.{
        .file = b.path("src/runtime/metal_bridge.m"),
        .flags = &.{"-fobjc-arc"},
    });
    module.linkFramework("Foundation", .{});
    module.linkFramework("Metal", .{});
}

/// Keeps the compiler, LLVM backend, scheduler, and benchmark statistics
/// buildable on non-Apple CI hosts. Metal entry points remain present at link
/// time, but report that no Metal device is available.
fn configureMetalStub(b: *std.Build, module: *std.Build.Module) void {
    module.addCSourceFile(.{
        .file = b.path("src/runtime/metal_stub.c"),
        .flags = &.{},
    });
}
