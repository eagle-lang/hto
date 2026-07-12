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
