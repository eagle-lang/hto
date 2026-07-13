const std = @import("std");
const KernelIR = @import("../ir/kernel.zig");
const Llvm = @import("../backend/llvm.zig");
const build_options = @import("build_options");

const log = std.log.scoped(.artifact_builder);

pub const Result = struct {
    directory: []const u8,
    unoptimized_ir: []const u8,
    optimized_ir: []const u8,
    object: []const u8,
    library: []const u8,
    manifest: []const u8,
};

pub const Error = error{ LinkFailed, InvalidProgramName };

pub const Options = struct {
    fusion_enabled: bool = false,
    original_task_count: usize = 0,
    executable_task_count: usize = 0,
    original_buffer_count: usize = 0,
    executable_buffer_count: usize = 0,
};

/// Produces inspectable AOT artifacts. Rebuilding the same source path replaces
/// files in its program directory, preventing stale objects from being mixed
/// with newly generated IR.
pub fn build(
    allocator: std.mem.Allocator,
    io: std.Io,
    source_path: []const u8,
    source: []const u8,
    kernels: KernelIR.Program,
) !Result {
    return buildWithOptions(allocator, io, source_path, source, kernels, .{});
}

pub fn buildWithOptions(
    allocator: std.mem.Allocator,
    io: std.Io,
    source_path: []const u8,
    source: []const u8,
    kernels: KernelIR.Program,
    options: Options,
) !Result {
    const base_name = try sanitizeName(allocator, std.fs.path.stem(source_path));
    const program_name = if (options.fusion_enabled)
        try std.fmt.allocPrint(allocator, "{s}-fused", .{base_name})
    else
        base_name;
    const directory = try std.fs.path.join(allocator, &.{ "build", program_name });
    try std.Io.Dir.cwd().createDirPath(io, directory);

    const unoptimized_path = try std.fs.path.join(allocator, &.{ directory, "unoptimized.ll" });
    const optimized_path = try std.fs.path.join(allocator, &.{ directory, "optimized.ll" });
    const object_path = try std.fs.path.join(allocator, &.{ directory, "kernels.o" });
    const library_name = try std.fmt.allocPrint(allocator, "lib{s}.dylib", .{program_name});
    const library_path = try std.fs.path.join(allocator, &.{ directory, library_name });
    const manifest_path = try std.fs.path.join(allocator, &.{ directory, "manifest.json" });

    var backend = try Llvm.Backend.init(allocator, source_path);
    defer backend.deinit();
    try backend.emit(kernels);
    const unoptimized = try backend.toString(allocator);
    try writeFile(io, unoptimized_path, unoptimized);

    try backend.optimize();
    const optimized = try backend.toString(allocator);
    try writeFile(io, optimized_path, optimized);
    try backend.emitObject(object_path);
    try linkLibrary(allocator, io, object_path, library_path);

    const metadata = try backend.targetMetadata(allocator);
    const source_hash = sha256(source);
    const unoptimized_hash = sha256(unoptimized);
    const optimized_hash = sha256(optimized);
    const object_hash = try hashFile(allocator, io, object_path);
    const library_hash = try hashFile(allocator, io, library_path);
    const git = gitMetadata(allocator, io);

    const manifest_value = .{
        .format_version = 1,
        .program = program_name,
        .source = .{
            .path = source_path,
            .sha256 = source_hash[0..],
        },
        .compiler = .{
            .git_commit = git.commit,
            .working_tree_dirty = git.dirty,
        },
        .optimizations = .{
            .elementwise_fusion = options.fusion_enabled,
            .original_task_count = options.original_task_count,
            .executable_task_count = options.executable_task_count,
            .eliminated_tasks = if (options.original_task_count >= options.executable_task_count)
                options.original_task_count - options.executable_task_count
            else
                0,
            .eliminated_intermediate_buffers = if (options.original_buffer_count >= options.executable_buffer_count)
                options.original_buffer_count - options.executable_buffer_count
            else
                0,
        },
        .llvm = .{
            .version = .{
                .major = metadata.llvm_major,
                .minor = metadata.llvm_minor,
                .patch = metadata.llvm_patch,
            },
            .prefix = build_options.llvm_prefix,
            .target_triple = metadata.triple,
            .cpu = metadata.cpu,
            .features = metadata.features,
            .optimization_pipeline = "default<O3>",
            .floating_point_policy = "strict",
            .sum_accumulator = "f64 with f32 result",
        },
        .artifacts = .{
            .unoptimized_llvm_ir = .{ .path = "unoptimized.ll", .sha256 = unoptimized_hash[0..] },
            .optimized_llvm_ir = .{ .path = "optimized.ll", .sha256 = optimized_hash[0..] },
            .object = .{ .path = "kernels.o", .sha256 = object_hash[0..] },
            .dynamic_library = .{ .path = library_name, .sha256 = library_hash[0..] },
        },
    };
    var manifest_buffer: std.Io.Writer.Allocating = .init(allocator);
    try manifest_buffer.writer.print("{f}\n", .{std.json.fmt(manifest_value, .{ .whitespace = .indent_2 })});
    const manifest = manifest_buffer.written();
    try writeFile(io, manifest_path, manifest);

    return .{
        .directory = directory,
        .unoptimized_ir = unoptimized_path,
        .optimized_ir = optimized_path,
        .object = object_path,
        .library = library_path,
        .manifest = manifest_path,
    };
}

fn linkLibrary(
    allocator: std.mem.Allocator,
    io: std.Io,
    object_path: []const u8,
    library_path: []const u8,
) !void {
    const clang = try std.fs.path.join(allocator, &.{ build_options.llvm_prefix, "bin", "clang" });
    const result = try std.process.run(allocator, io, .{
        .argv = &.{ clang, "-dynamiclib", object_path, "-o", library_path },
        .stdout_limit = .limited(1024 * 1024),
        .stderr_limit = .limited(1024 * 1024),
    });
    switch (result.term) {
        .exited => |code| if (code == 0) return,
        else => {},
    }
    log.err("LLVM Clang failed to link {s}: {s}", .{ library_path, result.stderr });
    return Error.LinkFailed;
}

fn writeFile(io: std.Io, path: []const u8, contents: []const u8) !void {
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = contents });
}

fn hashFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ![64]u8 {
    const contents = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
    return sha256(contents);
}

fn sha256(contents: []const u8) [64]u8 {
    var digest: [std.crypto.hash.sha2.Sha256.digest_length]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(contents, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

fn sanitizeName(allocator: std.mem.Allocator, raw: []const u8) ![]u8 {
    if (raw.len == 0) return Error.InvalidProgramName;
    const name = try allocator.dupe(u8, raw);
    for (name) |*character| {
        if (!std.ascii.isAlphanumeric(character.*) and character.* != '_' and character.* != '-')
            character.* = '_';
    }
    return name;
}

const GitMetadata = struct { commit: []const u8, dirty: bool };

fn gitMetadata(allocator: std.mem.Allocator, io: std.Io) GitMetadata {
    const revision = std.process.run(allocator, io, .{
        .argv = &.{ "git", "rev-parse", "HEAD" },
        .stdout_limit = .limited(4096),
        .stderr_limit = .limited(4096),
    }) catch return .{ .commit = "unknown", .dirty = true };
    const status = std.process.run(allocator, io, .{
        .argv = &.{ "git", "status", "--porcelain" },
        .stdout_limit = .limited(1024 * 1024),
        .stderr_limit = .limited(4096),
    }) catch return .{ .commit = "unknown", .dirty = true };
    const commit = std.mem.trim(u8, revision.stdout, " \t\r\n");
    return .{ .commit = if (commit.len == 0) "unknown" else commit, .dirty = status.stdout.len != 0 };
}

const testing = std.testing;

test "artifact program names are safe path components" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    try testing.expectEqualStrings("vector_addition", try sanitizeName(arena.allocator(), "vector addition"));
}
