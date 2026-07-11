const std = @import("std");
const Ast = @import("../ast/ast.zig");

/// Stable numeric identifiers keep scheduling data compact and avoid repeated
/// string comparisons after semantic lowering.
pub const TaskId = u32;

pub const TaskIR = struct {
    id: TaskId,
    name: []const u8,
    placement: Ast.Placement,
    operation_count: usize,
};

pub const Dependency = struct {
    predecessor: TaskId,
    successor: TaskId,
};

pub const PipelineIR = struct {
    name: []const u8,
    tasks: []TaskId,
    dependencies: []Dependency,
};

/// Graph IR is the contract between the language frontend and schedulers.
/// Backends must consume a later scheduled plan rather than making placement
/// decisions themselves.
pub const ProgramIR = struct {
    tasks: []TaskIR,
    pipelines: []PipelineIR,

    pub fn taskById(self: ProgramIR, id: TaskId) TaskIR {
        return self.tasks[@intCast(id)];
    }
};

pub const LowerError = error{
    DuplicateTask,
    DuplicatePipeline,
    UndefinedTask,
    RepeatedPipelineTask,
    TooManyTasks,
    OutOfMemory,
};

pub const Builder = struct {
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator) Builder {
        return .{ .allocator = allocator };
    }

    pub fn lowerProgram(self: *Builder, program: Ast.Program) LowerError!ProgramIR {
        var tasks = try std.ArrayList(TaskIR).initCapacity(self.allocator, 0);
        var pipelines = try std.ArrayList(PipelineIR).initCapacity(self.allocator, 0);
        var task_ids = std.StringHashMap(TaskId).init(self.allocator);
        defer task_ids.deinit();
        var pipeline_names = std.StringHashMap(void).init(self.allocator);
        defer pipeline_names.deinit();

        // Register every task first. Pipelines may legally appear before their
        // task declarations in source code.
        for (program.declarations) |declaration| switch (declaration) {
            .task => |task| {
                if (task_ids.contains(task.name)) return LowerError.DuplicateTask;
                if (tasks.items.len > std.math.maxInt(TaskId)) return LowerError.TooManyTasks;
                const id: TaskId = @intCast(tasks.items.len);
                try task_ids.put(task.name, id);
                try tasks.append(self.allocator, .{
                    .id = id,
                    .name = task.name,
                    .placement = task.placement,
                    .operation_count = task.operations.len,
                });
            },
            .pipeline => {},
        };

        for (program.declarations) |declaration| switch (declaration) {
            .task => {},
            .pipeline => |pipeline| {
                if (pipeline_names.contains(pipeline.name)) return LowerError.DuplicatePipeline;
                try pipeline_names.put(pipeline.name, {});
                try pipelines.append(self.allocator, try self.lowerPipeline(pipeline, &task_ids));
            },
        };

        return .{
            .tasks = try tasks.toOwnedSlice(self.allocator),
            .pipelines = try pipelines.toOwnedSlice(self.allocator),
        };
    }

    fn lowerPipeline(
        self: *Builder,
        pipeline: Ast.PipelineDeclaration,
        task_ids: *const std.StringHashMap(TaskId),
    ) LowerError!PipelineIR {
        var ids = try std.ArrayList(TaskId).initCapacity(self.allocator, pipeline.steps.len);
        var dependencies = try std.ArrayList(Dependency).initCapacity(
            self.allocator,
            if (pipeline.steps.len == 0) 0 else pipeline.steps.len - 1,
        );
        var seen = std.AutoHashMap(TaskId, void).init(self.allocator);
        defer seen.deinit();

        for (pipeline.steps) |step| {
            const id = task_ids.get(step.name) orelse return LowerError.UndefinedTask;
            if (seen.contains(id)) return LowerError.RepeatedPipelineTask;
            try seen.put(id, {});
            try ids.append(self.allocator, id);
        }

        for (ids.items[0 .. ids.items.len - 1], ids.items[1..]) |predecessor, successor| {
            try dependencies.append(self.allocator, .{ .predecessor = predecessor, .successor = successor });
        }

        return .{
            .name = pipeline.name,
            .tasks = try ids.toOwnedSlice(self.allocator),
            .dependencies = try dependencies.toOwnedSlice(self.allocator),
        };
    }
};

const testing = std.testing;

fn parseForTest(allocator: std.mem.Allocator, source: []const u8) !Ast.Program {
    const Lexer = @import("../lexer/lexer.zig").Lexer;
    const Parser = @import("../parser/parser.zig").Parser;
    const lexer = try Lexer.init(allocator, source);
    const parser = try Parser.init(allocator, lexer);
    return parser.parse();
}

test "Graph IR preserves pipeline dependencies" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const program = try parseForTest(
        allocator,
        "task load() @cpu {} task add() @gpu {} task save() @cpu {} " ++
            "pipeline p { load -> add -> save }",
    );
    var builder = Builder.init(allocator);
    const ir = try builder.lowerProgram(program);

    try testing.expectEqual(@as(usize, 3), ir.tasks.len);
    try testing.expectEqual(@as(usize, 1), ir.pipelines.len);
    try testing.expectEqual(@as(usize, 2), ir.pipelines[0].dependencies.len);
    try testing.expectEqual(@as(TaskId, 1), ir.pipelines[0].dependencies[0].successor);
}

test "Graph IR rejects an undefined pipeline task" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const program = try parseForTest(allocator, "task load() {} pipeline p { load -> missing }");
    var builder = Builder.init(allocator);
    try testing.expectError(LowerError.UndefinedTask, builder.lowerProgram(program));
}
