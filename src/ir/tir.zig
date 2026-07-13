const std = @import("std");
const Ast = @import("../ast/ast.zig");

pub const TaskId = u32;
pub const BufferId = u32;
const unbound_buffer = std.math.maxInt(BufferId);

pub const OperationKind = enum { map, reduce, matmul, fused_map };
pub const Opcode = enum { identity, square, add, multiply, sum, matmul, fused };

pub const FusedValueSource = union(enum) {
    input: u32,
    step: u32,
};

pub const FusedMapStep = struct {
    opcode: Opcode,
    sources: []const FusedValueSource,
};

pub const FusedMap = struct {
    steps: []const FusedMapStep,
};

pub const MatmulShape = struct {
    rows: Ast.Dimension,
    inner: Ast.Dimension,
    columns: Ast.Dimension,
};

pub const OperationIR = struct {
    kind: OperationKind,
    opcode: Opcode,
    inputs: []BufferId,
    output: BufferId,
    matmul_shape: ?MatmulShape = null,
    fused_map: ?FusedMap = null,
};

pub const CostFeatures = struct {
    element_count: ?u64 = null,
    estimated_operations: ?u64 = null,
    bytes_read: ?u64 = null,
    bytes_written: ?u64 = null,
};

pub const TaskIR = struct {
    id: TaskId,
    name: []const u8,
    placement: Ast.Placement,
    inputs: []BufferId,
    output: ?BufferId,
    operations: []OperationIR,
    cost: CostFeatures = .{},
};

/// A buffer is an explicit data-flow value. A null producer marks an external
/// pipeline input; an empty consumer list marks a pipeline result.
pub const BufferIR = struct {
    id: BufferId,
    name: []const u8,
    type_expr: Ast.TypeExpression,
    shape: Ast.Shape,
    producer: ?TaskId,
    consumers: []TaskId,
};

pub const Dependency = struct {
    predecessor: TaskId,
    successor: TaskId,
    buffer: BufferId,
};

pub const PipelineIR = struct {
    name: []const u8,
    tasks: []const TaskId,
    dependencies: []const Dependency,
};

/// Graph IR is the scheduler-facing contract. Dependency edges carry buffers,
/// allowing a later cost model to charge for CPU/GPU device transitions.
pub const ProgramIR = struct {
    tasks: []TaskIR,
    buffers: []BufferIR,
    pipelines: []PipelineIR,

    pub fn taskById(self: ProgramIR, id: TaskId) TaskIR {
        return self.tasks[@intCast(id)];
    }

    pub fn bufferById(self: ProgramIR, id: BufferId) BufferIR {
        return self.buffers[@intCast(id)];
    }
};

pub const LowerError = error{
    DuplicateTask,
    DuplicatePipeline,
    UndefinedTask,
    RepeatedPipelineTask,
    MissingProducerOutput,
    MissingConsumerInput,
    MultipleIncomingEdges,
    InvalidOperation,
    TooManyTasks,
    TooManyBuffers,
    OutOfMemory,
};

pub const Builder = struct {
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator) Builder {
        return .{ .allocator = allocator };
    }

    /// Semantic analysis must run before this method. The defensive errors here
    /// protect embedders that call Graph IR lowering directly.
    pub fn lowerProgram(self: *Builder, program: Ast.Program) LowerError!ProgramIR {
        var tasks = try std.ArrayList(TaskIR).initCapacity(self.allocator, 0);
        var buffers = try std.ArrayList(BufferIR).initCapacity(self.allocator, 0);
        var pipelines = try std.ArrayList(PipelineIR).initCapacity(self.allocator, 0);
        var task_ids = std.StringHashMap(TaskId).init(self.allocator);
        defer task_ids.deinit();
        var pipeline_names = std.StringHashMap(void).init(self.allocator);
        defer pipeline_names.deinit();
        var task_declarations = try std.ArrayList(*const Ast.TaskDeclaration).initCapacity(self.allocator, 0);

        for (program.declarations) |*declaration| switch (declaration.*) {
            .task => |*task| {
                if (task_ids.contains(task.name)) return LowerError.DuplicateTask;
                if (tasks.items.len >= std.math.maxInt(TaskId)) return LowerError.TooManyTasks;
                const id: TaskId = @intCast(tasks.items.len);
                try task_ids.put(task.name, id);

                const inputs = try self.allocator.alloc(BufferId, task.params.len);
                @memset(inputs, unbound_buffer);
                const output = if (task.output) |named_output|
                    try self.addBuffer(&buffers, named_output.name, named_output.type_expr, named_output.shape, id)
                else
                    null;

                try tasks.append(self.allocator, .{
                    .id = id,
                    .name = task.name,
                    .placement = task.placement,
                    .inputs = inputs,
                    .output = output,
                    .operations = &.{},
                });
                try task_declarations.append(self.allocator, task);
            },
            .pipeline => {},
        };

        for (program.declarations) |declaration| switch (declaration) {
            .task => {},
            .pipeline => |pipeline| {
                if (pipeline_names.contains(pipeline.name)) return LowerError.DuplicatePipeline;
                try pipeline_names.put(pipeline.name, {});
                try pipelines.append(
                    self.allocator,
                    try self.lowerPipeline(pipeline, &task_ids, tasks.items),
                );
            },
        };

        // Parameters that were not supplied by a predecessor are external
        // inputs. This also supports extra inputs on the first task of a chain.
        for (tasks.items, task_declarations.items) |*task_ir, task| {
            for (task_ir.inputs, task.params) |*input, param| {
                if (input.* == unbound_buffer) {
                    input.* = try self.addBuffer(&buffers, param.name, param.type_expr, param.shape, null);
                }
            }
            task_ir.operations = try self.lowerOperations(task.*, task_ir.*);
        }

        try self.attachConsumers(tasks.items, buffers.items);

        return .{
            .tasks = try tasks.toOwnedSlice(self.allocator),
            .buffers = try buffers.toOwnedSlice(self.allocator),
            .pipelines = try pipelines.toOwnedSlice(self.allocator),
        };
    }

    fn addBuffer(
        self: *Builder,
        buffers: *std.ArrayList(BufferIR),
        name: []const u8,
        type_expr: Ast.TypeExpression,
        shape: Ast.Shape,
        producer: ?TaskId,
    ) LowerError!BufferId {
        if (buffers.items.len >= std.math.maxInt(BufferId)) return LowerError.TooManyBuffers;
        const id: BufferId = @intCast(buffers.items.len);
        try buffers.append(self.allocator, .{
            .id = id,
            .name = name,
            .type_expr = type_expr,
            .shape = shape,
            .producer = producer,
            .consumers = &.{},
        });
        return id;
    }

    fn lowerPipeline(
        self: *Builder,
        pipeline: Ast.PipelineDeclaration,
        task_ids: *const std.StringHashMap(TaskId),
        tasks: []TaskIR,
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
            const buffer = tasks[@intCast(predecessor)].output orelse return LowerError.MissingProducerOutput;
            const successor_inputs = tasks[@intCast(successor)].inputs;
            if (successor_inputs.len == 0) return LowerError.MissingConsumerInput;
            if (successor_inputs[0] != unbound_buffer) return LowerError.MultipleIncomingEdges;
            successor_inputs[0] = buffer;
            try dependencies.append(self.allocator, .{
                .predecessor = predecessor,
                .successor = successor,
                .buffer = buffer,
            });
        }

        return .{
            .name = pipeline.name,
            .tasks = try ids.toOwnedSlice(self.allocator),
            .dependencies = try dependencies.toOwnedSlice(self.allocator),
        };
    }

    fn lowerOperations(self: *Builder, task: Ast.TaskDeclaration, task_ir: TaskIR) LowerError![]OperationIR {
        var operations = try std.ArrayList(OperationIR).initCapacity(self.allocator, task.operations.len);
        for (task.operations) |operation| {
            const data_operation, const kind: OperationKind = switch (operation) {
                .map => |map| .{ map, .map },
                .reduce => |reduce| .{ reduce, .reduce },
                .matmul => |matmul| .{ matmul, .matmul },
            };
            var inputs = try std.ArrayList(BufferId).initCapacity(self.allocator, data_operation.inputs.len);
            for (data_operation.inputs) |input| {
                const index = parameterIndex(task.params, input.name) orelse return LowerError.InvalidOperation;
                try inputs.append(self.allocator, task_ir.inputs[index]);
            }
            try operations.append(self.allocator, .{
                .kind = kind,
                .opcode = parseOpcode(data_operation.operator.name) orelse return LowerError.InvalidOperation,
                .inputs = try inputs.toOwnedSlice(self.allocator),
                .output = task_ir.output orelse return LowerError.InvalidOperation,
                .matmul_shape = if (kind == .matmul) try matmulShape(task, data_operation) else null,
            });
        }
        return operations.toOwnedSlice(self.allocator);
    }

    fn attachConsumers(self: *Builder, tasks: []const TaskIR, buffers: []BufferIR) LowerError!void {
        var lists = try std.ArrayList(std.ArrayList(TaskId)).initCapacity(self.allocator, buffers.len);
        for (buffers) |_| try lists.append(self.allocator, try std.ArrayList(TaskId).initCapacity(self.allocator, 0));

        for (tasks) |task| {
            for (task.inputs) |buffer| try lists.items[@intCast(buffer)].append(self.allocator, task.id);
        }
        for (buffers, lists.items) |*buffer, *consumers| {
            buffer.consumers = try consumers.toOwnedSlice(self.allocator);
        }
    }
};

fn parameterIndex(params: []const Ast.Parameter, name: []const u8) ?usize {
    for (params, 0..) |param, index| {
        if (std.mem.eql(u8, param.name, name)) return index;
    }
    return null;
}

fn matmulShape(task: Ast.TaskDeclaration, operation: Ast.DataParallelOperation) LowerError!MatmulShape {
    if (operation.inputs.len != 2) return LowerError.InvalidOperation;
    const left_index = parameterIndex(task.params, operation.inputs[0].name) orelse return LowerError.InvalidOperation;
    const right_index = parameterIndex(task.params, operation.inputs[1].name) orelse return LowerError.InvalidOperation;
    const left = switch (task.params[left_index].shape) {
        .matrix => |shape| shape,
        else => return LowerError.InvalidOperation,
    };
    const right = switch (task.params[right_index].shape) {
        .matrix => |shape| shape,
        else => return LowerError.InvalidOperation,
    };
    const output = switch ((task.output orelse return LowerError.InvalidOperation).shape) {
        .matrix => |shape| shape,
        else => return LowerError.InvalidOperation,
    };
    if (!dimensionEql(left.columns, right.rows) or
        !dimensionEql(left.rows, output.rows) or
        !dimensionEql(right.columns, output.columns)) return LowerError.InvalidOperation;
    return .{ .rows = left.rows, .inner = left.columns, .columns = right.columns };
}

fn dimensionEql(left: Ast.Dimension, right: Ast.Dimension) bool {
    return switch (left) {
        .constant => |value| switch (right) {
            .constant => |other| value == other,
            else => false,
        },
        .symbolic => |value| switch (right) {
            .symbolic => |other| std.mem.eql(u8, value, other),
            else => false,
        },
    };
}

fn parseOpcode(name: []const u8) ?Opcode {
    inline for (std.meta.tags(Opcode)) |opcode| {
        if (std.mem.eql(u8, name, @tagName(opcode))) return opcode;
    }
    return null;
}

const testing = std.testing;

fn parseForTest(allocator: std.mem.Allocator, source: []const u8) !Ast.Program {
    const Lexer = @import("../lexer/lexer.zig").Lexer;
    const Parser = @import("../parser/parser.zig").Parser;
    const lexer = try Lexer.init(allocator, source);
    const parser = try Parser.init(allocator, lexer);
    return parser.parse();
}

test "Graph IR carries buffers across dependency edges" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const program = try parseForTest(
        allocator,
        "task load() -> data: array<f32> @cpu {} " ++
            "task square(x: array<f32>) -> out: array<f32> @gpu { map square(x) -> out; } " ++
            "task save(x: array<f32>) @cpu {} pipeline p { load -> square -> save }",
    );
    var builder = Builder.init(allocator);
    const ir = try builder.lowerProgram(program);

    try testing.expectEqual(@as(usize, 3), ir.tasks.len);
    try testing.expectEqual(@as(usize, 2), ir.buffers.len);
    try testing.expectEqual(@as(usize, 2), ir.pipelines[0].dependencies.len);
    const first_edge = ir.pipelines[0].dependencies[0];
    try testing.expectEqual(ir.tasks[0].output.?, first_edge.buffer);
    try testing.expectEqual(first_edge.buffer, ir.tasks[1].inputs[0]);
    try testing.expectEqual(@as(usize, 1), ir.bufferById(first_edge.buffer).consumers.len);
}

test "Graph IR creates external buffers for unbound parameters" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const program = try parseForTest(
        allocator,
        "task add(a: array<f32>, b: array<f32>) -> out: array<f32> { map add(a, b) -> out; }",
    );
    var builder = Builder.init(allocator);
    const ir = try builder.lowerProgram(program);
    try testing.expectEqual(@as(usize, 3), ir.buffers.len);
    try testing.expect(ir.bufferById(ir.tasks[0].inputs[0]).producer == null);
    try testing.expect(ir.bufferById(ir.tasks[0].inputs[1]).producer == null);
}

test "Graph IR preserves matrix multiplication dimensions" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const program = try parseForTest(
        allocator,
        "task multiply(a: matrix<f32>[2,3], b: matrix<f32>[3,4]) -> out: matrix<f32>[2,4] { matmul(a,b) -> out; }",
    );
    var builder = Builder.init(allocator);
    const ir = try builder.lowerProgram(program);
    const operation = ir.tasks[0].operations[0];
    try testing.expectEqual(OperationKind.matmul, operation.kind);
    try testing.expectEqual(Opcode.matmul, operation.opcode);
    try testing.expectEqual(@as(u64, 2), operation.matmul_shape.?.rows.constant);
    try testing.expectEqual(@as(u64, 3), operation.matmul_shape.?.inner.constant);
    try testing.expectEqual(@as(u64, 4), operation.matmul_shape.?.columns.constant);
}
