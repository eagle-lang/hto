const std = @import("std");
const GraphIR = @import("../ir/tir.zig");
const Ast = @import("../ast/ast.zig");

/// Runtime values supported by the first CPU correctness backend. Extending
/// this union alongside typed kernels is preferable to erasing values to bytes.
pub const Value = union(enum) {
    f32_array: []f32,
    f32_scalar: f32,
    i32_array: []i32,
    i32_scalar: i32,
    u32_array: []u32,
    u32_scalar: u32,
    i64_array: []i64,
    i64_scalar: i64,
    u64_array: []u64,
    u64_scalar: u64,
    f64_array: []f64,
    f64_scalar: f64,
};

const RuntimeScalar = union(enum) {
    boolean: bool,
    i32: i32,
    u32: u32,
    f32: f32,
    i64: i64,
    u64: u64,
    f64: f64,

    fn asBool(self: RuntimeScalar) ExecuteError!bool {
        return switch (self) {
            .boolean => |value| value,
            else => ExecuteError.InvalidStructuredKernel,
        };
    }

    fn asIndex(self: RuntimeScalar) ExecuteError!usize {
        return switch (self) {
            .i32 => |value| if (value >= 0) @intCast(value) else ExecuteError.IndexOutOfBounds,
            .u32 => |value| @intCast(value),
            .i64 => |value| if (value >= 0) std.math.cast(usize, value) orelse ExecuteError.IndexOutOfBounds else ExecuteError.IndexOutOfBounds,
            .u64 => |value| std.math.cast(usize, value) orelse ExecuteError.IndexOutOfBounds,
            else => ExecuteError.InvalidStructuredKernel,
        };
    }
};

const RuntimeBinding = union(enum) {
    scalar: RuntimeScalar,
    buffer: GraphIR.BufferId,
    dimension: usize,
};

const StructuredContext = struct {
    allocator: std.mem.Allocator,
    graph: GraphIR.ProgramIR,
    task: GraphIR.TaskIR,
    values: []?Value,
    bindings: std.StringHashMap(RuntimeBinding),

    fn init(allocator: std.mem.Allocator, graph: GraphIR.ProgramIR, task: GraphIR.TaskIR, values: []?Value) StructuredContext {
        return .{ .allocator = allocator, .graph = graph, .task = task, .values = values, .bindings = std.StringHashMap(RuntimeBinding).init(allocator) };
    }

    fn bindTaskInputs(self: *StructuredContext) ExecuteError!void {
        for (self.task.inputs, 0..) |buffer_id, index| {
            const name = if (index < self.task.input_names.len) self.task.input_names[index] else self.graph.bufferById(buffer_id).name;
            const value = self.values[@intCast(buffer_id)] orelse return ExecuteError.MissingValue;
            switch (value) {
                .f32_scalar => |scalar| try self.bindings.put(name, .{ .scalar = .{ .f32 = scalar } }),
                .i32_scalar => |scalar| try self.bindings.put(name, .{ .scalar = .{ .i32 = scalar } }),
                .u32_scalar => |scalar| try self.bindings.put(name, .{ .scalar = .{ .u32 = scalar } }),
                .i64_scalar => |scalar| try self.bindings.put(name, .{ .scalar = .{ .i64 = scalar } }),
                .u64_scalar => |scalar| try self.bindings.put(name, .{ .scalar = .{ .u64 = scalar } }),
                .f64_scalar => |scalar| try self.bindings.put(name, .{ .scalar = .{ .f64 = scalar } }),
                else => try self.bindings.put(name, .{ .buffer = buffer_id }),
            }
            try self.bindShape(self.graph.bufferById(buffer_id).shape, valueLength(value));
        }
    }

    fn bindShape(self: *StructuredContext, shape: Ast.Shape, element_count: usize) ExecuteError!void {
        switch (shape) {
            .array => |dimension| try self.bindDimension(dimension, element_count),
            .matrix => |matrix| {
                if (dimensionName(matrix.rows)) |row_name| if (dimensionName(matrix.columns)) |column_name| {
                    if (std.mem.eql(u8, row_name, column_name)) {
                        const side = exactSquareRoot(element_count) orelse return ExecuteError.UnresolvedShape;
                        try self.bindings.put(row_name, .{ .dimension = side });
                    }
                };
                const rows = try self.resolveDimensionOptional(matrix.rows);
                const columns = try self.resolveDimensionOptional(matrix.columns);
                if (rows) |resolved_rows| if (columns == null and element_count % resolved_rows == 0)
                    try self.bindDimension(matrix.columns, element_count / resolved_rows);
                if (columns) |resolved_columns| if (rows == null and element_count % resolved_columns == 0)
                    try self.bindDimension(matrix.rows, element_count / resolved_columns);
            },
            else => {},
        }
    }

    fn bindDimension(self: *StructuredContext, dimension: Ast.Dimension, value: usize) ExecuteError!void {
        switch (dimension) {
            .constant => |constant| if (constant != value) return ExecuteError.MismatchedLengths,
            .symbolic => |name| {
                if (self.bindings.get(name)) |existing| switch (existing) {
                    .dimension => |bound| if (bound != value) return ExecuteError.MismatchedLengths,
                    else => return ExecuteError.InvalidStructuredKernel,
                } else try self.bindings.put(name, .{ .dimension = value });
            },
        }
    }

    fn allocateOutput(self: *StructuredContext) ExecuteError!void {
        const output_id = self.task.output orelse return;
        const buffer = self.graph.bufferById(output_id);
        const element_count = try self.resolveShapeSize(buffer.shape);
        const scalar = containerScalar(buffer.type_expr) orelse return ExecuteError.UnsupportedType;
        self.values[@intCast(output_id)] = switch (scalar) {
            .f32 => if (buffer.shape == .scalar) .{ .f32_scalar = 0 } else .{ .f32_array = try self.allocator.alloc(f32, element_count) },
            .i32 => if (buffer.shape == .scalar) .{ .i32_scalar = 0 } else .{ .i32_array = try self.allocator.alloc(i32, element_count) },
            .u32 => if (buffer.shape == .scalar) .{ .u32_scalar = 0 } else .{ .u32_array = try self.allocator.alloc(u32, element_count) },
            .i64 => if (buffer.shape == .scalar) .{ .i64_scalar = 0 } else .{ .i64_array = try self.allocator.alloc(i64, element_count) },
            .u64 => if (buffer.shape == .scalar) .{ .u64_scalar = 0 } else .{ .u64_array = try self.allocator.alloc(u64, element_count) },
            .f64 => if (buffer.shape == .scalar) .{ .f64_scalar = 0 } else .{ .f64_array = try self.allocator.alloc(f64, element_count) },
            else => return ExecuteError.UnsupportedType,
        };
        try self.bindings.put(buffer.name, .{ .buffer = output_id });
    }

    fn resolveShapeSize(self: *StructuredContext, shape: Ast.Shape) ExecuteError!usize {
        return switch (shape) {
            .scalar => 1,
            .array => |dimension| try self.resolveDimension(dimension),
            .matrix => |matrix| std.math.mul(usize, try self.resolveDimension(matrix.rows), try self.resolveDimension(matrix.columns)) catch ExecuteError.UnresolvedShape,
            .dynamic_array, .dynamic_matrix => firstContainerLength(self.task, self.values) orelse ExecuteError.UnresolvedShape,
        };
    }

    fn resolveDimension(self: *StructuredContext, dimension: Ast.Dimension) ExecuteError!usize {
        return (try self.resolveDimensionOptional(dimension)) orelse ExecuteError.UnresolvedShape;
    }

    fn resolveDimensionOptional(self: *StructuredContext, dimension: Ast.Dimension) ExecuteError!?usize {
        return switch (dimension) {
            .constant => |value| @intCast(value),
            .symbolic => |name| if (self.bindings.get(name)) |binding| switch (binding) {
                .dimension => |value| value,
                else => ExecuteError.InvalidStructuredKernel,
            } else null,
        };
    }

    fn executeBlock(self: *StructuredContext, block: Ast.Block) ExecuteError!void {
        for (block.statements) |statement| try self.executeStatement(statement.*);
    }

    fn executeStatement(self: *StructuredContext, statement: Ast.Statement) ExecuteError!void {
        switch (statement) {
            .variable => |variable| try self.bindings.put(variable.name.name, .{ .scalar = try self.evaluate(variable.initializer.*) }),
            .assignment => |assignment| try self.assign(assignment.target.*, try self.evaluate(assignment.value.*)),
            .conditional => |conditional| {
                if (try (try self.evaluate(conditional.condition.*)).asBool()) try self.executeBlock(conditional.then_block) else if (conditional.else_block) |else_block| try self.executeBlock(else_block);
            },
            .loop => |loop| {
                const start = try (try self.evaluate(loop.start.*)).asIndex();
                const end = try (try self.evaluate(loop.end.*)).asIndex();
                var index = start;
                while (index < end) : (index += 1) {
                    try self.bindings.put(loop.index.name, .{ .scalar = .{ .u32 = @intCast(index) } });
                    try self.executeBlock(loop.body);
                }
                _ = self.bindings.remove(loop.index.name);
            },
            .return_value => |expression| if (expression) |value| {
                const output_id = self.task.output orelse return ExecuteError.InvalidStructuredKernel;
                try setScalarValue(&self.values[@intCast(output_id)].?, try self.evaluate(value.*));
            },
            .expression => |expression| _ = try self.evaluate(expression.*),
        }
    }

    fn assign(self: *StructuredContext, target: Ast.Expression, scalar: RuntimeScalar) ExecuteError!void {
        switch (target) {
            .name => |name| {
                if (self.bindings.getPtr(name.name)) |binding| switch (binding.*) {
                    .scalar => binding.* = .{ .scalar = scalar },
                    .buffer => |buffer_id| try setScalarValue(&self.values[@intCast(buffer_id)].?, scalar),
                    else => return ExecuteError.InvalidStructuredKernel,
                } else return ExecuteError.InvalidStructuredKernel;
            },
            .index => |index| {
                const buffer_id = try self.indexBuffer(index);
                const offset = try self.indexOffset(buffer_id, index.indices);
                try setArrayValue(&self.values[@intCast(buffer_id)].?, offset, scalar);
            },
            else => return ExecuteError.InvalidStructuredKernel,
        }
    }

    fn evaluate(self: *StructuredContext, expression: Ast.Expression) ExecuteError!RuntimeScalar {
        return switch (expression) {
            .integer => |literal| .{ .i32 = std.fmt.parseInt(i32, literal.value, 10) catch return ExecuteError.InvalidStructuredKernel },
            .floating => |literal| .{ .f32 = std.fmt.parseFloat(f32, literal.value) catch return ExecuteError.InvalidStructuredKernel },
            .boolean => |literal| .{ .boolean = literal.value },
            .name => |name| try self.readName(name.name),
            .index => |index| try self.readIndex(index),
            .unary => |unary| try evalUnary(unary.operator, try self.evaluate(unary.operand.*)),
            .binary => |binary| try evalBinary(try self.evaluate(binary.left.*), binary.operator, try self.evaluate(binary.right.*)),
            .call => |call| try self.evaluateCall(call),
        };
    }

    fn evaluateCall(self: *StructuredContext, call: Ast.CallExpression) ExecuteError!RuntimeScalar {
        var function: ?Ast.FunctionDeclaration = null;
        for (self.graph.functions) |candidate| if (std.mem.eql(u8, candidate.name, call.callee.name)) {
            function = candidate;
            break;
        };
        const declaration = function orelse return ExecuteError.InvalidStructuredKernel;
        if (declaration.params.len != call.arguments.len) return ExecuteError.InvalidStructuredKernel;
        var child = StructuredContext.init(self.allocator, self.graph, self.task, self.values);
        for (declaration.params, call.arguments) |parameter, argument| {
            const argument_value = try self.evaluate(argument.*);
            try child.bindings.put(parameter.name, .{ .scalar = argument_value });
        }
        return (try child.executeFunctionBlock(declaration.body)) orelse ExecuteError.InvalidStructuredKernel;
    }

    fn executeFunctionBlock(self: *StructuredContext, block: Ast.Block) ExecuteError!?RuntimeScalar {
        for (block.statements) |statement| switch (statement.*) {
            .variable => |variable| try self.bindings.put(variable.name.name, .{ .scalar = try self.evaluate(variable.initializer.*) }),
            .assignment => |assignment| try self.assign(assignment.target.*, try self.evaluate(assignment.value.*)),
            .conditional => |conditional| {
                const selected = if (try (try self.evaluate(conditional.condition.*)).asBool())
                    conditional.then_block
                else if (conditional.else_block) |alternative|
                    alternative
                else
                    continue;
                if (try self.executeFunctionBlock(selected)) |value| return value;
            },
            .loop => |loop| {
                if (loop.parallel) return ExecuteError.InvalidStructuredKernel;
                const start = try (try self.evaluate(loop.start.*)).asIndex();
                const end = try (try self.evaluate(loop.end.*)).asIndex();
                var index = start;
                while (index < end) : (index += 1) {
                    try self.bindings.put(loop.index.name, .{ .scalar = .{ .u32 = @intCast(index) } });
                    if (try self.executeFunctionBlock(loop.body)) |value| return value;
                }
                _ = self.bindings.remove(loop.index.name);
            },
            .return_value => |expression| return if (expression) |value| try self.evaluate(value.*) else ExecuteError.InvalidStructuredKernel,
            .expression => |expression| _ = try self.evaluate(expression.*),
        };
        return null;
    }

    fn readName(self: *StructuredContext, name: []const u8) ExecuteError!RuntimeScalar {
        const binding = self.bindings.get(name) orelse return ExecuteError.InvalidStructuredKernel;
        return switch (binding) {
            .scalar => |scalar| scalar,
            .dimension => |value| .{ .u32 = @intCast(value) },
            .buffer => |buffer_id| scalarFromValue(self.values[@intCast(buffer_id)] orelse return ExecuteError.MissingValue),
        };
    }

    fn readIndex(self: *StructuredContext, index: Ast.IndexExpression) ExecuteError!RuntimeScalar {
        const buffer_id = try self.indexBuffer(index);
        return arrayValueAt(self.values[@intCast(buffer_id)] orelse return ExecuteError.MissingValue, try self.indexOffset(buffer_id, index.indices));
    }

    fn indexBuffer(self: *StructuredContext, index: Ast.IndexExpression) ExecuteError!GraphIR.BufferId {
        const name = switch (index.base.*) {
            .name => |name| name.name,
            else => return ExecuteError.InvalidStructuredKernel,
        };
        return switch (self.bindings.get(name) orelse return ExecuteError.InvalidStructuredKernel) {
            .buffer => |id| id,
            else => ExecuteError.InvalidStructuredKernel,
        };
    }

    fn indexOffset(self: *StructuredContext, buffer_id: GraphIR.BufferId, indices: []const *Ast.Expression) ExecuteError!usize {
        const buffer = self.graph.bufferById(buffer_id);
        if (indices.len == 1) return (try self.evaluate(indices[0].*)).asIndex();
        if (indices.len == 2) {
            const row = try (try self.evaluate(indices[0].*)).asIndex();
            const column = try (try self.evaluate(indices[1].*)).asIndex();
            const shape = switch (buffer.shape) {
                .matrix => |shape| shape,
                else => return ExecuteError.InvalidStructuredKernel,
            };
            const columns = try self.resolveDimension(shape.columns);
            return std.math.add(usize, std.math.mul(usize, row, columns) catch return ExecuteError.IndexOutOfBounds, column) catch ExecuteError.IndexOutOfBounds;
        }
        return ExecuteError.InvalidStructuredKernel;
    }
};

pub const Input = struct {
    name: []const u8,
    value: Value,
};

pub const Result = struct {
    name: []const u8,
    value: Value,
};

pub const ExecuteError = error{
    ExpectedSinglePipeline,
    DuplicateInput,
    MissingInput,
    UnknownInput,
    InvalidInput,
    UnsupportedType,
    UnsupportedSourceTask,
    MissingValue,
    MismatchedLengths,
    UnresolvedShape,
    DivisionByZero,
    IndexOutOfBounds,
    InvalidStructuredKernel,
    OutOfMemory,
};

/// Executes a pipeline sequentially on the CPU regardless of placement hints.
/// This intentional behavior makes it the reference baseline for scheduler and
/// Metal correctness comparisons.
pub const Interpreter = struct {
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator) Interpreter {
        return .{ .allocator = allocator };
    }

    pub fn execute(self: *Interpreter, graph: GraphIR.ProgramIR, inputs: []const Input) ExecuteError!Result {
        if (graph.pipelines.len != 1) return ExecuteError.ExpectedSinglePipeline;
        const values = try self.allocator.alloc(?Value, graph.buffers.len);
        @memset(values, null);
        const bound = try self.allocator.alloc(bool, graph.buffers.len);
        @memset(bound, false);
        const required = try self.allocator.alloc(bool, graph.buffers.len);
        @memset(required, false);

        const pipeline = graph.pipelines[0];
        for (pipeline.tasks) |task_id| {
            for (graph.taskById(task_id).inputs) |buffer_id| required[@intCast(buffer_id)] = true;
        }

        for (inputs) |input| {
            var matched = false;
            for (graph.buffers) |buffer| {
                if (buffer.producer != null or !required[@intCast(buffer.id)] or
                    !std.mem.eql(u8, buffer.name, input.name)) continue;
                if (bound[@intCast(buffer.id)]) return ExecuteError.DuplicateInput;
                try ensureValueMatchesType(input.value, buffer.type_expr);
                values[@intCast(buffer.id)] = input.value;
                bound[@intCast(buffer.id)] = true;
                matched = true;
            }
            if (!matched) return ExecuteError.UnknownInput;
        }
        for (graph.buffers) |buffer| {
            if (buffer.producer == null and required[@intCast(buffer.id)] and
                !bound[@intCast(buffer.id)]) return ExecuteError.MissingInput;
        }

        for (pipeline.tasks) |task_id| {
            const task = graph.taskById(task_id);
            if (task.structured_body) |body| {
                try self.executeStructuredTask(graph, task, body, values);
                continue;
            }
            if (task.operations.len == 0) {
                if (task.output != null) return ExecuteError.UnsupportedSourceTask;
                continue;
            }
            for (task.operations) |operation| try self.executeOperation(operation, values);
        }

        const last_task = graph.taskById(pipeline.tasks[pipeline.tasks.len - 1]);
        const result_buffer = last_task.output orelse if (last_task.inputs.len != 0)
            last_task.inputs[0]
        else
            return ExecuteError.MissingValue;
        return .{
            .name = graph.bufferById(result_buffer).name,
            .value = values[@intCast(result_buffer)] orelse return ExecuteError.MissingValue,
        };
    }

    fn executeOperation(
        self: *Interpreter,
        operation: GraphIR.OperationIR,
        values: []?Value,
    ) ExecuteError!void {
        switch (operation.kind) {
            .structured => return ExecuteError.InvalidStructuredKernel,
            .map => {
                const first = values[@intCast(operation.inputs[0])] orelse return ExecuteError.MissingValue;
                values[@intCast(operation.output)] = switch (first) {
                    .f32_array => |array| .{ .f32_array = try self.mapF32(operation, values, array) },
                    .i32_array => |array| .{ .i32_array = try self.mapI32(operation, values, array) },
                    .u32_array => |array| .{ .u32_array = try self.mapU32(operation, values, array) },
                    else => return ExecuteError.UnsupportedType,
                };
            },
            .reduce => {
                if (operation.opcode != .sum) return ExecuteError.UnsupportedType;
                const input = values[@intCast(operation.inputs[0])] orelse return ExecuteError.MissingValue;
                values[@intCast(operation.output)] = switch (input) {
                    .f32_array => |array| .{ .f32_scalar = stableSum(array) },
                    .i32_array => |array| .{ .i32_scalar = sumI32(array) },
                    .u32_array => |array| .{ .u32_scalar = sumU32(array) },
                    else => return ExecuteError.UnsupportedType,
                };
            },
            .matmul => {
                const dimensions = try resolveMatmulDimensions(operation, values);
                const left = values[@intCast(operation.inputs[0])] orelse return ExecuteError.MissingValue;
                values[@intCast(operation.output)] = switch (left) {
                    .f32_array => .{ .f32_array = try self.matmulF32(operation, values, dimensions) },
                    .i32_array => .{ .i32_array = try self.matmulI32(operation, values, dimensions) },
                    .u32_array => .{ .u32_array = try self.matmulU32(operation, values, dimensions) },
                    else => return ExecuteError.UnsupportedType,
                };
            },
            .stencil => {
                const input = values[@intCast(operation.inputs[0])] orelse return ExecuteError.MissingValue;
                values[@intCast(operation.output)] = switch (input) {
                    .f32_array => |array| .{ .f32_array = try self.boxBlur3x3(operation, array) },
                    else => return ExecuteError.UnsupportedType,
                };
            },
            .fused_map => {
                const first = values[@intCast(operation.inputs[0])] orelse return ExecuteError.MissingValue;
                values[@intCast(operation.output)] = switch (first) {
                    .f32_array => |array| .{ .f32_array = try self.fusedMapF32(operation, values, array.len) },
                    .i32_array => |array| .{ .i32_array = try self.fusedMapI32(operation, values, array.len) },
                    .u32_array => |array| .{ .u32_array = try self.fusedMapU32(operation, values, array.len) },
                    else => return ExecuteError.UnsupportedType,
                };
            },
        }
    }

    /// Executes a user-authored kernel as the deterministic CPU oracle. A
    /// `parallel for` has ordinary sequential loop semantics here; LLVM and
    /// Metal may parallelize the same loop only after semantic race checks.
    fn executeStructuredTask(
        self: *Interpreter,
        graph: GraphIR.ProgramIR,
        task: GraphIR.TaskIR,
        body: Ast.Block,
        values: []?Value,
    ) ExecuteError!void {
        var context = StructuredContext.init(self.allocator, graph, task, values);
        try context.bindTaskInputs();
        try context.allocateOutput();
        try context.executeBlock(body);
    }

    fn fusedMapF32(self: *Interpreter, operation: GraphIR.OperationIR, values: []?Value, length: usize) ExecuteError![]f32 {
        const fused = operation.fused_map orelse return ExecuteError.UnsupportedType;
        const output = try self.allocator.alloc(f32, length);
        const step_values = try self.allocator.alloc(f32, fused.steps.len);
        for (0..length) |index| {
            for (fused.steps, 0..) |step, step_index| {
                const left = try fusedSourceF32(operation, values, step_values, step.sources[0], index, length);
                step_values[step_index] = switch (step.opcode) {
                    .identity => left,
                    .square => left * left,
                    .add => left + try fusedSourceF32(operation, values, step_values, step.sources[1], index, length),
                    .multiply => left * try fusedSourceF32(operation, values, step_values, step.sources[1], index, length),
                    else => return ExecuteError.UnsupportedType,
                };
            }
            output[index] = step_values[step_values.len - 1];
        }
        return output;
    }

    fn fusedMapI32(self: *Interpreter, operation: GraphIR.OperationIR, values: []?Value, length: usize) ExecuteError![]i32 {
        const fused = operation.fused_map orelse return ExecuteError.UnsupportedType;
        const output = try self.allocator.alloc(i32, length);
        const step_values = try self.allocator.alloc(i32, fused.steps.len);
        for (0..length) |index| {
            for (fused.steps, 0..) |step, step_index| {
                const left = try fusedSourceI32(operation, values, step_values, step.sources[0], index, length);
                step_values[step_index] = switch (step.opcode) {
                    .identity => left,
                    .square => left *% left,
                    .add => left +% try fusedSourceI32(operation, values, step_values, step.sources[1], index, length),
                    .multiply => left *% try fusedSourceI32(operation, values, step_values, step.sources[1], index, length),
                    else => return ExecuteError.UnsupportedType,
                };
            }
            output[index] = step_values[step_values.len - 1];
        }
        return output;
    }

    fn fusedMapU32(self: *Interpreter, operation: GraphIR.OperationIR, values: []?Value, length: usize) ExecuteError![]u32 {
        const fused = operation.fused_map orelse return ExecuteError.UnsupportedType;
        const output = try self.allocator.alloc(u32, length);
        const step_values = try self.allocator.alloc(u32, fused.steps.len);
        for (0..length) |index| {
            for (fused.steps, 0..) |step, step_index| {
                const left = try fusedSourceU32(operation, values, step_values, step.sources[0], index, length);
                step_values[step_index] = switch (step.opcode) {
                    .identity => left,
                    .square => left *% left,
                    .add => left +% try fusedSourceU32(operation, values, step_values, step.sources[1], index, length),
                    .multiply => left *% try fusedSourceU32(operation, values, step_values, step.sources[1], index, length),
                    else => return ExecuteError.UnsupportedType,
                };
            }
            output[index] = step_values[step_values.len - 1];
        }
        return output;
    }

    fn matmulF32(self: *Interpreter, operation: GraphIR.OperationIR, values: []?Value, dimensions: MatmulDimensions) ExecuteError![]f32 {
        const left = try requireF32Array(values, operation.inputs[0]);
        const right = try requireF32Array(values, operation.inputs[1]);
        const output = try self.allocator.alloc(f32, try dimensions.outputElementCount());
        for (0..dimensions.rows) |row| for (0..dimensions.columns) |column| {
            var total: f32 = 0;
            for (0..dimensions.inner) |inner|
                total += left[row * dimensions.inner + inner] * right[inner * dimensions.columns + column];
            output[row * dimensions.columns + column] = total;
        };
        return output;
    }

    fn matmulI32(self: *Interpreter, operation: GraphIR.OperationIR, values: []?Value, dimensions: MatmulDimensions) ExecuteError![]i32 {
        const left = try requireI32Array(values, operation.inputs[0]);
        const right = try requireI32Array(values, operation.inputs[1]);
        const output = try self.allocator.alloc(i32, try dimensions.outputElementCount());
        for (0..dimensions.rows) |row| for (0..dimensions.columns) |column| {
            var total: i32 = 0;
            for (0..dimensions.inner) |inner|
                total +%= left[row * dimensions.inner + inner] *% right[inner * dimensions.columns + column];
            output[row * dimensions.columns + column] = total;
        };
        return output;
    }

    fn matmulU32(self: *Interpreter, operation: GraphIR.OperationIR, values: []?Value, dimensions: MatmulDimensions) ExecuteError![]u32 {
        const left = try requireU32Array(values, operation.inputs[0]);
        const right = try requireU32Array(values, operation.inputs[1]);
        const output = try self.allocator.alloc(u32, try dimensions.outputElementCount());
        for (0..dimensions.rows) |row| for (0..dimensions.columns) |column| {
            var total: u32 = 0;
            for (0..dimensions.inner) |inner|
                total +%= left[row * dimensions.inner + inner] *% right[inner * dimensions.columns + column];
            output[row * dimensions.columns + column] = total;
        };
        return output;
    }

    fn boxBlur3x3(self: *Interpreter, operation: GraphIR.OperationIR, input: []const f32) ExecuteError![]f32 {
        if (operation.opcode != .box_blur_3x3) return ExecuteError.UnsupportedType;
        const dimensions = try resolveStencilDimensions(operation, input.len);
        const output = try self.allocator.alloc(f32, input.len);
        for (0..dimensions.rows) |row| for (0..dimensions.columns) |column| {
            var total: f32 = 0;
            for (0..3) |kernel_row| for (0..3) |kernel_column| {
                const row_offset: isize = @as(isize, @intCast(kernel_row)) - 1;
                const column_offset: isize = @as(isize, @intCast(kernel_column)) - 1;
                const sample_row: usize = @intCast(std.math.clamp(@as(isize, @intCast(row)) + row_offset, 0, @as(isize, @intCast(dimensions.rows - 1))));
                const sample_column: usize = @intCast(std.math.clamp(@as(isize, @intCast(column)) + column_offset, 0, @as(isize, @intCast(dimensions.columns - 1))));
                total += input[sample_row * dimensions.columns + sample_column];
            };
            output[row * dimensions.columns + column] = total / 9.0;
        };
        return output;
    }

    fn mapF32(self: *Interpreter, operation: GraphIR.OperationIR, values: []?Value, first: []const f32) ExecuteError![]f32 {
        const output = try self.allocator.alloc(f32, first.len);
        switch (operation.opcode) {
            .identity => @memcpy(output, first),
            .square => {
                for (first, output) |value, *result| result.* = value * value;
            },
            .add, .multiply => {
                const second = try requireF32Array(values, operation.inputs[1]);
                if (first.len != second.len) return ExecuteError.MismatchedLengths;
                for (first, second, output) |left, right, *result|
                    result.* = if (operation.opcode == .add) left + right else left * right;
            },
            .sum, .matmul, .box_blur_3x3, .fused => return ExecuteError.UnsupportedType,
        }
        return output;
    }

    fn mapI32(self: *Interpreter, operation: GraphIR.OperationIR, values: []?Value, first: []const i32) ExecuteError![]i32 {
        const output = try self.allocator.alloc(i32, first.len);
        switch (operation.opcode) {
            .identity => @memcpy(output, first),
            .square => {
                for (first, output) |value, *result| result.* = value *% value;
            },
            .add, .multiply => {
                const second = try requireI32Array(values, operation.inputs[1]);
                if (first.len != second.len) return ExecuteError.MismatchedLengths;
                for (first, second, output) |left, right, *result|
                    result.* = if (operation.opcode == .add) left +% right else left *% right;
            },
            .sum, .matmul, .box_blur_3x3, .fused => return ExecuteError.UnsupportedType,
        }
        return output;
    }

    fn mapU32(self: *Interpreter, operation: GraphIR.OperationIR, values: []?Value, first: []const u32) ExecuteError![]u32 {
        const output = try self.allocator.alloc(u32, first.len);
        switch (operation.opcode) {
            .identity => @memcpy(output, first),
            .square => {
                for (first, output) |value, *result| result.* = value *% value;
            },
            .add, .multiply => {
                const second = try requireU32Array(values, operation.inputs[1]);
                if (first.len != second.len) return ExecuteError.MismatchedLengths;
                for (first, second, output) |left, right, *result|
                    result.* = if (operation.opcode == .add) left +% right else left *% right;
            },
            .sum, .matmul, .box_blur_3x3, .fused => return ExecuteError.UnsupportedType,
        }
        return output;
    }
};

fn dimensionName(dimension: Ast.Dimension) ?[]const u8 {
    return switch (dimension) {
        .symbolic => |name| name,
        .constant => null,
    };
}

fn valueLength(value: Value) usize {
    return switch (value) {
        .f32_array => |array| array.len,
        .i32_array => |array| array.len,
        .u32_array => |array| array.len,
        .i64_array => |array| array.len,
        .u64_array => |array| array.len,
        .f64_array => |array| array.len,
        else => 1,
    };
}

fn firstContainerLength(task: GraphIR.TaskIR, values: []?Value) ?usize {
    for (task.inputs) |input| if (values[@intCast(input)]) |value| switch (value) {
        .f32_array => |array| return array.len,
        .i32_array => |array| return array.len,
        .u32_array => |array| return array.len,
        .i64_array => |array| return array.len,
        .u64_array => |array| return array.len,
        .f64_array => |array| return array.len,
        else => {},
    };
    return null;
}

fn scalarFromValue(value: Value) ExecuteError!RuntimeScalar {
    return switch (value) {
        .f32_scalar => |scalar| .{ .f32 = scalar },
        .i32_scalar => |scalar| .{ .i32 = scalar },
        .u32_scalar => |scalar| .{ .u32 = scalar },
        .i64_scalar => |scalar| .{ .i64 = scalar },
        .u64_scalar => |scalar| .{ .u64 = scalar },
        .f64_scalar => |scalar| .{ .f64 = scalar },
        else => ExecuteError.InvalidStructuredKernel,
    };
}

fn arrayValueAt(value: Value, index: usize) ExecuteError!RuntimeScalar {
    return switch (value) {
        .f32_array => |array| if (index < array.len) .{ .f32 = array[index] } else ExecuteError.IndexOutOfBounds,
        .i32_array => |array| if (index < array.len) .{ .i32 = array[index] } else ExecuteError.IndexOutOfBounds,
        .u32_array => |array| if (index < array.len) .{ .u32 = array[index] } else ExecuteError.IndexOutOfBounds,
        .i64_array => |array| if (index < array.len) .{ .i64 = array[index] } else ExecuteError.IndexOutOfBounds,
        .u64_array => |array| if (index < array.len) .{ .u64 = array[index] } else ExecuteError.IndexOutOfBounds,
        .f64_array => |array| if (index < array.len) .{ .f64 = array[index] } else ExecuteError.IndexOutOfBounds,
        else => ExecuteError.InvalidStructuredKernel,
    };
}

fn setArrayValue(value: *Value, index: usize, scalar: RuntimeScalar) ExecuteError!void {
    switch (value.*) {
        .f32_array => |array| {
            if (index >= array.len) return ExecuteError.IndexOutOfBounds;
            array[index] = try scalarToF32(scalar);
        },
        .i32_array => |array| {
            if (index >= array.len) return ExecuteError.IndexOutOfBounds;
            array[index] = try scalarToI32(scalar);
        },
        .u32_array => |array| {
            if (index >= array.len) return ExecuteError.IndexOutOfBounds;
            array[index] = try scalarToU32(scalar);
        },
        .i64_array => |array| {
            if (index >= array.len) return ExecuteError.IndexOutOfBounds;
            array[index] = try scalarToI64(scalar);
        },
        .u64_array => |array| {
            if (index >= array.len) return ExecuteError.IndexOutOfBounds;
            array[index] = try scalarToU64(scalar);
        },
        .f64_array => |array| {
            if (index >= array.len) return ExecuteError.IndexOutOfBounds;
            array[index] = try scalarToF64(scalar);
        },
        else => return ExecuteError.InvalidStructuredKernel,
    }
}

fn setScalarValue(value: *Value, scalar: RuntimeScalar) ExecuteError!void {
    switch (value.*) {
        .f32_scalar => value.* = .{ .f32_scalar = try scalarToF32(scalar) },
        .i32_scalar => value.* = .{ .i32_scalar = try scalarToI32(scalar) },
        .u32_scalar => value.* = .{ .u32_scalar = try scalarToU32(scalar) },
        .i64_scalar => value.* = .{ .i64_scalar = try scalarToI64(scalar) },
        .u64_scalar => value.* = .{ .u64_scalar = try scalarToU64(scalar) },
        .f64_scalar => value.* = .{ .f64_scalar = try scalarToF64(scalar) },
        else => return ExecuteError.InvalidStructuredKernel,
    }
}

fn scalarToF32(value: RuntimeScalar) ExecuteError!f32 {
    return switch (value) {
        .f32 => |v| v,
        .i32 => |v| @floatFromInt(v),
        .u32 => |v| @floatFromInt(v),
        .i64 => |v| @floatFromInt(v),
        .u64 => |v| @floatFromInt(v),
        else => ExecuteError.InvalidStructuredKernel,
    };
}

fn scalarToI32(value: RuntimeScalar) ExecuteError!i32 {
    return switch (value) {
        .i32 => |v| v,
        .u32 => |v| std.math.cast(i32, v) orelse return ExecuteError.InvalidStructuredKernel,
        else => ExecuteError.InvalidStructuredKernel,
    };
}

fn scalarToU32(value: RuntimeScalar) ExecuteError!u32 {
    return switch (value) {
        .u32 => |v| v,
        .i32 => |v| std.math.cast(u32, v) orelse return ExecuteError.InvalidStructuredKernel,
        else => ExecuteError.InvalidStructuredKernel,
    };
}

fn scalarToI64(value: RuntimeScalar) ExecuteError!i64 {
    return switch (value) {
        .i64 => |v| v,
        .i32 => |v| v,
        .u32 => |v| v,
        .u64 => |v| std.math.cast(i64, v) orelse return ExecuteError.InvalidStructuredKernel,
        else => ExecuteError.InvalidStructuredKernel,
    };
}

fn scalarToU64(value: RuntimeScalar) ExecuteError!u64 {
    return switch (value) {
        .u64 => |v| v,
        .u32 => |v| v,
        .i32 => |v| std.math.cast(u64, v) orelse return ExecuteError.InvalidStructuredKernel,
        .i64 => |v| std.math.cast(u64, v) orelse return ExecuteError.InvalidStructuredKernel,
        else => ExecuteError.InvalidStructuredKernel,
    };
}

fn scalarToF64(value: RuntimeScalar) ExecuteError!f64 {
    return switch (value) {
        .f64 => |v| v,
        .f32 => |v| v,
        .i32 => |v| @floatFromInt(v),
        .u32 => |v| @floatFromInt(v),
        .i64 => |v| @floatFromInt(v),
        .u64 => |v| @floatFromInt(v),
        else => ExecuteError.InvalidStructuredKernel,
    };
}

fn evalUnary(operator: Ast.UnaryOperator, operand: RuntimeScalar) ExecuteError!RuntimeScalar {
    return switch (operator) {
        .logical_not => .{ .boolean = !(try operand.asBool()) },
        .negate => switch (operand) {
            .f32 => |value| .{ .f32 = -value },
            .i32 => |value| .{ .i32 = -%value },
            .f64 => |value| .{ .f64 = -value },
            .i64 => |value| .{ .i64 = -%value },
            else => ExecuteError.InvalidStructuredKernel,
        },
    };
}

fn evalBinary(left: RuntimeScalar, operator: Ast.BinaryOperator, right: RuntimeScalar) ExecuteError!RuntimeScalar {
    if (left == .f64 or right == .f64) {
        const a = try scalarToF64(left);
        const b = try scalarToF64(right);
        return switch (operator) {
            .add => .{ .f64 = a + b },
            .subtract => .{ .f64 = a - b },
            .multiply => .{ .f64 = a * b },
            .divide => if (b != 0) .{ .f64 = a / b } else ExecuteError.DivisionByZero,
            .remainder => if (b != 0) .{ .f64 = @mod(a, b) } else ExecuteError.DivisionByZero,
            .equal => .{ .boolean = a == b },
            .not_equal => .{ .boolean = a != b },
            .less => .{ .boolean = a < b },
            .less_equal => .{ .boolean = a <= b },
            .greater => .{ .boolean = a > b },
            .greater_equal => .{ .boolean = a >= b },
        };
    }
    if (left == .f32 or right == .f32) {
        const a = try scalarToF32(left);
        const b = try scalarToF32(right);
        return switch (operator) {
            .add => .{ .f32 = a + b },
            .subtract => .{ .f32 = a - b },
            .multiply => .{ .f32 = a * b },
            .divide => if (b != 0) .{ .f32 = a / b } else ExecuteError.DivisionByZero,
            .remainder => if (b != 0) .{ .f32 = @mod(a, b) } else ExecuteError.DivisionByZero,
            .equal => .{ .boolean = a == b },
            .not_equal => .{ .boolean = a != b },
            .less => .{ .boolean = a < b },
            .less_equal => .{ .boolean = a <= b },
            .greater => .{ .boolean = a > b },
            .greater_equal => .{ .boolean = a >= b },
        };
    }
    if (left == .u32 and right == .u32) {
        const a = left.u32;
        const b = right.u32;
        return switch (operator) {
            .add => .{ .u32 = a +% b },
            .subtract => .{ .u32 = a -% b },
            .multiply => .{ .u32 = a *% b },
            .divide => if (b != 0) .{ .u32 = a / b } else ExecuteError.DivisionByZero,
            .remainder => if (b != 0) .{ .u32 = a % b } else ExecuteError.DivisionByZero,
            .equal => .{ .boolean = a == b },
            .not_equal => .{ .boolean = a != b },
            .less => .{ .boolean = a < b },
            .less_equal => .{ .boolean = a <= b },
            .greater => .{ .boolean = a > b },
            .greater_equal => .{ .boolean = a >= b },
        };
    }
    if (left == .u64 and right == .u64) {
        const a = left.u64;
        const b = right.u64;
        return switch (operator) {
            .add => .{ .u64 = a +% b },
            .subtract => .{ .u64 = a -% b },
            .multiply => .{ .u64 = a *% b },
            .divide => if (b != 0) .{ .u64 = a / b } else ExecuteError.DivisionByZero,
            .remainder => if (b != 0) .{ .u64 = a % b } else ExecuteError.DivisionByZero,
            .equal => .{ .boolean = a == b },
            .not_equal => .{ .boolean = a != b },
            .less => .{ .boolean = a < b },
            .less_equal => .{ .boolean = a <= b },
            .greater => .{ .boolean = a > b },
            .greater_equal => .{ .boolean = a >= b },
        };
    }
    if (left == .i64 or right == .i64) {
        const a = try scalarToI64(left);
        const b = try scalarToI64(right);
        return switch (operator) {
            .add => .{ .i64 = a +% b },
            .subtract => .{ .i64 = a -% b },
            .multiply => .{ .i64 = a *% b },
            .divide => if (b != 0) .{ .i64 = @divTrunc(a, b) } else ExecuteError.DivisionByZero,
            .remainder => if (b != 0) .{ .i64 = @rem(a, b) } else ExecuteError.DivisionByZero,
            .equal => .{ .boolean = a == b },
            .not_equal => .{ .boolean = a != b },
            .less => .{ .boolean = a < b },
            .less_equal => .{ .boolean = a <= b },
            .greater => .{ .boolean = a > b },
            .greater_equal => .{ .boolean = a >= b },
        };
    }
    const a = try scalarToI32(left);
    const b = try scalarToI32(right);
    return switch (operator) {
        .add => .{ .i32 = a +% b },
        .subtract => .{ .i32 = a -% b },
        .multiply => .{ .i32 = a *% b },
        .divide => if (b != 0) .{ .i32 = @divTrunc(a, b) } else ExecuteError.DivisionByZero,
        .remainder => if (b != 0) .{ .i32 = @rem(a, b) } else ExecuteError.DivisionByZero,
        .equal => .{ .boolean = a == b },
        .not_equal => .{ .boolean = a != b },
        .less => .{ .boolean = a < b },
        .less_equal => .{ .boolean = a <= b },
        .greater => .{ .boolean = a > b },
        .greater_equal => .{ .boolean = a >= b },
    };
}

fn fusedSourceF32(operation: GraphIR.OperationIR, values: []?Value, steps: []const f32, source: GraphIR.FusedValueSource, index: usize, length: usize) ExecuteError!f32 {
    return switch (source) {
        .input => |input| value: {
            const array = try requireF32Array(values, operation.inputs[input]);
            if (array.len != length) return ExecuteError.MismatchedLengths;
            break :value array[index];
        },
        .step => |step| if (step < steps.len) steps[step] else ExecuteError.UnsupportedType,
    };
}

fn fusedSourceI32(operation: GraphIR.OperationIR, values: []?Value, steps: []const i32, source: GraphIR.FusedValueSource, index: usize, length: usize) ExecuteError!i32 {
    return switch (source) {
        .input => |input| value: {
            const array = try requireI32Array(values, operation.inputs[input]);
            if (array.len != length) return ExecuteError.MismatchedLengths;
            break :value array[index];
        },
        .step => |step| if (step < steps.len) steps[step] else ExecuteError.UnsupportedType,
    };
}

fn fusedSourceU32(operation: GraphIR.OperationIR, values: []?Value, steps: []const u32, source: GraphIR.FusedValueSource, index: usize, length: usize) ExecuteError!u32 {
    return switch (source) {
        .input => |input| value: {
            const array = try requireU32Array(values, operation.inputs[input]);
            if (array.len != length) return ExecuteError.MismatchedLengths;
            break :value array[index];
        },
        .step => |step| if (step < steps.len) steps[step] else ExecuteError.UnsupportedType,
    };
}

pub const MatmulDimensions = struct {
    rows: usize,
    inner: usize,
    columns: usize,

    pub fn outputElementCount(self: MatmulDimensions) ExecuteError!usize {
        return std.math.mul(usize, self.rows, self.columns) catch ExecuteError.MismatchedLengths;
    }
};

pub const MatrixDimensions = struct { rows: usize, columns: usize };

pub fn resolveStencilDimensions(operation: GraphIR.OperationIR, element_count: usize) ExecuteError!MatrixDimensions {
    const shape = operation.stencil_shape orelse return ExecuteError.UnresolvedShape;
    var rows = constantDimension(shape.rows);
    var columns = constantDimension(shape.columns);
    if (dimensionsEqual(shape.rows, shape.columns)) {
        if (rows == null) rows = columns;
        if (columns == null) columns = rows;
    }
    if (rows == null and columns != null) {
        if (columns.? == 0 or element_count % columns.? != 0) return ExecuteError.MismatchedLengths;
        rows = element_count / columns.?;
    }
    if (columns == null and rows != null) {
        if (rows.? == 0 or element_count % rows.? != 0) return ExecuteError.MismatchedLengths;
        columns = element_count / rows.?;
    }
    if (rows == null and columns == null and dimensionsEqual(shape.rows, shape.columns)) {
        const root = exactSquareRoot(element_count) orelse return ExecuteError.MismatchedLengths;
        rows = root;
        columns = root;
    }
    const resolved = MatrixDimensions{ .rows = rows orelse return ExecuteError.UnresolvedShape, .columns = columns orelse return ExecuteError.UnresolvedShape };
    const resolved_count = std.math.mul(usize, resolved.rows, resolved.columns) catch return ExecuteError.MismatchedLengths;
    if (resolved_count != element_count)
        return ExecuteError.MismatchedLengths;
    return resolved;
}

/// Resolves compile-time constants and common symbolic square shapes against
/// actual input lengths. Fully general symbolic rectangular shapes will later
/// be supplied by explicit runtime dimension arguments.
pub fn resolveMatmulDimensions(operation: GraphIR.OperationIR, values: []?Value) ExecuteError!MatmulDimensions {
    const left = values[@intCast(operation.inputs[0])] orelse return ExecuteError.MissingValue;
    const right = values[@intCast(operation.inputs[1])] orelse return ExecuteError.MissingValue;
    const left_length = valueArrayLength(left) orelse return ExecuteError.UnsupportedType;
    const right_length = valueArrayLength(right) orelse return ExecuteError.UnsupportedType;
    return resolveMatmulDimensionsForLengths(operation, left_length, right_length);
}

pub fn resolveMatmulDimensionsForLengths(
    operation: GraphIR.OperationIR,
    left_length: usize,
    right_length: usize,
) ExecuteError!MatmulDimensions {
    const shape = operation.matmul_shape orelse return ExecuteError.UnresolvedShape;

    var rows = constantDimension(shape.rows);
    var inner = constantDimension(shape.inner);
    var columns = constantDimension(shape.columns);
    var progress = true;
    while (progress) {
        progress = false;
        progress = propagateEqualDimension(shape.rows, shape.inner, &rows, &inner) or progress;
        progress = propagateEqualDimension(shape.rows, shape.columns, &rows, &columns) or progress;
        progress = propagateEqualDimension(shape.inner, shape.columns, &inner, &columns) or progress;
        progress = (try solveProduct(left_length, shape.rows, shape.inner, &rows, &inner)) or progress;
        progress = (try solveProduct(right_length, shape.inner, shape.columns, &inner, &columns)) or progress;
    }
    const resolved = MatmulDimensions{
        .rows = rows orelse return ExecuteError.UnresolvedShape,
        .inner = inner orelse return ExecuteError.UnresolvedShape,
        .columns = columns orelse return ExecuteError.UnresolvedShape,
    };
    const expected_left = std.math.mul(usize, resolved.rows, resolved.inner) catch return ExecuteError.MismatchedLengths;
    const expected_right = std.math.mul(usize, resolved.inner, resolved.columns) catch return ExecuteError.MismatchedLengths;
    if (expected_left != left_length or expected_right != right_length)
        return ExecuteError.MismatchedLengths;
    _ = try resolved.outputElementCount();
    return resolved;
}

fn valueArrayLength(value: Value) ?usize {
    return switch (value) {
        .f32_array => |array| array.len,
        .i32_array => |array| array.len,
        .u32_array => |array| array.len,
        else => null,
    };
}

fn constantDimension(dimension: @import("../ast/ast.zig").Dimension) ?usize {
    return switch (dimension) {
        .constant => |value| std.math.cast(usize, value),
        .symbolic => null,
    };
}

fn propagateEqualDimension(
    left_dimension: @import("../ast/ast.zig").Dimension,
    right_dimension: @import("../ast/ast.zig").Dimension,
    left: *?usize,
    right: *?usize,
) bool {
    if (!dimensionsEqual(left_dimension, right_dimension)) return false;
    if (left.* == null and right.* != null) {
        left.* = right.*;
        return true;
    }
    if (right.* == null and left.* != null) {
        right.* = left.*;
        return true;
    }
    return false;
}

fn solveProduct(
    product: usize,
    left_dimension: @import("../ast/ast.zig").Dimension,
    right_dimension: @import("../ast/ast.zig").Dimension,
    left: *?usize,
    right: *?usize,
) ExecuteError!bool {
    if (left.* != null and right.* != null) {
        const resolved_product = std.math.mul(usize, left.*.?, right.*.?) catch return ExecuteError.MismatchedLengths;
        if (resolved_product != product)
            return ExecuteError.MismatchedLengths;
        return false;
    }
    if (left.*) |known| {
        if (known == 0 or product % known != 0) return ExecuteError.MismatchedLengths;
        right.* = product / known;
        return true;
    }
    if (right.*) |known| {
        if (known == 0 or product % known != 0) return ExecuteError.MismatchedLengths;
        left.* = product / known;
        return true;
    }
    if (dimensionsEqual(left_dimension, right_dimension)) {
        const root = exactSquareRoot(product) orelse return ExecuteError.MismatchedLengths;
        left.* = root;
        right.* = root;
        return true;
    }
    return false;
}

fn dimensionsEqual(left: @import("../ast/ast.zig").Dimension, right: @import("../ast/ast.zig").Dimension) bool {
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

fn exactSquareRoot(value: usize) ?usize {
    if (value == 0) return null;
    var root: usize = @intFromFloat(@sqrt(@as(f64, @floatFromInt(value))));
    while (root > value / root) root -= 1;
    while (root + 1 <= value / (root + 1)) root += 1;
    return if (root * root == value) root else null;
}

fn stableSum(input: []const f32) f32 {
    var total: f64 = 0;
    for (input) |value| total += @as(f64, value);
    return @floatCast(total);
}

fn sumI32(input: []const i32) i32 {
    var total: i64 = 0;
    for (input) |value| total +%= @as(i64, value);
    return @truncate(total);
}

fn sumU32(input: []const u32) u32 {
    var total: u64 = 0;
    for (input) |value| total +%= @as(u64, value);
    return @truncate(total);
}

fn containerScalar(type_expr: @import("../ast/ast.zig").TypeExpression) ?@import("../ast/ast.zig").ScalarType {
    return switch (type_expr) {
        .scalar => |scalar| scalar,
        .array => |child| switch (child.*) {
            .scalar => |scalar| scalar,
            else => null,
        },
        .matrix => |child| switch (child.*) {
            .scalar => |scalar| scalar,
            else => null,
        },
    };
}

fn validateElementCount(shape: @import("../ast/ast.zig").Shape, actual: usize) ExecuteError!void {
    const expected: ?u64 = switch (shape) {
        .scalar => 1,
        .array => |dimension| switch (dimension) {
            .constant => |value| value,
            .symbolic => null,
        },
        .matrix => |matrix| matrix_size: {
            const rows = switch (matrix.rows) {
                .constant => |value| value,
                .symbolic => break :matrix_size null,
            };
            const columns = switch (matrix.columns) {
                .constant => |value| value,
                .symbolic => break :matrix_size null,
            };
            break :matrix_size std.math.mul(u64, rows, columns) catch return ExecuteError.InvalidInput;
        },
        .dynamic_array, .dynamic_matrix => null,
    };
    if (actual == 0 or (expected != null and expected.? != actual)) return ExecuteError.InvalidInput;
}

pub fn parseInput(allocator: std.mem.Allocator, assignment: []const u8) ExecuteError!Input {
    return parseInputTyped(allocator, assignment, .f32, .dynamic_array);
}

pub fn parseInputForGraph(
    allocator: std.mem.Allocator,
    graph: GraphIR.ProgramIR,
    assignment: []const u8,
) ExecuteError!Input {
    const equals = std.mem.indexOfScalar(u8, assignment, '=') orelse return ExecuteError.InvalidInput;
    if (equals == 0 or equals + 1 >= assignment.len) return ExecuteError.InvalidInput;
    const name = assignment[0..equals];
    for (graph.buffers) |buffer| {
        if (buffer.producer != null or !std.mem.eql(u8, buffer.name, name)) continue;
        const scalar = containerScalar(buffer.type_expr) orelse return ExecuteError.UnsupportedType;
        return parseInputTyped(allocator, assignment, scalar, buffer.shape);
    }
    return ExecuteError.UnknownInput;
}

fn parseInputTyped(
    allocator: std.mem.Allocator,
    assignment: []const u8,
    scalar: @import("../ast/ast.zig").ScalarType,
    shape: @import("../ast/ast.zig").Shape,
) ExecuteError!Input {
    const equals = std.mem.indexOfScalar(u8, assignment, '=') orelse return ExecuteError.InvalidInput;
    const name = assignment[0..equals];
    var items = std.mem.splitScalar(u8, assignment[equals + 1 ..], ',');
    const value: Value = switch (scalar) {
        .f32 => value: {
            var values = try std.ArrayList(f32).initCapacity(allocator, 0);
            while (items.next()) |item| try values.append(
                allocator,
                std.fmt.parseFloat(f32, item) catch return ExecuteError.InvalidInput,
            );
            const slice = try values.toOwnedSlice(allocator);
            try validateElementCount(shape, slice.len);
            break :value if (shape == .scalar) .{ .f32_scalar = slice[0] } else .{ .f32_array = slice };
        },
        .i32 => value: {
            var values = try std.ArrayList(i32).initCapacity(allocator, 0);
            while (items.next()) |item| try values.append(
                allocator,
                std.fmt.parseInt(i32, item, 10) catch return ExecuteError.InvalidInput,
            );
            const slice = try values.toOwnedSlice(allocator);
            try validateElementCount(shape, slice.len);
            break :value if (shape == .scalar) .{ .i32_scalar = slice[0] } else .{ .i32_array = slice };
        },
        .u32 => value: {
            var values = try std.ArrayList(u32).initCapacity(allocator, 0);
            while (items.next()) |item| try values.append(
                allocator,
                std.fmt.parseUnsigned(u32, item, 10) catch return ExecuteError.InvalidInput,
            );
            const slice = try values.toOwnedSlice(allocator);
            try validateElementCount(shape, slice.len);
            break :value if (shape == .scalar) .{ .u32_scalar = slice[0] } else .{ .u32_array = slice };
        },
        .i64 => value: {
            var values = try std.ArrayList(i64).initCapacity(allocator, 0);
            while (items.next()) |item| try values.append(allocator, std.fmt.parseInt(i64, item, 10) catch return ExecuteError.InvalidInput);
            const slice = try values.toOwnedSlice(allocator);
            try validateElementCount(shape, slice.len);
            break :value if (shape == .scalar) .{ .i64_scalar = slice[0] } else .{ .i64_array = slice };
        },
        .u64 => value: {
            var values = try std.ArrayList(u64).initCapacity(allocator, 0);
            while (items.next()) |item| try values.append(allocator, std.fmt.parseUnsigned(u64, item, 10) catch return ExecuteError.InvalidInput);
            const slice = try values.toOwnedSlice(allocator);
            try validateElementCount(shape, slice.len);
            break :value if (shape == .scalar) .{ .u64_scalar = slice[0] } else .{ .u64_array = slice };
        },
        .f64 => value: {
            var values = try std.ArrayList(f64).initCapacity(allocator, 0);
            while (items.next()) |item| try values.append(allocator, std.fmt.parseFloat(f64, item) catch return ExecuteError.InvalidInput);
            const slice = try values.toOwnedSlice(allocator);
            try validateElementCount(shape, slice.len);
            break :value if (shape == .scalar) .{ .f64_scalar = slice[0] } else .{ .f64_array = slice };
        },
        else => return ExecuteError.UnsupportedType,
    };
    return .{ .name = name, .value = value };
}

pub fn writeResult(result: Result, writer: *std.Io.Writer) std.Io.Writer.Error!void {
    try writer.print("Result {s}: ", .{result.name});
    switch (result.value) {
        .f32_scalar => |value| try writer.print("{d}\n", .{value}),
        .i32_scalar => |value| try writer.print("{d}\n", .{value}),
        .u32_scalar => |value| try writer.print("{d}\n", .{value}),
        .i64_scalar => |value| try writer.print("{d}\n", .{value}),
        .u64_scalar => |value| try writer.print("{d}\n", .{value}),
        .f64_scalar => |value| try writer.print("{d}\n", .{value}),
        .f32_array => |values| {
            try writer.writeAll("[");
            for (values, 0..) |value, index| {
                if (index != 0) try writer.writeAll(", ");
                try writer.print("{d}", .{value});
            }
            try writer.writeAll("]\n");
        },
        .i32_array => |values| try writeArray(i32, values, writer),
        .u32_array => |values| try writeArray(u32, values, writer),
        .i64_array => |values| try writeArray(i64, values, writer),
        .u64_array => |values| try writeArray(u64, values, writer),
        .f64_array => |values| try writeArray(f64, values, writer),
    }
}

fn writeArray(comptime T: type, values: []const T, writer: *std.Io.Writer) std.Io.Writer.Error!void {
    try writer.writeAll("[");
    for (values, 0..) |value, index| {
        if (index != 0) try writer.writeAll(", ");
        try writer.print("{d}", .{value});
    }
    try writer.writeAll("]\n");
}

fn requireF32Array(values: []?Value, id: GraphIR.BufferId) ExecuteError![]const f32 {
    const value = values[@intCast(id)] orelse return ExecuteError.MissingValue;
    return switch (value) {
        .f32_array => |array| array,
        else => ExecuteError.UnsupportedType,
    };
}

fn requireI32Array(values: []?Value, id: GraphIR.BufferId) ExecuteError![]const i32 {
    const value = values[@intCast(id)] orelse return ExecuteError.MissingValue;
    return switch (value) {
        .i32_array => |array| array,
        else => ExecuteError.UnsupportedType,
    };
}

fn requireU32Array(values: []?Value, id: GraphIR.BufferId) ExecuteError![]const u32 {
    const value = values[@intCast(id)] orelse return ExecuteError.MissingValue;
    return switch (value) {
        .u32_array => |array| array,
        else => ExecuteError.UnsupportedType,
    };
}

fn ensureValueMatchesType(value: Value, type_expr: @import("../ast/ast.zig").TypeExpression) ExecuteError!void {
    const expected = containerScalar(type_expr) orelse return ExecuteError.UnsupportedType;
    const matches = switch (value) {
        .f32_array => expected == .f32 and type_expr != .scalar,
        .f32_scalar => expected == .f32 and type_expr == .scalar,
        .i32_array => expected == .i32 and type_expr != .scalar,
        .i32_scalar => expected == .i32 and type_expr == .scalar,
        .u32_array => expected == .u32 and type_expr != .scalar,
        .u32_scalar => expected == .u32 and type_expr == .scalar,
        .i64_array => expected == .i64 and type_expr != .scalar,
        .i64_scalar => expected == .i64 and type_expr == .scalar,
        .u64_array => expected == .u64 and type_expr != .scalar,
        .u64_scalar => expected == .u64 and type_expr == .scalar,
        .f64_array => expected == .f64 and type_expr != .scalar,
        .f64_scalar => expected == .f64 and type_expr == .scalar,
    };
    if (!matches) return ExecuteError.UnsupportedType;
}

const testing = std.testing;

test "CPU backend parses inputs and formats arrays" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const input = try parseInput(arena.allocator(), "a=1,2.5,-3");
    try testing.expectEqualStrings("a", input.name);
    try testing.expectEqualSlices(f32, &.{ 1, 2.5, -3 }, input.value.f32_array);
}

test "CPU backend executes vector addition end to end" {
    const Lexer = @import("../lexer/lexer.zig").Lexer;
    const Parser = @import("../parser/parser.zig").Parser;

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const source =
        "task add(a: array<f32>, b: array<f32>) -> out: array<f32> { map add(a, b) -> out; } " ++
        "task save(value: array<f32>) {} pipeline p { add -> save }";
    const lexer = try Lexer.init(allocator, source);
    const parser = try Parser.init(allocator, lexer);
    const program = try parser.parse();
    var builder = GraphIR.Builder.init(allocator);
    const graph = try builder.lowerProgram(program);
    const inputs = [_]Input{
        try parseInput(allocator, "a=1,2,3"),
        try parseInput(allocator, "b=4,5,6"),
    };
    var interpreter = Interpreter.init(allocator);
    const result = try interpreter.execute(graph, &inputs);
    try testing.expectEqualSlices(f32, &.{ 5, 7, 9 }, result.value.f32_array);
}

test "CPU oracle executes a programmable structured SAXPY kernel" {
    const Lexer = @import("../lexer/lexer.zig").Lexer;
    const Parser = @import("../parser/parser.zig").Parser;
    const Semantic = @import("../semantic/analyzer.zig");
    const Diagnostics = @import("../diagnostics.zig");

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const source =
        "task saxpy(x: array<f32>[n], y: array<f32>[n], a: f32) -> output: array<f32>[n] @auto { " ++
        "parallel for i in 0..n { " ++
        "let scaled: f32 = a * x[i]; " ++
        "if scaled > 0.0 { output[i] = scaled + y[i]; } else { output[i] = y[i]; } " ++
        "} } " ++
        "task save(value: array<f32>[n]) {} pipeline p { saxpy -> save }";
    const lexer = try Lexer.init(allocator, source);
    const parser = try Parser.init(allocator, lexer);
    const program = try parser.parse();
    var reporter = try Diagnostics.Reporter.init(allocator);
    var analyzer = Semantic.Analyzer.init(allocator, &reporter);
    try testing.expect(try analyzer.analyze(program));

    var builder = GraphIR.Builder.init(allocator);
    const graph = try builder.lowerProgram(program);
    const inputs = [_]Input{
        try parseInputForGraph(allocator, graph, "x=1,-2,3"),
        try parseInputForGraph(allocator, graph, "y=10,20,30"),
        try parseInputForGraph(allocator, graph, "a=2"),
    };
    var interpreter = Interpreter.init(allocator);
    const result = try interpreter.execute(graph, &inputs);
    try testing.expectEqualSlices(f32, &.{ 12, 20, 36 }, result.value.f32_array);
}

test "CPU oracle bounds-checks structured kernel accesses" {
    const Lexer = @import("../lexer/lexer.zig").Lexer;
    const Parser = @import("../parser/parser.zig").Parser;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const lexer = try Lexer.init(allocator, "task bad(x: array<i32>[n]) -> output: array<i32>[n] { output[n] = x[0]; } pipeline p { bad }");
    const parser = try Parser.init(allocator, lexer);
    const program = try parser.parse();
    var builder = GraphIR.Builder.init(allocator);
    const graph = try builder.lowerProgram(program);
    var interpreter = Interpreter.init(allocator);
    try testing.expectError(
        ExecuteError.IndexOutOfBounds,
        interpreter.execute(graph, &.{try parseInputForGraph(allocator, graph, "x=1,2,3")}),
    );
}

test "CPU oracle executes pure helper function calls inside a kernel" {
    const Lexer = @import("../lexer/lexer.zig").Lexer;
    const Parser = @import("../parser/parser.zig").Parser;
    const Semantic = @import("../semantic/analyzer.zig");
    const Diagnostics = @import("../diagnostics.zig");
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const source =
        "fn positive(value: f32) -> f32 { if value > 0.0 { return value; } else { return 0.0; } } " ++
        "task apply(x: array<f32>[n]) -> out: array<f32>[n] { parallel for i in 0..n { out[i] = positive(x[i]); } } " ++
        "task save(value: array<f32>[n]) {} pipeline p { apply -> save }";
    const lexer = try Lexer.init(allocator, source);
    const parser = try Parser.init(allocator, lexer);
    const program = try parser.parse();
    var reporter = try Diagnostics.Reporter.init(allocator);
    var analyzer = Semantic.Analyzer.init(allocator, &reporter);
    try testing.expect(try analyzer.analyze(program));
    var builder = GraphIR.Builder.init(allocator);
    const graph = try builder.lowerProgram(program);
    var interpreter = Interpreter.init(allocator);
    const result = try interpreter.execute(graph, &.{try parseInputForGraph(allocator, graph, "x=-2,3,-4")});
    try testing.expectEqualSlices(f32, &.{ 0, 3, 0 }, result.value.f32_array);
}

test "CPU backend executes clamped three by three box blur" {
    const Lexer = @import("../lexer/lexer.zig").Lexer;
    const Parser = @import("../parser/parser.zig").Parser;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const source =
        "task blur(pixels: matrix<f32>[3,3]) -> out: matrix<f32>[3,3] { stencil box_blur_3x3(pixels) -> out; } " ++
        "task save(image: matrix<f32>[3,3]) {} pipeline p { blur -> save }";
    const lexer = try Lexer.init(allocator, source);
    const parser = try Parser.init(allocator, lexer);
    const program = try parser.parse();
    var builder = GraphIR.Builder.init(allocator);
    const graph = try builder.lowerProgram(program);
    var interpreter = Interpreter.init(allocator);
    const result = try interpreter.execute(graph, &.{try parseInputForGraph(allocator, graph, "pixels=1,2,3,4,5,6,7,8,9")});
    const output = result.value.f32_array;
    try testing.expectApproxEqAbs(@as(f32, 21.0 / 9.0), output[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 5.0), output[4], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 69.0 / 9.0), output[8], 1e-6);
}

test "CPU reduction oracle accumulates long f32 inputs in f64" {
    const values = try testing.allocator.alloc(f32, 1024 * 1024);
    defer testing.allocator.free(values);
    for (values, 0..) |*value, index| {
        const input: f32 = @floatFromInt(index % 1024);
        value.* = (input / 1024.0) * (input / 1024.0);
    }
    try testing.expectApproxEqAbs(@as(f32, 349_013.5), stableSum(values), 0.001);
}

test "CPU backend preserves typed i32 shapes and wrapping arithmetic" {
    const Lexer = @import("../lexer/lexer.zig").Lexer;
    const Parser = @import("../parser/parser.zig").Parser;

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const source =
        "task add(a: array<i32>[n], b: array<i32>[n]) -> out: array<i32>[n] { map add(a, b) -> out; } " ++
        "task save(value: array<i32>[n]) {} pipeline p { add -> save }";
    const lexer = try Lexer.init(allocator, source);
    const parser = try Parser.init(allocator, lexer);
    const program = try parser.parse();
    var builder = GraphIR.Builder.init(allocator);
    const graph = try builder.lowerProgram(program);
    const inputs = [_]Input{
        try parseInputForGraph(allocator, graph, "a=2147483647,2,-4"),
        try parseInputForGraph(allocator, graph, "b=1,3,-8"),
    };
    var interpreter = Interpreter.init(allocator);
    const result = try interpreter.execute(graph, &inputs);
    try testing.expectEqualSlices(i32, &.{ -2147483648, 5, -12 }, result.value.i32_array);
}

test "CPU backend executes symbolic square matrix multiplication" {
    const Lexer = @import("../lexer/lexer.zig").Lexer;
    const Parser = @import("../parser/parser.zig").Parser;

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const source =
        "task multiply(a: matrix<f32>[n,n], b: matrix<f32>[n,n]) -> out: matrix<f32>[n,n] { matmul(a,b) -> out; } " ++
        "task save(value: matrix<f32>[n,n]) {} pipeline p { multiply -> save }";
    const lexer = try Lexer.init(allocator, source);
    const parser = try Parser.init(allocator, lexer);
    const program = try parser.parse();
    var builder = GraphIR.Builder.init(allocator);
    const graph = try builder.lowerProgram(program);
    const inputs = [_]Input{
        try parseInputForGraph(allocator, graph, "a=1,2,3,4"),
        try parseInputForGraph(allocator, graph, "b=5,6,7,8"),
    };
    var interpreter = Interpreter.init(allocator);
    const result = try interpreter.execute(graph, &inputs);
    try testing.expectEqualSlices(f32, &.{ 19, 22, 43, 50 }, result.value.f32_array);
}

test "CPU structured backend executes i64 and f64 arrays" {
    const Lexer = @import("../lexer/lexer.zig").Lexer;
    const Parser = @import("../parser/parser.zig").Parser;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    const integer_source =
        "task scale(x: array<i64>[n], factor: i64) -> out: array<i64>[n] { parallel for i in 0..n { out[i] = x[i] * factor; } } " ++
        "task save(value: array<i64>[n]) {} pipeline p { scale -> save }";
    var lexer = try Lexer.init(allocator, integer_source);
    var parser = try Parser.init(allocator, lexer);
    var program = try parser.parse();
    var builder = GraphIR.Builder.init(allocator);
    var graph = try builder.lowerProgram(program);
    const integer_inputs = [_]Input{
        try parseInputForGraph(allocator, graph, "x=3000000000,-4,7"),
        try parseInputForGraph(allocator, graph, "factor=2"),
    };
    var interpreter = Interpreter.init(allocator);
    var result = try interpreter.execute(graph, &integer_inputs);
    try testing.expectEqualSlices(i64, &.{ 6_000_000_000, -8, 14 }, result.value.i64_array);

    const float_source =
        "fn square(x: f64) -> f64 { return x * x; } " ++
        "task measure(x: array<f64>[n]) -> out: array<f64>[n] { parallel for i in 0..n { out[i] = square(x[i]) + 0.5; } } " ++
        "task save(value: array<f64>[n]) {} pipeline p { measure -> save }";
    lexer = try Lexer.init(allocator, float_source);
    parser = try Parser.init(allocator, lexer);
    program = try parser.parse();
    builder = GraphIR.Builder.init(allocator);
    graph = try builder.lowerProgram(program);
    interpreter = Interpreter.init(allocator);
    result = try interpreter.execute(graph, &.{try parseInputForGraph(allocator, graph, "x=1.5,-2,4")});
    try testing.expectEqualSlices(f64, &.{ 2.75, 4.5, 16.5 }, result.value.f64_array);
}
