const std = @import("std");
const Ast = @import("../ast/ast.zig");
const diagnostics = @import("../diagnostics.zig");
const types = @import("types.zig");

/// Performs checks that require meaning rather than syntax. The analyzer keeps
/// collecting independent errors so users can fix several issues per run.
pub const Analyzer = struct {
    allocator: std.mem.Allocator,
    reporter: *diagnostics.Reporter,
    functions: ?*const std.StringHashMap(*const Ast.FunctionDeclaration) = null,
    expected_return: ?Ast.ScalarType = null,

    pub fn init(allocator: std.mem.Allocator, reporter: *diagnostics.Reporter) Analyzer {
        return .{ .allocator = allocator, .reporter = reporter };
    }

    pub fn analyze(self: *Analyzer, program: Ast.Program) !bool {
        var tasks = std.StringHashMap(*const Ast.TaskDeclaration).init(self.allocator);
        defer tasks.deinit();
        var pipelines = std.StringHashMap(void).init(self.allocator);
        defer pipelines.deinit();
        var functions = std.StringHashMap(*const Ast.FunctionDeclaration).init(self.allocator);
        defer functions.deinit();

        for (program.declarations) |*declaration| switch (declaration.*) {
            .task => |*task| {
                if (tasks.contains(task.name)) {
                    try self.report("duplicate task declaration", task.span);
                } else {
                    try tasks.put(task.name, task);
                }
            },
            .function => |*function| {
                if (functions.contains(function.name) or tasks.contains(function.name))
                    try self.report("duplicate function declaration", function.span)
                else
                    try functions.put(function.name, function);
            },
            .pipeline => |pipeline| {
                if (pipelines.contains(pipeline.name)) {
                    try self.report("duplicate pipeline declaration", pipeline.span);
                } else {
                    try pipelines.put(pipeline.name, {});
                }
            },
        };
        self.functions = &functions;

        for (program.declarations) |declaration| switch (declaration) {
            .task => |task| try self.analyzeTask(task),
            .function => |function| try self.analyzeFunction(function),
            .pipeline => {},
        };

        for (program.declarations) |declaration| switch (declaration) {
            .task => {},
            .function => {},
            .pipeline => |pipeline| try self.analyzePipeline(pipeline, &tasks),
        };

        return !self.reporter.hasErrors();
    }

    fn analyzeFunction(self: *Analyzer, function: Ast.FunctionDeclaration) !void {
        var symbols = std.StringHashMap(StructuredSymbol).init(self.allocator);
        defer symbols.deinit();
        for (function.params) |parameter| {
            const scalar = switch (parameter.type_expr) {
                .scalar => |scalar| scalar,
                else => {
                    try self.report("helper function parameters must be scalar", parameter.span);
                    continue;
                },
            };
            if (symbols.contains(parameter.name))
                try self.report("duplicate function parameter", parameter.span)
            else
                try symbols.put(parameter.name, .{ .scalar = scalar });
        }
        const return_scalar = scalarType(function.return_type);
        if (return_scalar == null)
            try self.report("helper function return type must be scalar", function.span);
        const previous_return = self.expected_return;
        self.expected_return = return_scalar;
        defer self.expected_return = previous_return;
        try self.analyzeBlock(function.body, &symbols, null);
        if (!blockDefinitelyReturns(function.body))
            try self.report("helper function must return a value on every path", function.span);
    }

    fn analyzeTask(self: *Analyzer, task: Ast.TaskDeclaration) !void {
        var symbols = std.StringHashMap(Ast.Parameter).init(self.allocator);
        defer symbols.deinit();

        for (task.params) |param| {
            if (symbols.contains(param.name)) {
                try self.report("duplicate task parameter", param.span);
            } else {
                try symbols.put(param.name, param);
            }
        }

        if (task.output) |output| {
            if (symbols.contains(output.name)) {
                try self.report("task output conflicts with a parameter", output.span);
            }
        }

        if (task.body) |body| {
            try self.analyzeStructuredBody(task, body);
            if (task.output) |output| if (!blockDefinitelyWrites(body, output.name))
                try self.report("task output is not definitely assigned on every execution path", output.span);
            switch (task.placement) {
                .explicit => |device| if (device == .gpu and !gpuLegalBody(body))
                    try self.report("@gpu task requires one top-level `parallel for` beginning at zero and a GPU-safe body", task.span),
                .automatic => {},
            }
        }

        var wrote_output = false;
        for (task.operations) |operation| {
            const output_ref = switch (operation) {
                .map => |map| map.output,
                .reduce => |reduce| reduce.output,
                .matmul => |matmul| matmul.output,
                .stencil => |stencil| stencil.output,
            };
            if (wrote_output) try self.report("task output has more than one writer", output_ref.span);
            wrote_output = true;

            switch (operation) {
                .map => |map| try self.analyzeMap(task, map, &symbols),
                .reduce => |reduce| try self.analyzeReduce(task, reduce, &symbols),
                .matmul => |matmul| try self.analyzeMatmul(task, matmul, &symbols),
                .stencil => |stencil| try self.analyzeStencil(task, stencil, &symbols),
            }
        }
    }

    const StructuredSymbol = struct {
        parameter: ?Ast.Parameter = null,
        scalar: ?Ast.ScalarType = null,
        mutable: bool = false,
        writable_output: bool = false,
        loop_index: bool = false,
    };

    fn analyzeStructuredBody(self: *Analyzer, task: Ast.TaskDeclaration, body: Ast.Block) !void {
        var symbols = std.StringHashMap(StructuredSymbol).init(self.allocator);
        defer symbols.deinit();
        for (task.params) |parameter| {
            try symbols.put(parameter.name, .{ .parameter = parameter });
            try self.addShapeSymbols(parameter.shape, &symbols);
        }
        if (task.output) |output| {
            try symbols.put(output.name, .{ .parameter = output, .mutable = true, .writable_output = true });
            try self.addShapeSymbols(output.shape, &symbols);
        }
        try self.analyzeBlock(body, &symbols, null);
    }

    fn addShapeSymbols(self: *Analyzer, shape: Ast.Shape, symbols: *std.StringHashMap(StructuredSymbol)) !void {
        switch (shape) {
            .array => |dimension| try self.addDimensionSymbol(dimension, symbols),
            .matrix => |matrix| {
                try self.addDimensionSymbol(matrix.rows, symbols);
                try self.addDimensionSymbol(matrix.columns, symbols);
            },
            else => {},
        }
    }

    fn addDimensionSymbol(_: *Analyzer, dimension: Ast.Dimension, symbols: *std.StringHashMap(StructuredSymbol)) !void {
        switch (dimension) {
            .symbolic => |name| if (!symbols.contains(name)) try symbols.put(name, .{ .scalar = .u64 }),
            else => {},
        }
    }

    fn analyzeBlock(
        self: *Analyzer,
        block: Ast.Block,
        symbols: *std.StringHashMap(StructuredSymbol),
        parallel_index: ?[]const u8,
    ) !void {
        var introduced = try std.ArrayList([]const u8).initCapacity(self.allocator, 0);
        defer introduced.deinit(self.allocator);
        defer {
            for (introduced.items) |name| _ = symbols.remove(name);
        }
        for (block.statements) |statement| switch (statement.*) {
            .variable => |variable| {
                if (symbols.contains(variable.name.name)) {
                    try self.report("local declaration shadows an existing value", variable.name.span);
                    continue;
                }
                const inferred = try self.inferExpression(variable.initializer, symbols);
                const declared = if (variable.declared_type) |declared_type| switch (declared_type) {
                    .scalar => |scalar| scalar,
                    else => {
                        try self.report("local variables currently require scalar types", variable.span);
                        continue;
                    },
                } else inferred;
                if (inferred != null and declared != null and !scalarAssignable(declared.?, inferred.?))
                    try self.report("initializer type is incompatible with local declaration", variable.span);
                try symbols.put(variable.name.name, .{ .scalar = declared, .mutable = variable.mutable });
                try introduced.append(self.allocator, variable.name.name);
            },
            .assignment => |assignment| try self.analyzeAssignment(assignment, symbols, parallel_index),
            .conditional => |conditional| {
                const condition_type = try self.inferExpression(conditional.condition, symbols);
                if (condition_type != .bool) try self.report("if condition must have type bool", conditional.span);
                try self.analyzeBlock(conditional.then_block, symbols, parallel_index);
                if (conditional.else_block) |alternative| try self.analyzeBlock(alternative, symbols, parallel_index);
            },
            .loop => |loop| {
                const start_type = try self.inferExpression(loop.start, symbols);
                const end_type = try self.inferExpression(loop.end, symbols);
                if (!isInteger(start_type) or !isInteger(end_type))
                    try self.report("loop bounds must be integer expressions", loop.span);
                if (symbols.contains(loop.index.name)) {
                    try self.report("loop index shadows an existing value", loop.index.span);
                    continue;
                }
                try symbols.put(loop.index.name, .{ .scalar = .u64, .loop_index = true });
                try self.analyzeBlock(loop.body, symbols, if (loop.parallel) loop.index.name else parallel_index);
                _ = symbols.remove(loop.index.name);
            },
            .return_value => |value| {
                if (value) |expression| {
                    const actual = try self.inferExpression(expression, symbols);
                    if (self.expected_return) |expected| if (actual != null and !scalarAssignable(expected, actual.?))
                        try self.report("returned expression is incompatible with the function return type", expressionSpan(expression));
                } else if (self.expected_return != null) {
                    try self.report("helper function must return a value", block.span);
                }
            },
            .expression => |expression| {
                _ = try self.inferExpression(expression, symbols);
            },
        };
    }

    fn analyzeAssignment(
        self: *Analyzer,
        assignment: Ast.Assignment,
        symbols: *const std.StringHashMap(StructuredSymbol),
        parallel_index: ?[]const u8,
    ) !void {
        const value_type = try self.inferExpression(assignment.value, symbols);
        switch (assignment.target.*) {
            .name => |name| {
                const symbol = symbols.get(name.name) orelse {
                    try self.report("assignment targets an undefined value", name.span);
                    return;
                };
                if (!symbol.mutable or symbol.parameter != null)
                    try self.report("assignment target is immutable", name.span);
                if (symbol.scalar != null and value_type != null and !scalarAssignable(symbol.scalar.?, value_type.?))
                    try self.report("assigned expression has an incompatible type", assignment.span);
            },
            .index => |index| {
                const base_name = switch (index.base.*) {
                    .name => |name| name,
                    else => {
                        try self.report("indexed assignment requires a named output buffer", index.span);
                        return;
                    },
                };
                const symbol = symbols.get(base_name.name) orelse {
                    try self.report("assignment targets an undefined buffer", base_name.span);
                    return;
                };
                if (!symbol.writable_output) try self.report("kernel inputs are read-only; only the declared output may be written", base_name.span);
                const target_type = try self.inferIndex(index, symbols);
                if (target_type != null and value_type != null and !scalarAssignable(target_type.?, value_type.?))
                    try self.report("assigned expression does not match the output element type", assignment.span);
                if (parallel_index) |required| {
                    if (index.indices.len == 0 or !expressionIsName(index.indices[0], required))
                        try self.report("parallel writes must be uniquely indexed by the parallel loop variable", index.span);
                }
            },
            else => try self.report("invalid assignment target", assignment.span),
        }
    }

    fn inferExpression(self: *Analyzer, expression: *const Ast.Expression, symbols: *const std.StringHashMap(StructuredSymbol)) anyerror!?Ast.ScalarType {
        return switch (expression.*) {
            .integer => .i64,
            .floating => .f32,
            .boolean => .bool,
            .name => |name| infer: {
                const symbol = symbols.get(name.name) orelse {
                    try self.report("expression reads an undefined value", name.span);
                    break :infer null;
                };
                if (symbol.scalar) |scalar| break :infer scalar;
                if (symbol.parameter) |parameter| switch (parameter.type_expr) {
                    .scalar => |scalar| break :infer scalar,
                    else => {
                        try self.report("container value must be indexed", name.span);
                        break :infer null;
                    },
                };
                break :infer null;
            },
            .index => |index| self.inferIndex(index, symbols),
            .unary => |unary| unary_type: {
                const operand = try self.inferExpression(unary.operand, symbols);
                if (unary.operator == .logical_not) {
                    if (operand != .bool) try self.report("logical negation requires bool", unary.span);
                    break :unary_type .bool;
                }
                if (operand != null and !types.isNumericScalar(operand.?)) try self.report("numeric negation requires a number", unary.span);
                break :unary_type operand;
            },
            .binary => |binary| binary_type: {
                const left = try self.inferExpression(binary.left, symbols);
                const right = try self.inferExpression(binary.right, symbols);
                const comparison = switch (binary.operator) {
                    .equal, .not_equal, .less, .less_equal, .greater, .greater_equal => true,
                    else => false,
                };
                if (left != null and right != null and (!types.isNumericScalar(left.?) or !types.isNumericScalar(right.?)))
                    try self.report("binary arithmetic and comparisons require numeric operands", binary.span);
                if (comparison) break :binary_type .bool;
                break :binary_type numericResult(left, right);
            },
            .call => |call| call_type: {
                const functions = self.functions orelse {
                    try self.report("function environment is unavailable", call.span);
                    break :call_type null;
                };
                const function = functions.get(call.callee.name) orelse {
                    try self.report("call references an undefined function", call.callee.span);
                    break :call_type null;
                };
                if (call.arguments.len != function.params.len)
                    try self.report("function call has the wrong number of arguments", call.span);
                for (call.arguments, 0..) |argument, index| {
                    const actual = try self.inferExpression(argument, symbols);
                    if (index >= function.params.len) continue;
                    const expected = scalarType(function.params[index].type_expr);
                    if (actual != null and expected != null and !scalarAssignable(expected.?, actual.?))
                        try self.report("function argument type is incompatible with its parameter", expressionSpan(argument));
                }
                break :call_type scalarType(function.return_type);
            },
        };
    }

    fn inferIndex(self: *Analyzer, index: Ast.IndexExpression, symbols: *const std.StringHashMap(StructuredSymbol)) anyerror!?Ast.ScalarType {
        const name = switch (index.base.*) {
            .name => |name| name,
            else => {
                try self.report("index base must be a named buffer", index.span);
                return null;
            },
        };
        const symbol = symbols.get(name.name) orelse {
            try self.report("indexing an undefined buffer", name.span);
            return null;
        };
        const parameter = symbol.parameter orelse {
            try self.report("only arrays and matrices may be indexed", index.span);
            return null;
        };
        const expected_rank: usize = switch (parameter.type_expr) {
            .array => 1,
            .matrix => 2,
            .scalar => 0,
        };
        if (index.indices.len != expected_rank) try self.report("buffer index rank does not match its container type", index.span);
        for (index.indices) |subscript| if (!isInteger(try self.inferExpression(subscript, symbols)))
            try self.report("buffer indices must be integers", index.span);
        return types.containerScalar(parameter.type_expr);
    }

    fn analyzeStencil(
        self: *Analyzer,
        task: Ast.TaskDeclaration,
        operation: Ast.DataParallelOperation,
        symbols: *const std.StringHashMap(Ast.Parameter),
    ) !void {
        const output = try self.requireDeclaredOutput(task, operation.output);
        if (output == null) return;
        if (!std.mem.eql(u8, operation.operator.name, "box_blur_3x3"))
            try self.report("unsupported stencil operator", operation.operator.span);
        if (operation.inputs.len != 1) {
            try self.report("stencil requires exactly one input matrix", operation.span);
            return;
        }
        const input = symbols.get(operation.inputs[0].name) orelse {
            try self.report("operation reads an undefined value", operation.inputs[0].span);
            return;
        };
        if (input.type_expr != .matrix or output.?.type_expr != .matrix) {
            try self.report("stencil input and output must be matrices", operation.span);
            return;
        }
        if (!types.parametersCompatible(input, output.?))
            try self.report("stencil input and output types or shapes do not match", operation.span);
        const scalar = types.containerScalar(input.type_expr) orelse return;
        if (scalar != .f32) try self.report("box_blur_3x3 currently requires f32 matrices", operation.span);
    }

    fn analyzeMatmul(
        self: *Analyzer,
        task: Ast.TaskDeclaration,
        operation: Ast.DataParallelOperation,
        symbols: *const std.StringHashMap(Ast.Parameter),
    ) !void {
        const output = try self.requireDeclaredOutput(task, operation.output);
        if (output == null) return;
        if (operation.inputs.len != 2) {
            try self.report("matmul requires exactly two input matrices", operation.span);
            return;
        }

        const left = symbols.get(operation.inputs[0].name) orelse {
            try self.report("operation reads an undefined value", operation.inputs[0].span);
            return;
        };
        const right = symbols.get(operation.inputs[1].name) orelse {
            try self.report("operation reads an undefined value", operation.inputs[1].span);
            return;
        };
        const left_shape = (try explicitMatrixShape(left, operation.inputs[0].span, self)) orelse return;
        const right_shape = (try explicitMatrixShape(right, operation.inputs[1].span, self)) orelse return;
        const output_shape = (try explicitMatrixShape(output.?, operation.output.span, self)) orelse return;

        const left_scalar = types.containerScalar(left.type_expr) orelse return;
        const right_scalar = types.containerScalar(right.type_expr) orelse return;
        const output_scalar = types.containerScalar(output.?.type_expr) orelse return;
        if (left_scalar != right_scalar or left_scalar != output_scalar) {
            try self.report("matmul inputs and output must use the same element type", operation.span);
        } else if (!types.isNumericScalar(left_scalar)) {
            try self.report("matmul requires a numeric element type", operation.span);
        }

        if (!types.dimensionEql(left_shape.columns, right_shape.rows))
            try self.report("matmul inner dimensions do not match", operation.inputs[1].span);
        if (!types.dimensionEql(left_shape.rows, output_shape.rows) or
            !types.dimensionEql(right_shape.columns, output_shape.columns))
            try self.report("matmul output shape must be [left rows, right columns]", operation.output.span);
    }

    fn analyzeMap(
        self: *Analyzer,
        task: Ast.TaskDeclaration,
        operation: Ast.DataParallelOperation,
        symbols: *const std.StringHashMap(Ast.Parameter),
    ) !void {
        const output = try self.requireDeclaredOutput(task, operation.output);
        if (output == null) return;

        const expected_arity: ?usize = if (std.mem.eql(u8, operation.operator.name, "identity") or
            std.mem.eql(u8, operation.operator.name, "square"))
            1
        else if (std.mem.eql(u8, operation.operator.name, "add") or
            std.mem.eql(u8, operation.operator.name, "multiply"))
            2
        else
            null;
        if (expected_arity == null) {
            try self.report("unsupported map operator", operation.operator.span);
        } else if (operation.inputs.len != expected_arity.?) {
            try self.report("map operator received the wrong number of inputs", operation.span);
        }

        if (!types.isContainer(output.?.type_expr)) {
            try self.report("map output must be an array or matrix", operation.output.span);
        } else if (types.containerScalar(output.?.type_expr)) |scalar| {
            if (!types.isNumericScalar(scalar)) try self.report("map requires a numeric element type", operation.output.span);
        }

        for (operation.inputs) |input| {
            const input_parameter = symbols.get(input.name) orelse {
                try self.report("operation reads an undefined value", input.span);
                continue;
            };
            if (!types.isContainer(input_parameter.type_expr)) {
                try self.report("map input must be an array or matrix", input.span);
            } else if (!types.parametersCompatible(input_parameter, output.?)) {
                try self.report("map input and output types or shapes do not match", input.span);
            }
        }
    }

    fn analyzeReduce(
        self: *Analyzer,
        task: Ast.TaskDeclaration,
        operation: Ast.DataParallelOperation,
        symbols: *const std.StringHashMap(Ast.Parameter),
    ) !void {
        const output = try self.requireDeclaredOutput(task, operation.output);
        if (output == null) return;
        if (!std.mem.eql(u8, operation.operator.name, "sum")) {
            try self.report("unsupported reduce operator", operation.operator.span);
        }
        if (operation.inputs.len != 1) {
            try self.report("reduce requires exactly one input", operation.span);
            return;
        }

        const input = operation.inputs[0];
        const input_parameter = symbols.get(input.name) orelse {
            try self.report("operation reads an undefined value", input.span);
            return;
        };
        const element_type = types.elementType(input_parameter.type_expr) orelse {
            try self.report("reduce input must be an array or matrix", input.span);
            return;
        };
        if (!types.eql(element_type, output.?.type_expr)) {
            try self.report("reduce output must match its input element type", operation.output.span);
        }
        if (element_type == .scalar and !types.isNumericScalar(element_type.scalar)) {
            try self.report("reduce requires a numeric element type", input.span);
        }
    }

    fn requireDeclaredOutput(
        self: *Analyzer,
        task: Ast.TaskDeclaration,
        output_ref: Ast.NameRef,
    ) !?Ast.Parameter {
        const output = task.output orelse {
            try self.report("operation writes from a task with no declared output", output_ref.span);
            return null;
        };
        if (!std.mem.eql(u8, output.name, output_ref.name)) {
            try self.report("operation output does not match the task output", output_ref.span);
            return null;
        }
        return output;
    }

    fn analyzePipeline(
        self: *Analyzer,
        pipeline: Ast.PipelineDeclaration,
        tasks: *const std.StringHashMap(*const Ast.TaskDeclaration),
    ) !void {
        var seen = std.StringHashMap(void).init(self.allocator);
        defer seen.deinit();

        for (pipeline.chains) |chain| {
            for (chain.steps) |step| {
                if (!tasks.contains(step.name)) try self.report("pipeline references an undefined task", step.span);
                if (!seen.contains(step.name)) try seen.put(step.name, {});
            }
        }

        for (pipeline.chains) |chain| {
            if (chain.steps.len < 2) continue;
            for (chain.steps[0 .. chain.steps.len - 1], chain.steps[1..]) |from, to| {
                const producer = tasks.get(from.name) orelse continue;
                const consumer = tasks.get(to.name) orelse continue;
                const output = producer.output orelse {
                    try self.report("pipeline producer must declare an output", from.span);
                    continue;
                };
                var compatible: usize = 0;
                for (consumer.params) |parameter| {
                    if (types.parametersCompatible(output, parameter)) compatible += 1;
                }
                if (compatible == 0) {
                    try self.report("pipeline connects incompatible task types or shapes", to.span);
                } else if (compatible > 1) {
                    var named_match = false;
                    for (consumer.params) |parameter| {
                        if (std.mem.eql(u8, output.name, parameter.name) and
                            types.parametersCompatible(output, parameter)) named_match = true;
                    }
                    if (!named_match) try self.report(
                        "pipeline dependency is ambiguous; name a consumer parameter after the producer output",
                        to.span,
                    );
                }
            }
        }
    }

    fn report(self: *Analyzer, message: []const u8, span: diagnostics.Span) !void {
        try self.reporter.report(.{ .kind = .err, .message = message, .span = span });
    }
};

fn isInteger(value: ?Ast.ScalarType) bool {
    return if (value) |scalar| switch (scalar) {
        .i8, .i16, .i32, .i64, .u8, .u16, .u32, .u64 => true,
        else => false,
    } else false;
}

fn scalarAssignable(target: Ast.ScalarType, source: Ast.ScalarType) bool {
    if (target == source) return true;
    return types.isNumericScalar(target) and types.isNumericScalar(source);
}

fn numericResult(left: ?Ast.ScalarType, right: ?Ast.ScalarType) ?Ast.ScalarType {
    const lhs = left orelse return right;
    const rhs = right orelse return left;
    if (lhs == .f64 or rhs == .f64) return .f64;
    if (lhs == .f32 or rhs == .f32 or lhs == .f16 or rhs == .f16) return .f32;
    if (lhs == .i64 or rhs == .i64) return .i64;
    if (lhs == .u64 or rhs == .u64) return .u64;
    if (lhs == .i32 or rhs == .i32) return .i32;
    return rhs;
}

fn expressionIsName(expression: *const Ast.Expression, expected: []const u8) bool {
    return switch (expression.*) {
        .name => |name| std.mem.eql(u8, name.name, expected),
        else => false,
    };
}

fn scalarType(type_expression: Ast.TypeExpression) ?Ast.ScalarType {
    return switch (type_expression) {
        .scalar => |scalar| scalar,
        else => null,
    };
}

fn expressionSpan(expression: *const Ast.Expression) Ast.Span {
    return switch (expression.*) {
        .integer => |value| value.span,
        .floating => |value| value.span,
        .boolean => |value| value.span,
        .name => |value| value.span,
        .index => |value| value.span,
        .unary => |value| value.span,
        .binary => |value| value.span,
        .call => |value| value.span,
    };
}

fn blockDefinitelyReturns(block: Ast.Block) bool {
    for (block.statements) |statement| switch (statement.*) {
        .return_value => |value| if (value != null) return true,
        .conditional => |conditional| if (conditional.else_block) |alternative| {
            if (blockDefinitelyReturns(conditional.then_block) and blockDefinitelyReturns(alternative)) return true;
        },
        else => {},
    };
    return false;
}

fn blockDefinitelyWrites(block: Ast.Block, output: []const u8) bool {
    for (block.statements) |statement| switch (statement.*) {
        .assignment => |assignment| if (assignmentTargets(assignment.target.*, output)) return true,
        .return_value => |value| if (value != null) return true,
        .conditional => |conditional| if (conditional.else_block) |alternative| {
            if (blockDefinitelyWrites(conditional.then_block, output) and blockDefinitelyWrites(alternative, output)) return true;
        },
        // A loop nested inside the required top-level parallel loop commonly
        // covers the second dimension of a matrix. If its body definitely
        // writes the output on every conditional path, propagate that fact to
        // the enclosing loop instead of rejecting valid matrix kernels.
        .loop => |loop| if (blockDefinitelyWrites(loop.body, output)) return true,
        else => {},
    };
    return false;
}

fn assignmentTargets(expression: Ast.Expression, output: []const u8) bool {
    return switch (expression) {
        .name => |name| std.mem.eql(u8, name.name, output),
        .index => |index| switch (index.base.*) {
            .name => |name| std.mem.eql(u8, name.name, output),
            else => false,
        },
        else => false,
    };
}

fn gpuLegalBody(body: Ast.Block) bool {
    if (body.statements.len != 1) return false;
    const loop = switch (body.statements[0].*) {
        .loop => |loop| loop,
        else => return false,
    };
    if (!loop.parallel or !zeroLiteral(loop.start.*)) return false;
    return gpuLegalBlock(loop.body);
}

fn gpuLegalBlock(block: Ast.Block) bool {
    for (block.statements) |statement| switch (statement.*) {
        .variable => |variable| if (!gpuLegalExpression(variable.initializer.*)) return false,
        .assignment => |assignment| if (!gpuLegalExpression(assignment.target.*) or !gpuLegalExpression(assignment.value.*)) return false,
        .conditional => |conditional| {
            if (!gpuLegalExpression(conditional.condition.*) or !gpuLegalBlock(conditional.then_block)) return false;
            if (conditional.else_block) |alternative| if (!gpuLegalBlock(alternative)) return false;
        },
        .loop => |loop| if (loop.parallel or !gpuLegalBlock(loop.body)) return false,
        .return_value => return false,
        .expression => |expression| if (!gpuLegalExpression(expression.*)) return false,
    };
    return true;
}

fn gpuLegalExpression(expression: Ast.Expression) bool {
    return switch (expression) {
        .integer, .floating, .boolean, .name => true,
        .index => |index| legal: {
            if (!gpuLegalExpression(index.base.*)) break :legal false;
            for (index.indices) |item| if (!gpuLegalExpression(item.*)) break :legal false;
            break :legal true;
        },
        .unary => |unary| gpuLegalExpression(unary.operand.*),
        .binary => |binary| gpuLegalExpression(binary.left.*) and gpuLegalExpression(binary.right.*),
        .call => |call| legal: {
            for (call.arguments) |argument| if (!gpuLegalExpression(argument.*)) break :legal false;
            break :legal true;
        },
    };
}

fn zeroLiteral(expression: Ast.Expression) bool {
    return switch (expression) {
        .integer => |literal| std.mem.eql(u8, literal.value, "0"),
        else => false,
    };
}

fn explicitMatrixShape(
    parameter: Ast.Parameter,
    span: diagnostics.Span,
    analyzer: *Analyzer,
) !?Ast.MatrixShape {
    switch (parameter.type_expr) {
        .matrix => {},
        else => {
            try analyzer.report("matmul operands must be matrices", span);
            return null;
        },
    }
    return switch (parameter.shape) {
        .matrix => |shape| shape,
        else => {
            try analyzer.report("matmul requires explicit matrix dimensions", span);
            return null;
        },
    };
}

const testing = std.testing;
const Lexer = @import("../lexer/lexer.zig").Lexer;
const Parser = @import("../parser/parser.zig").Parser;

fn analyzeSource(allocator: std.mem.Allocator, source: []const u8, reporter: *diagnostics.Reporter) !bool {
    const lexer = try Lexer.init(allocator, source);
    const parser = try Parser.init(allocator, lexer);
    const program = try parser.parse();
    var analyzer = Analyzer.init(allocator, reporter);
    return analyzer.analyze(program);
}

test "semantic analysis accepts compatible map and reduction tasks" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    var reporter = try diagnostics.Reporter.init(allocator);
    const valid = try analyzeSource(
        allocator,
        "task square(x: array<f32>) -> out: array<f32> { map square(x) -> out; } " ++
            "task sum(x: array<f32>) -> total: f32 { reduce sum(x) -> total; }",
        &reporter,
    );
    try testing.expect(valid);
}

test "semantic analysis accepts a race-free structured parallel kernel" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    var reporter = try diagnostics.Reporter.init(allocator);
    const valid = try analyzeSource(
        allocator,
        "task saxpy(x: array<f32>[n], y: array<f32>[n], a: f32) -> output: array<f32>[n] @auto { " ++
            "parallel for i in 0..n { let scaled: f32 = a * x[i]; if scaled > 0.0 { output[i] = scaled + y[i]; } else { output[i] = y[i]; } } }",
        &reporter,
    );
    try testing.expect(valid);
}

test "semantic analysis recognizes definite matrix writes in nested loops" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var reporter = try diagnostics.Reporter.init(arena.allocator());
    const valid = try analyzeSource(
        arena.allocator(),
        "task copy(x: matrix<f32>[m,n]) -> out: matrix<f32>[m,n] @auto { " ++
            "parallel for i in 0..m { for j in 0..n { if x[i,j] > 0.0 { out[i,j] = x[i,j]; } else { out[i,j] = 0.0; } } } }",
        &reporter,
    );
    try testing.expect(valid);
}

test "semantic analysis rejects writes to inputs and non-unique parallel writes" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    var reporter = try diagnostics.Reporter.init(allocator);
    const valid = try analyzeSource(
        allocator,
        "task unsafe(x: array<f32>[n]) -> output: array<f32>[n] @auto { " ++
            "parallel for i in 0..n { x[i] = 1.0; output[0] = x[i]; } }",
        &reporter,
    );
    try testing.expect(!valid);
    try testing.expect(reporter.hasErrors());
}

test "semantic analysis enforces let immutability and index rank" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    var reporter = try diagnostics.Reporter.init(allocator);
    const valid = try analyzeSource(
        allocator,
        "task unsafe(x: matrix<f32>[m,n]) -> output: matrix<f32>[m,n] @cpu { " ++
            "let value: f32 = x[0]; value = 2.0; }",
        &reporter,
    );
    try testing.expect(!valid);
}

test "semantic analysis reports undefined operation inputs" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    var reporter = try diagnostics.Reporter.init(allocator);
    const valid = try analyzeSource(
        allocator,
        "task square(x: array<f32>) -> out: array<f32> { map square(missing) -> out; }",
        &reporter,
    );
    try testing.expect(!valid);
    try testing.expect(reporter.hasErrors());
}

test "semantic analysis rejects incompatible pipeline edges" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    var reporter = try diagnostics.Reporter.init(allocator);
    const valid = try analyzeSource(
        allocator,
        "task source() -> pixels: array<u8> {} " ++
            "task consume(values: array<f32>) {} pipeline p { source -> consume }",
        &reporter,
    );
    try testing.expect(!valid);
}

test "semantic analysis rejects duplicate parameters and output writers" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    var reporter = try diagnostics.Reporter.init(allocator);
    const valid = try analyzeSource(
        allocator,
        "task bad(x: array<f32>, x: array<f32>) -> out: array<f32> { " ++
            "map identity(x) -> out; map square(x) -> out; }",
        &reporter,
    );
    try testing.expect(!valid);
    try testing.expectEqual(@as(usize, 2), reporter.diagnostics.items.len);
}

test "semantic analysis rejects unknown operators and invalid arity" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    var reporter = try diagnostics.Reporter.init(allocator);
    const valid = try analyzeSource(
        allocator,
        "task bad(a: array<f32>, b: array<f32>) -> out: array<f32> { " ++
            "map square(a, b) -> out; }",
        &reporter,
    );
    try testing.expect(!valid);
    try testing.expectEqualStrings(
        "map operator received the wrong number of inputs",
        reporter.diagnostics.items[0].message,
    );
}

test "semantic analysis validates matrix multiplication dimensions" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    var reporter = try diagnostics.Reporter.init(allocator);
    const valid = try analyzeSource(
        allocator,
        "task multiply(a: matrix<f32>[m,k], b: matrix<f32>[k,n]) -> out: matrix<f32>[m,n] { matmul(a,b) -> out; }",
        &reporter,
    );
    try testing.expect(valid);

    var invalid_reporter = try diagnostics.Reporter.init(allocator);
    const invalid = try analyzeSource(
        allocator,
        "task multiply(a: matrix<f32>[2,3], b: matrix<f32>[4,2]) -> out: matrix<f32>[2,2] { matmul(a,b) -> out; }",
        &invalid_reporter,
    );
    try testing.expect(!invalid);
    try testing.expectEqualStrings("matmul inner dimensions do not match", invalid_reporter.diagnostics.items[0].message);
}

test "semantic analysis validates box blur matrix shapes" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var reporter = try diagnostics.Reporter.init(arena.allocator());
    const valid = try analyzeSource(
        arena.allocator(),
        "task blur(image: matrix<f32>[h,w]) -> out: matrix<f32>[h,w] { stencil box_blur_3x3(image) -> out; }",
        &reporter,
    );
    try testing.expect(valid);
}

test "semantic analysis validates helper calls returns and definite task output" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var valid_reporter = try diagnostics.Reporter.init(arena.allocator());
    try testing.expect(try analyzeSource(
        arena.allocator(),
        "fn positive(x: f32) -> f32 { if x > 0.0 { return x; } else { return 0.0; } } " ++
            "task apply(x: array<f32>[n]) -> out: array<f32>[n] @gpu { parallel for i in 0..n { out[i] = positive(x[i]); } }",
        &valid_reporter,
    ));

    var invalid_reporter = try diagnostics.Reporter.init(arena.allocator());
    try testing.expect(!(try analyzeSource(
        arena.allocator(),
        "fn wrong(x: f32) -> bool { return x; } " ++
            "task incomplete(x: array<f32>[n]) -> out: array<f32>[n] @gpu { if true { out[0] = x[0]; } }",
        &invalid_reporter,
    )));
    try testing.expect(invalid_reporter.diagnostics.items.len >= 3);
}

test "structured conformance diagnostics identify independent language failures" {
    const cases = [_]struct { source: []const u8, expected: []const u8 }{
        .{
            .source = "task incomplete(input: array<f32>[n]) -> output: array<f32>[n] { parallel for i in 0..n { if input[i] > 0.0 { output[i] = input[i]; } } }",
            .expected = "task output is not definitely assigned on every execution path",
        },
        .{
            .source = "task transform(input: array<f32>[n]) -> output: array<f32>[n] { parallel for i in 0..n { output[i] = missing_helper(input[i]); } }",
            .expected = "call references an undefined function",
        },
        .{
            .source = "fn choose(value: f32) -> f32 { if value > 0.0 { return value; } }",
            .expected = "helper function must return a value on every path",
        },
        .{
            .source = "task serial_gpu(input: array<f32>[n]) -> output: array<f32>[n] @gpu { for i in 0..n { output[i] = input[i]; } }",
            .expected = "@gpu task requires one top-level `parallel for` beginning at zero and a GPU-safe body",
        },
    };

    for (cases) |case| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        var reporter = try diagnostics.Reporter.init(arena.allocator());
        try testing.expect(!(try analyzeSource(arena.allocator(), case.source, &reporter)));
        var found = false;
        for (reporter.diagnostics.items) |diagnostic| {
            if (std.mem.eql(u8, diagnostic.message, case.expected)) found = true;
        }
        try testing.expect(found);
    }
}
