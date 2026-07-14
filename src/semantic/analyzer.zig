const std = @import("std");
const Ast = @import("../ast/ast.zig");
const diagnostics = @import("../diagnostics.zig");
const types = @import("types.zig");

/// Performs checks that require meaning rather than syntax. The analyzer keeps
/// collecting independent errors so users can fix several issues per run.
pub const Analyzer = struct {
    allocator: std.mem.Allocator,
    reporter: *diagnostics.Reporter,

    pub fn init(allocator: std.mem.Allocator, reporter: *diagnostics.Reporter) Analyzer {
        return .{ .allocator = allocator, .reporter = reporter };
    }

    pub fn analyze(self: *Analyzer, program: Ast.Program) !bool {
        var tasks = std.StringHashMap(*const Ast.TaskDeclaration).init(self.allocator);
        defer tasks.deinit();
        var pipelines = std.StringHashMap(void).init(self.allocator);
        defer pipelines.deinit();

        for (program.declarations) |*declaration| switch (declaration.*) {
            .task => |*task| {
                if (tasks.contains(task.name)) {
                    try self.report("duplicate task declaration", task.span);
                } else {
                    try tasks.put(task.name, task);
                }
                try self.analyzeTask(task.*);
            },
            .pipeline => |pipeline| {
                if (pipelines.contains(pipeline.name)) {
                    try self.report("duplicate pipeline declaration", pipeline.span);
                } else {
                    try pipelines.put(pipeline.name, {});
                }
            },
        };

        for (program.declarations) |declaration| switch (declaration) {
            .task => {},
            .pipeline => |pipeline| try self.analyzePipeline(pipeline, &tasks),
        };

        return !self.reporter.hasErrors();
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
