const std = @import("std");

const Lexer = @import("../lexer/lexer.zig").Lexer;
const tokens = @import("../tokens/tokens.zig");
const Ast = @import("../ast/ast.zig");

const TokenKind = tokens.TokenKind;
const Token = tokens.Token;

pub const ParseErrors = error{
    ExpectedDeclaration,
    ExpectedIdentifier,
    ExpectedOperation,
    ExpectedType,
    ExpectedDimension,
    ExpectedExpression,
    ExpectedStatement,
    InvalidShape,
    EmptyPipeline,
    UnexpectedEOF,
    UnexpectedToken,
    OutOfMemory,
};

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

pub const Parser = struct {
    tokens: std.ArrayList(Token),
    current: usize,
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator, lexer: *Lexer) !*Parser {
        const parser = try allocator.create(Parser);
        parser.* = .{
            .tokens = try lexer.scan(),
            .current = 0,
            .allocator = allocator,
        };
        return parser;
    }

    pub fn parse(self: *Parser) ParseErrors!Ast.Program {
        var declarations = try std.ArrayList(Ast.Declaration).initCapacity(self.allocator, 0);

        while (!self.isAtEnd()) {
            if (self.match(.Task)) {
                try declarations.append(self.allocator, .{ .task = try self.parseTask() });
            } else if (self.match(.Fn)) {
                try declarations.append(self.allocator, .{ .function = try self.parseFunction() });
            } else if (self.match(.Pipeline)) {
                try declarations.append(self.allocator, .{ .pipeline = try self.parsePipeline() });
            } else {
                return ParseErrors.ExpectedDeclaration;
            }
        }

        return .{ .declarations = try declarations.toOwnedSlice(self.allocator) };
    }

    fn parseFunction(self: *Parser) ParseErrors!Ast.FunctionDeclaration {
        const name = try self.consumeIdentifier();
        try self.consume(.LeftParenthesis);
        const params = try self.parseParameters();
        try self.consume(.RightParenthesis);
        try self.consume(.Arrow);
        const return_type = try self.parseType();
        return .{
            .name = name.Literal(),
            .span = name.span(),
            .params = params,
            .return_type = return_type,
            .body = try self.parseBlock(),
        };
    }

    fn parseTask(self: *Parser) ParseErrors!Ast.TaskDeclaration {
        const leading_placement = self.parsePlacement();
        const name = try self.consumeIdentifier();
        const task_span = name.span();

        try self.consume(.LeftParenthesis);
        const params = try self.parseParameters();
        try self.consume(.RightParenthesis);

        const output = if (self.match(.Arrow)) try self.parseNamedValue() else null;
        const placement = self.parsePlacement() orelse leading_placement orelse Ast.Placement.automatic;

        try self.consume(.LeftBrace);
        var operations = try std.ArrayList(Ast.Operation).initCapacity(self.allocator, 0);
        var statements = try std.ArrayList(*Ast.Statement).initCapacity(self.allocator, 0);
        while (!self.check(.RightBrace)) {
            if (self.isAtEnd()) return ParseErrors.UnexpectedEOF;
            if (self.check(.Map) or self.check(.Reduce) or self.check(.Matmul) or self.check(.Stencil)) {
                if (statements.items.len != 0) return ParseErrors.UnexpectedToken;
                try operations.append(self.allocator, try self.parseOperation());
                _ = self.match(.Semicolon);
            } else {
                if (operations.items.len != 0) return ParseErrors.UnexpectedToken;
                try statements.append(self.allocator, try self.parseStatement());
            }
        }
        try self.consume(.RightBrace);

        return .{
            .name = name.Literal(),
            .span = task_span,
            .params = params,
            .output = output,
            .placement = placement,
            .operations = try operations.toOwnedSlice(self.allocator),
            .body = if (statements.items.len == 0) null else .{
                .statements = try statements.toOwnedSlice(self.allocator),
                .span = task_span,
            },
        };
    }

    fn parseStatement(self: *Parser) ParseErrors!*Ast.Statement {
        if (self.match(.Let) or self.match(.Var)) {
            const mutable = self.previous().Kind() == .Var;
            const keyword_span = self.previous().span();
            const name = try self.consumeIdentifier();
            const declared_type = if (self.match(.Colon)) try self.parseType() else null;
            try self.consume(.Equal);
            const initializer = try self.parseExpression();
            try self.consume(.Semicolon);
            return self.allocStatement(.{ .variable = .{
                .name = .{ .name = name.Literal(), .span = name.span() },
                .mutable = mutable,
                .declared_type = declared_type,
                .initializer = initializer,
                .span = keyword_span,
            } });
        }
        if (self.match(.Parallel)) {
            try self.consume(.For);
            return self.parseFor(true, self.previous().span());
        }
        if (self.match(.For)) return self.parseFor(false, self.previous().span());
        if (self.match(.If)) {
            const span = self.previous().span();
            const condition = try self.parseExpression();
            const then_block = try self.parseBlock();
            const else_block = if (self.match(.Else)) try self.parseBlock() else null;
            return self.allocStatement(.{ .conditional = .{
                .condition = condition,
                .then_block = then_block,
                .else_block = else_block,
                .span = span,
            } });
        }
        if (self.match(.Return)) {
            const value = if (self.check(.Semicolon)) null else try self.parseExpression();
            try self.consume(.Semicolon);
            return self.allocStatement(.{ .return_value = value });
        }
        const expression = try self.parseExpression();
        if (self.match(.Equal)) {
            const value = try self.parseExpression();
            try self.consume(.Semicolon);
            return self.allocStatement(.{ .assignment = .{ .target = expression, .value = value, .span = expressionSpan(expression) } });
        }
        try self.consume(.Semicolon);
        return self.allocStatement(.{ .expression = expression });
    }

    fn parseFor(self: *Parser, parallel: bool, span: Ast.Span) ParseErrors!*Ast.Statement {
        const index = try self.consumeIdentifier();
        try self.consume(.In);
        const start = try self.parseExpression();
        try self.consume(.DotDot);
        const end = try self.parseExpression();
        return self.allocStatement(.{ .loop = .{
            .index = .{ .name = index.Literal(), .span = index.span() },
            .start = start,
            .end = end,
            .parallel = parallel,
            .body = try self.parseBlock(),
            .span = span,
        } });
    }

    fn parseBlock(self: *Parser) ParseErrors!Ast.Block {
        try self.consume(.LeftBrace);
        const span = self.previous().span();
        var statements = try std.ArrayList(*Ast.Statement).initCapacity(self.allocator, 0);
        while (!self.check(.RightBrace)) {
            if (self.isAtEnd()) return ParseErrors.UnexpectedEOF;
            try statements.append(self.allocator, try self.parseStatement());
        }
        try self.consume(.RightBrace);
        return .{ .statements = try statements.toOwnedSlice(self.allocator), .span = span };
    }

    fn parseExpression(self: *Parser) ParseErrors!*Ast.Expression {
        return self.parseComparison();
    }

    fn parseComparison(self: *Parser) ParseErrors!*Ast.Expression {
        var expression = try self.parseTerm();
        while (true) {
            const operator: Ast.BinaryOperator = if (self.match(.EqualEqual)) .equal else if (self.match(.BangEqual)) .not_equal else if (self.match(.LeftAngleBracket)) .less else if (self.match(.LessEqual)) .less_equal else if (self.match(.RightAngleBracket)) .greater else if (self.match(.GreaterEqual)) .greater_equal else break;
            const right = try self.parseTerm();
            expression = try self.allocExpression(.{ .binary = .{ .left = expression, .operator = operator, .right = right, .span = expressionSpan(expression) } });
        }
        return expression;
    }

    fn parseTerm(self: *Parser) ParseErrors!*Ast.Expression {
        var expression = try self.parseFactor();
        while (true) {
            const operator: Ast.BinaryOperator = if (self.match(.Plus)) .add else if (self.match(.Minus)) .subtract else break;
            const right = try self.parseFactor();
            expression = try self.allocExpression(.{ .binary = .{ .left = expression, .operator = operator, .right = right, .span = expressionSpan(expression) } });
        }
        return expression;
    }

    fn parseFactor(self: *Parser) ParseErrors!*Ast.Expression {
        var expression = try self.parseUnary();
        while (true) {
            const operator: Ast.BinaryOperator = if (self.match(.Star)) .multiply else if (self.match(.Slash)) .divide else if (self.match(.Percent)) .remainder else break;
            const right = try self.parseUnary();
            expression = try self.allocExpression(.{ .binary = .{ .left = expression, .operator = operator, .right = right, .span = expressionSpan(expression) } });
        }
        return expression;
    }

    fn parseUnary(self: *Parser) ParseErrors!*Ast.Expression {
        if (self.match(.Minus) or self.match(.Bang)) {
            const token = self.previous();
            return self.allocExpression(.{ .unary = .{ .operator = if (token.Kind() == .Minus) .negate else .logical_not, .operand = try self.parseUnary(), .span = token.span() } });
        }
        return self.parsePostfix();
    }

    fn parsePostfix(self: *Parser) ParseErrors!*Ast.Expression {
        var expression = try self.parsePrimary();
        while (true) {
            if (self.match(.LeftParenthesis)) {
                const callee = switch (expression.*) {
                    .name => |name| name,
                    else => return ParseErrors.UnexpectedToken,
                };
                var arguments = try std.ArrayList(*Ast.Expression).initCapacity(self.allocator, 0);
                if (!self.check(.RightParenthesis)) {
                    while (true) {
                        try arguments.append(self.allocator, try self.parseExpression());
                        if (!self.match(.Comma)) break;
                    }
                }
                try self.consume(.RightParenthesis);
                expression = try self.allocExpression(.{ .call = .{
                    .callee = callee,
                    .arguments = try arguments.toOwnedSlice(self.allocator),
                    .span = callee.span,
                } });
                continue;
            }
            if (!self.match(.LeftSquareBracket)) break;
            var indices = try std.ArrayList(*Ast.Expression).initCapacity(self.allocator, 1);
            try indices.append(self.allocator, try self.parseExpression());
            while (self.match(.Comma)) try indices.append(self.allocator, try self.parseExpression());
            try self.consume(.RightSquareBracket);
            expression = try self.allocExpression(.{ .index = .{ .base = expression, .indices = try indices.toOwnedSlice(self.allocator), .span = expressionSpan(expression) } });
        }
        return expression;
    }

    fn parsePrimary(self: *Parser) ParseErrors!*Ast.Expression {
        const token = self.advance();
        return switch (token.Kind()) {
            .IntegerLiteral => self.allocExpression(.{ .integer = .{ .value = token.Literal(), .span = token.span() } }),
            .FloatLiteral => self.allocExpression(.{ .floating = .{ .value = token.Literal(), .span = token.span() } }),
            .True => self.allocExpression(.{ .boolean = .{ .value = true, .span = token.span() } }),
            .False => self.allocExpression(.{ .boolean = .{ .value = false, .span = token.span() } }),
            .Identifier => self.allocExpression(.{ .name = .{ .name = token.Literal(), .span = token.span() } }),
            .LeftParenthesis => expression: {
                const value = try self.parseExpression();
                try self.consume(.RightParenthesis);
                break :expression value;
            },
            else => ParseErrors.ExpectedExpression,
        };
    }

    fn allocExpression(self: *Parser, value: Ast.Expression) ParseErrors!*Ast.Expression {
        const expression = try self.allocator.create(Ast.Expression);
        expression.* = value;
        return expression;
    }

    fn allocStatement(self: *Parser, value: Ast.Statement) ParseErrors!*Ast.Statement {
        const statement = try self.allocator.create(Ast.Statement);
        statement.* = value;
        return statement;
    }

    fn parseOperation(self: *Parser) ParseErrors!Ast.Operation {
        if (self.match(.Map)) return .{ .map = try self.parseNamedDataParallelOperation() };
        if (self.match(.Reduce)) return .{ .reduce = try self.parseNamedDataParallelOperation() };
        if (self.match(.Matmul)) {
            const token = self.previous();
            return .{ .matmul = try self.parseDataParallelOperation(.{
                .name = token.Literal(),
                .span = token.span(),
            }, token.span()) };
        }
        if (self.match(.Stencil)) return .{ .stencil = try self.parseNamedDataParallelOperation() };
        return ParseErrors.ExpectedOperation;
    }

    fn parseNamedDataParallelOperation(self: *Parser) ParseErrors!Ast.DataParallelOperation {
        const operation_span = self.previous().span();
        const operator = try self.consumeIdentifier();
        return self.parseDataParallelOperation(.{
            .name = operator.Literal(),
            .span = operator.span(),
        }, operation_span);
    }

    fn parseDataParallelOperation(
        self: *Parser,
        operator: Ast.NameRef,
        operation_span: Ast.Span,
    ) ParseErrors!Ast.DataParallelOperation {
        try self.consume(.LeftParenthesis);
        var inputs = try std.ArrayList(Ast.NameRef).initCapacity(self.allocator, 1);
        const first = try self.consumeIdentifier();
        try inputs.append(self.allocator, .{ .name = first.Literal(), .span = first.span() });
        while (self.match(.Comma)) {
            const input = try self.consumeIdentifier();
            try inputs.append(self.allocator, .{ .name = input.Literal(), .span = input.span() });
        }
        try self.consume(.RightParenthesis);
        try self.consume(.Arrow);
        const output = try self.consumeIdentifier();

        return .{
            .inputs = try inputs.toOwnedSlice(self.allocator),
            .operator = operator,
            .output = .{ .name = output.Literal(), .span = output.span() },
            .span = operation_span,
        };
    }

    fn parsePipeline(self: *Parser) ParseErrors!Ast.PipelineDeclaration {
        const name = try self.consumeIdentifier();
        try self.consume(.LeftBrace);
        if (self.check(.RightBrace)) return ParseErrors.EmptyPipeline;

        var chains = try std.ArrayList(Ast.PipelineChain).initCapacity(self.allocator, 1);
        while (!self.check(.RightBrace)) {
            var steps = try std.ArrayList(Ast.NameRef).initCapacity(self.allocator, 1);
            const first = try self.consumeIdentifier();
            try steps.append(self.allocator, .{ .name = first.Literal(), .span = first.span() });

            while (self.match(.Arrow)) {
                const step = try self.consumeIdentifier();
                try steps.append(self.allocator, .{ .name = step.Literal(), .span = step.span() });
            }
            try chains.append(self.allocator, .{ .steps = try steps.toOwnedSlice(self.allocator) });
            if (self.match(.Semicolon)) {
                while (self.match(.Semicolon)) {}
                continue;
            }
            if (!self.check(.RightBrace)) return ParseErrors.UnexpectedToken;
        }
        try self.consume(.RightBrace);

        return .{ .name = name.Literal(), .span = name.span(), .chains = try chains.toOwnedSlice(self.allocator) };
    }

    fn parseParameters(self: *Parser) ParseErrors![]Ast.Parameter {
        var params = try std.ArrayList(Ast.Parameter).initCapacity(self.allocator, 0);
        while (!self.check(.RightParenthesis)) {
            const name = try self.consumeIdentifier();
            try self.consume(.Colon);
            const type_expr = try self.parseType();
            try params.append(self.allocator, .{
                .name = name.Literal(),
                .span = name.span(),
                .type_expr = type_expr,
                .shape = try self.parseShape(type_expr),
            });
            if (!self.match(.Comma) and !self.check(.RightParenthesis)) return ParseErrors.UnexpectedToken;
        }
        return params.toOwnedSlice(self.allocator);
    }

    fn parseNamedValue(self: *Parser) ParseErrors!Ast.Parameter {
        const name = try self.consumeIdentifier();
        try self.consume(.Colon);
        const type_expr = try self.parseType();
        return .{
            .name = name.Literal(),
            .span = name.span(),
            .type_expr = type_expr,
            .shape = try self.parseShape(type_expr),
        };
    }

    fn parseType(self: *Parser) ParseErrors!Ast.TypeExpression {
        const token = self.advance();
        return switch (token.Kind()) {
            .String => .{ .scalar = .string },
            .Bool => .{ .scalar = .bool },
            .I8 => .{ .scalar = .i8 },
            .I16 => .{ .scalar = .i16 },
            .I32 => .{ .scalar = .i32 },
            .I64 => .{ .scalar = .i64 },
            .U16 => .{ .scalar = .u16 },
            .F32 => .{ .scalar = .f32 },
            .F16 => .{ .scalar = .f16 },
            .F64 => .{ .scalar = .f64 },
            .U8 => .{ .scalar = .u8 },
            .U32 => .{ .scalar = .u32 },
            .U64 => .{ .scalar = .u64 },
            .Array => try self.parseContainerType(.array),
            .Matrix => try self.parseContainerType(.matrix),
            else => ParseErrors.ExpectedType,
        };
    }

    fn parseShape(self: *Parser, type_expr: Ast.TypeExpression) ParseErrors!Ast.Shape {
        return switch (type_expr) {
            .scalar => .scalar,
            .array => if (self.match(.LeftSquareBracket)) shape: {
                const dimension = try self.parseDimension();
                try self.consume(.RightSquareBracket);
                break :shape .{ .array = dimension };
            } else .dynamic_array,
            .matrix => if (self.match(.LeftSquareBracket)) shape: {
                const rows = try self.parseDimension();
                try self.consume(.Comma);
                const columns = try self.parseDimension();
                try self.consume(.RightSquareBracket);
                break :shape .{ .matrix = .{ .rows = rows, .columns = columns } };
            } else .dynamic_matrix,
        };
    }

    fn parseDimension(self: *Parser) ParseErrors!Ast.Dimension {
        const token = self.advance();
        return switch (token.Kind()) {
            .IntegerLiteral => .{ .constant = std.fmt.parseUnsigned(u64, token.Literal(), 10) catch
                return ParseErrors.ExpectedDimension },
            .Identifier => .{ .symbolic = token.Literal() },
            else => ParseErrors.ExpectedDimension,
        };
    }

    fn parseContainerType(self: *Parser, comptime container: enum { array, matrix }) ParseErrors!Ast.TypeExpression {
        try self.consume(.LeftAngleBracket);
        const child = try self.allocator.create(Ast.TypeExpression);
        child.* = try self.parseType();
        try self.consume(.RightAngleBracket);
        return switch (container) {
            .array => .{ .array = child },
            .matrix => .{ .matrix = child },
        };
    }

    fn parsePlacement(self: *Parser) ?Ast.Placement {
        if (self.match(.OnCPU)) return .{ .explicit = .cpu };
        if (self.match(.OnGPU)) return .{ .explicit = .gpu };
        if (self.match(.OnAuto)) return .automatic;
        return null;
    }

    fn consumeIdentifier(self: *Parser) ParseErrors!Token {
        const token = self.advance();
        return switch (token.Kind()) {
            .Identifier => token,
            else => ParseErrors.ExpectedIdentifier,
        };
    }

    fn consume(self: *Parser, expected: TokenKind) ParseErrors!void {
        if (!self.match(expected)) return ParseErrors.UnexpectedToken;
    }

    fn match(self: *Parser, expected: TokenKind) bool {
        if (!self.check(expected)) return false;
        _ = self.advance();
        return true;
    }

    fn check(self: *const Parser, expected: TokenKind) bool {
        if (self.isAtEnd()) return std.meta.activeTag(expected) == .EOF;
        return std.meta.activeTag(self.peek().Kind()) == std.meta.activeTag(expected);
    }

    fn advance(self: *Parser) Token {
        const token = self.peek();
        if (!self.isAtEnd()) self.current += 1;
        return token;
    }

    fn peek(self: *const Parser) Token {
        return self.tokens.items[self.current];
    }

    fn previous(self: *const Parser) Token {
        return self.tokens.items[self.current - 1];
    }

    fn isAtEnd(self: *const Parser) bool {
        return self.current >= self.tokens.items.len or self.tokens.items[self.current].Kind() == .EOF;
    }
};

const testing = std.testing;

test "Parser parses a schedulable task body" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const source = "task vec_add(x: array<f32>, y: array<f32>) -> output: array<f32> @gpu { map add(x, y) -> output; }";
    const lexer = try Lexer.init(allocator, source);
    const parser = try Parser.init(allocator, lexer);
    const program = try parser.parse();

    const task = program.declarations[0].task;
    try testing.expectEqualStrings("vec_add", task.name);
    try testing.expectEqual(@as(usize, 2), task.params.len);
    try testing.expectEqual(@as(usize, 1), task.operations.len);
    try testing.expectEqualStrings("output", task.output.?.name);
    try testing.expectEqual(@as(usize, 2), task.operations[0].map.inputs.len);
    try testing.expect(task.placement.explicit == .gpu);
}

test "Parser builds structured programmable kernel statements" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const source =
        "task saxpy(x: array<f32>[n], y: array<f32>[n], a: f32) -> output: array<f32>[n] @auto { " ++
        "parallel for i in 0..n { let scaled: f32 = a * x[i]; if scaled > 0.0 { output[i] = scaled + y[i]; } else { output[i] = y[i]; } } }";
    const lexer = try Lexer.init(allocator, source);
    const parser = try Parser.init(allocator, lexer);
    const program = try parser.parse();
    const task = program.declarations[0].task;
    try testing.expectEqual(@as(usize, 0), task.operations.len);
    try testing.expect(task.body != null);
    try testing.expectEqual(@as(usize, 1), task.body.?.statements.len);
    const loop = task.body.?.statements[0].loop;
    try testing.expect(loop.parallel);
    try testing.expectEqualStrings("i", loop.index.name);
    try testing.expectEqual(@as(usize, 2), loop.body.statements.len);
}

test "Parser builds pure function declarations and call expressions" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const lexer = try Lexer.init(
        arena.allocator(),
        "fn positive(value: f32) -> f32 { if value > 0.0 { return value; } else { return 0.0; } } " ++
            "task apply(x: array<f32>[n]) -> out: array<f32>[n] { parallel for i in 0..n { out[i] = positive(x[i]); } }",
    );
    const parser = try Parser.init(arena.allocator(), lexer);
    const program = try parser.parse();
    try testing.expectEqual(@as(usize, 2), program.declarations.len);
    try testing.expectEqualStrings("positive", program.declarations[0].function.name);
    const assignment = program.declarations[1].task.body.?.statements[0].loop.body.statements[0].assignment;
    try testing.expectEqualStrings("positive", assignment.value.call.callee.name);
    try testing.expectEqual(@as(usize, 1), assignment.value.call.arguments.len);
}

test "Parser preserves symbolic array and matrix dimensions" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const source = "task shapes(a: array<i32>[n], b: matrix<f16>[32, k]) @cpu {}";
    const lexer = try Lexer.init(allocator, source);
    const parser = try Parser.init(allocator, lexer);
    const program = try parser.parse();
    const task = program.declarations[0].task;
    try testing.expectEqualStrings("n", task.params[0].shape.array.symbolic);
    try testing.expectEqual(@as(u64, 32), task.params[1].shape.matrix.rows.constant);
    try testing.expectEqualStrings("k", task.params[1].shape.matrix.columns.symbolic);
    try testing.expect(task.params[0].type_expr.array.*.scalar == .i32);
    try testing.expect(task.params[1].type_expr.matrix.*.scalar == .f16);
}

test "Parser recognizes first-class matrix multiplication" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const source = "task multiply(a: matrix<f32>[m,k], b: matrix<f32>[k,n]) -> out: matrix<f32>[m,n] { matmul(a,b) -> out; }";
    const lexer = try Lexer.init(allocator, source);
    const parser = try Parser.init(allocator, lexer);
    const program = try parser.parse();
    const operation = program.declarations[0].task.operations[0].matmul;
    try testing.expectEqual(@as(usize, 2), operation.inputs.len);
    try testing.expectEqualStrings("matmul", operation.operator.name);
    try testing.expectEqualStrings("out", operation.output.name);
}

test "Parser parses a linear pipeline" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const source = "pipeline vector_addition { load_a -> load_b -> vec_add -> save }";
    const lexer = try Lexer.init(allocator, source);
    const parser = try Parser.init(allocator, lexer);
    const program = try parser.parse();

    const pipeline = program.declarations[0].pipeline;
    try testing.expectEqual(@as(usize, 1), pipeline.chains.len);
    try testing.expectEqual(@as(usize, 4), pipeline.chains[0].steps.len);
    try testing.expectEqualStrings("vec_add", pipeline.chains[0].steps[2].name);
}

test "Parser parses branching pipeline chains" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const lexer = try Lexer.init(arena.allocator(), "pipeline fork_join { source -> left -> join; source -> right -> join; join -> save; }");
    const parser = try Parser.init(arena.allocator(), lexer);
    const program = try parser.parse();
    const pipeline = program.declarations[0].pipeline;
    try testing.expectEqual(@as(usize, 3), pipeline.chains.len);
    try testing.expectEqualStrings("right", pipeline.chains[1].steps[1].name);
}
