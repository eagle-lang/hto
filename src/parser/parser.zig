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
    InvalidShape,
    EmptyPipeline,
    UnexpectedEOF,
    UnexpectedToken,
    OutOfMemory,
};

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
            } else if (self.match(.Pipeline)) {
                try declarations.append(self.allocator, .{ .pipeline = try self.parsePipeline() });
            } else {
                return ParseErrors.ExpectedDeclaration;
            }
        }

        return .{ .declarations = try declarations.toOwnedSlice(self.allocator) };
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
        while (!self.check(.RightBrace)) {
            if (self.isAtEnd()) return ParseErrors.UnexpectedEOF;
            try operations.append(self.allocator, try self.parseOperation());
            _ = self.match(.Semicolon);
        }
        try self.consume(.RightBrace);

        return .{
            .name = name.Literal(),
            .span = task_span,
            .params = params,
            .output = output,
            .placement = placement,
            .operations = try operations.toOwnedSlice(self.allocator),
        };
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
