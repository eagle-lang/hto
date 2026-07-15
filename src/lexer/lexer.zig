const std = @import("std");

const tokens = @import("../tokens/tokens.zig");

const Token = tokens.Token;
const TokenKind = tokens.TokenKind;
const TokenErrors = tokens.TokenErrors;

pub const Lexer = struct {
    /// the source code being scanned
    _source: []const u8,

    /// current position in source
    _position: u64,

    /// list of all scanned tokens
    _tokens: std.ArrayList(Token),

    /// memory allocator
    _allocator: std.mem.Allocator,

    /// span tracking for error reporting
    _line: usize,
    _column: usize,

    /// Init initializes the lexer with source code
    pub fn init(allocator: std.mem.Allocator, input: []const u8) !*Lexer {
        const lexer = try allocator.create(Lexer);
        const list = try std.ArrayList(Token).initCapacity(allocator, 0);

        lexer.* = .{
            ._source = input,
            ._position = 0,
            ._tokens = list,
            ._allocator = allocator,
            ._line = 1,
            ._column = 1,
        };

        return lexer;
    }

    /// Scan produces tokens of type `Token` from the input source
    pub fn scan(self: *Lexer) TokenErrors!std.ArrayList(Token) {
        while (!self._is_at_end()) {
            const current = self._source[self._position];

            switch (current) {
                ' ', '\t', '\r' => {
                    self._next();
                    continue;
                },
                '\n' => {
                    self._next_line();
                    continue;
                },
                '#' => {
                    // Comments run to the end of the line and are intentionally
                    // omitted from the parser's token stream.
                    while (!self._is_at_end() and self._source[self._position] != '\n') self._next();
                    continue;
                },
                '}' => try self._add_token(.RightBrace, "}"),
                '{' => try self._add_token(.LeftBrace, "{"),
                '<' => if (self._peek() == '=') try self._add_two_character_token(.LessEqual, "<=") else try self._add_token(.LeftAngleBracket, "<"),
                '>' => if (self._peek() == '=') try self._add_two_character_token(.GreaterEqual, ">=") else try self._add_token(.RightAngleBracket, ">"),
                ']' => try self._add_token(.RightSquareBracket, "]"),
                '[' => try self._add_token(.LeftSquareBracket, "["),
                ':' => try self._add_token(.Colon, ":"),
                ',' => try self._add_token(.Comma, ","),
                ';' => try self._add_token(.Semicolon, ";"),
                '+' => try self._add_token(.Plus, "+"),
                '*' => try self._add_token(.Star, "*"),
                '/' => try self._add_token(.Slash, "/"),
                '%' => try self._add_token(.Percent, "%"),
                '=' => if (self._peek() == '=') try self._add_two_character_token(.EqualEqual, "==") else try self._add_token(.Equal, "="),
                '!' => if (self._peek() == '=') try self._add_two_character_token(.BangEqual, "!=") else try self._add_token(.Bang, "!"),
                '.' => if (self._peek() == '.') try self._add_two_character_token(.DotDot, "..") else return TokenErrors.UnexpectedCharacter,
                '(' => try self._add_token(.LeftParenthesis, "("),
                ')' => try self._add_token(.RightParenthesis, ")"),
                '-' => {
                    if (self._peek() == '>') {
                        self._next();
                        try self._add_token_at(.Arrow, "->", self._position - 1, self._column - 1);
                    } else {
                        try self._add_token(.Minus, "-");
                    }
                },
                '0'...'9' => {
                    const number = self._scan_number();
                    try self._add_scanned_token(if (std.mem.indexOfScalar(u8, number, '.') != null) .FloatLiteral else .IntegerLiteral, number);
                    continue;
                },
                'a'...'z', 'A'...'Z', '_', '@' => {
                    const raw = self._scan_letters();
                    const kind = TokenKind.FromStr(raw) orelse TokenKind{ .Identifier = raw };
                    try self._add_scanned_token(kind, raw);
                    continue;
                },
                else => {
                    return TokenErrors.UnexpectedCharacter;
                },
            }

            self._next();
        }

        try self._add_token(.EOF, "");
        return self._tokens;
    }

    pub fn close(self: *Lexer) void {
        self._tokens.deinit(self._allocator);
        self._allocator.destroy(self);
    }

    fn _is_at_end(self: *const Lexer) bool {
        return self._position >= self._source.len;
    }

    fn _scan_number(self: *Lexer) []const u8 {
        const start = self._position;

        while (!self._is_at_end() and std.ascii.isDigit(self._source[self._position])) {
            self._next();
        }

        // A decimal point belongs to a number only when it is followed by a
        // digit. This keeps the range operator in `0..n` unambiguous.
        if (!self._is_at_end() and self._source[self._position] == '.' and
            self._position + 1 < self._source.len and std.ascii.isDigit(self._source[self._position + 1]))
        {
            self._next();
            while (!self._is_at_end() and std.ascii.isDigit(self._source[self._position])) self._next();
        }

        return self._source[start..self._position];
    }

    fn _add_two_character_token(self: *Lexer, kind: TokenKind, raw: []const u8) !void {
        const start = self._position;
        const column = self._column;
        self._next();
        try self._add_token_at(kind, raw, start, column);
    }

    fn _scan_letters(self: *Lexer) []const u8 {
        const start = self._position;

        while (!self._is_at_end() and self._is_letter(self._source[self._position])) {
            self._next();
        }

        return self._source[start..self._position];
    }

    fn _is_letter(_: *const Lexer, val: u8) bool {
        return !std.ascii.isWhitespace(val) and
            ((std.ascii.isAlphanumeric(val) or
                std.ascii.isDigit(val)) or
                (val == '@' or val == '_'));
    }

    fn _add_token(self: *Lexer, kind: TokenKind, raw: []const u8) !void {
        try self._add_token_at(kind, raw, self._position, self._column);
    }

    fn _add_scanned_token(self: *Lexer, kind: TokenKind, raw: []const u8) !void {
        try self._add_token_at(kind, raw, self._position - raw.len, self._column - raw.len);
    }

    fn _add_token_at(self: *Lexer, kind: TokenKind, raw: []const u8, start: usize, column: usize) !void {
        const token = Token.init(kind, raw, .{
            .start = start,
            .end = start + raw.len,
            .line = self._line,
            .column = column,
        });
        try self._tokens.append(self._allocator, token);
    }

    fn _next(self: *Lexer) void {
        if (self._position < self._source.len) {
            self._position += 1;
            self._column += 1;
        }
    }

    fn _next_line(self: *Lexer) void {
        if (self._position < self._source.len) self._position += 1;
        self._line += 1;
        self._column = 1;
    }

    fn _peek(self: *const Lexer) u8 {
        if (self._position + 1 >= self._source.len) {
            return 0;
        }
        return self._source[self._position + 1];
    }
};

const testing = std.testing;

fn expectToken(token: Token, expected_kind: TokenKind, expected_literal: []const u8) !void {
    try testing.expectEqualStrings(expected_literal, token.Literal());
    try testing.expectEqual(std.meta.activeTag(expected_kind), std.meta.activeTag(token.Kind()));

    switch (expected_kind) {
        .Identifier => |expected| switch (token.Kind()) {
            .Identifier => |actual| try testing.expectEqualStrings(expected, actual),
            else => unreachable,
        },
        else => {},
    }
}

test "Lexer - It initializes correctly" {
    const source =
        \\ task load(path: string) -> image: matrix<u8> {
        \\ }
    ;
    const lex = try Lexer.init(std.testing.allocator_instance.allocator(), source);
    lex.close();
}

test "Lexer - scans successfully and escapes whitespace" {
    const source =
        \\ task stencil(image: matrix<f32>) {
        \\  map identity(image) -> output
        \\}
    ;
    const lex = try Lexer.init(std.testing.allocator_instance.allocator(), source);
    const output = try lex.scan();
    try testing.expect(output.items.len > 0);
    lex.close();
}

test "Lexer - scans punctuation and EOF token" {
    const source = "{ } < > : ( ) ->";
    const lex = try Lexer.init(std.testing.allocator_instance.allocator(), source);
    const output = try lex.scan();

    try testing.expectEqual(@as(usize, 9), output.items.len);
    try expectToken(output.items[0], .LeftBrace, "{");
    try expectToken(output.items[1], .RightBrace, "}");
    try expectToken(output.items[2], .LeftAngleBracket, "<");
    try expectToken(output.items[3], .RightAngleBracket, ">");
    try expectToken(output.items[4], .Colon, ":");
    try expectToken(output.items[5], .LeftParenthesis, "(");
    try expectToken(output.items[6], .RightParenthesis, ")");
    try expectToken(output.items[7], .Arrow, "->");
    try expectToken(output.items[8], .EOF, "");

    lex.close();
}

test "Lexer - scans keywords, portable scalar names, and device directives" {
    const source = "task pipeline matrix array string bool i8 i16 i32 i64 u8 u16 u32 u64 f16 f32 f64 @gpu @cpu @auto map reduce matmul return";
    const lex = try Lexer.init(std.testing.allocator_instance.allocator(), source);
    const output = try lex.scan();

    try testing.expectEqual(@as(usize, 25), output.items.len);
    try expectToken(output.items[0], .Task, "task");
    try expectToken(output.items[1], .Pipeline, "pipeline");
    try expectToken(output.items[2], .Matrix, "matrix");
    try expectToken(output.items[3], .Array, "array");
    try expectToken(output.items[4], .String, "string");
    try expectToken(output.items[5], .Bool, "bool");
    try expectToken(output.items[6], .I8, "i8");
    try expectToken(output.items[7], .I16, "i16");
    try expectToken(output.items[8], .I32, "i32");
    try expectToken(output.items[9], .I64, "i64");
    try expectToken(output.items[10], .U8, "u8");
    try expectToken(output.items[11], .U16, "u16");
    try expectToken(output.items[12], .U32, "u32");
    try expectToken(output.items[13], .U64, "u64");
    try expectToken(output.items[14], .F16, "f16");
    try expectToken(output.items[15], .F32, "f32");
    try expectToken(output.items[16], .F64, "f64");
    try expectToken(output.items[17], .OnGPU, "@gpu");
    try expectToken(output.items[18], .OnCPU, "@cpu");
    try expectToken(output.items[19], .OnAuto, "@auto");
    try expectToken(output.items[20], .Map, "map");
    try expectToken(output.items[21], .Reduce, "reduce");
    try expectToken(output.items[22], .Matmul, "matmul");
    try expectToken(output.items[23], .Return, "return");
    try expectToken(output.items[24], .EOF, "");

    lex.close();
}

test "Lexer - scans stencil keyword and identifiers with underscores or digits" {
    const source = "stencil image_2 load_task";
    const lex = try Lexer.init(std.testing.allocator_instance.allocator(), source);
    const output = try lex.scan();

    try testing.expectEqual(@as(usize, 4), output.items.len);
    try expectToken(output.items[0], .Stencil, "stencil");
    try expectToken(output.items[1], .{ .Identifier = "image_2" }, "image_2");
    try expectToken(output.items[2], .{ .Identifier = "load_task" }, "load_task");
    try expectToken(output.items[3], .EOF, "");

    lex.close();
}

test "Lexer - scans programmable kernel punctuation, control flow, and decimals" {
    const source = "parallel for i in 0..n { let x: f32 = 1.5 * input[i] + 2; if x >= 0.0 { output[i] = x; } else { output[i] = -x; } }";
    const lex = try Lexer.init(std.testing.allocator_instance.allocator(), source);
    const output = try lex.scan();
    defer lex.close();

    try expectToken(output.items[0], .Parallel, "parallel");
    try expectToken(output.items[1], .For, "for");
    try expectToken(output.items[3], .In, "in");
    try expectToken(output.items[5], .DotDot, "..");
    var saw_float = false;
    var saw_greater_equal = false;
    var saw_minus = false;
    for (output.items) |token| switch (token.Kind()) {
        .FloatLiteral => saw_float = true,
        .GreaterEqual => saw_greater_equal = true,
        .Minus => saw_minus = true,
        else => {},
    };
    try testing.expect(saw_float and saw_greater_equal and saw_minus);
}

test "Lexer - scans integer literals as number tokens" {
    const source = "0 42 1024";
    const lex = try Lexer.init(std.testing.allocator_instance.allocator(), source);
    const output = try lex.scan();

    try testing.expectEqual(@as(usize, 4), output.items.len);
    try expectToken(output.items[0], .IntegerLiteral, "0");
    try expectToken(output.items[1], .IntegerLiteral, "42");
    try expectToken(output.items[2], .IntegerLiteral, "1024");
    try expectToken(output.items[3], .EOF, "");

    lex.close();
}

test "Lexer - reports unexpected characters" {
    const source = "task $bad";
    const lex = try Lexer.init(std.testing.allocator_instance.allocator(), source);
    try testing.expectError(TokenErrors.UnexpectedCharacter, lex.scan());

    lex.close();
}
