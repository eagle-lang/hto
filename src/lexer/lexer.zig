const std = @import("std");
const log = std.log.scoped(.lexer);

const tokens = @import("../tokens/tokens.zig");

const Token = tokens.Token;
const TokenKind = tokens.TokenKind;
const TokenErrors = tokens.TokenErrors;

pub const Lexer = struct {
    /// the source code being scanned
    _source: []u8,

    /// current position in source
    _position: u64,

    /// list of all scanned tokens
    _tokens: std.ArrayList(Token),

    /// memory allocator
    _allocator: std.mem.Allocator,

    /// span tracking for error reporting
    _span: struct { line: u64, column: u64 },

    /// Init initializes the lexer with source code
    pub fn init(allocator: std.mem.Allocator, input: []u8) !*Lexer {
        const lexer = try allocator.create(Lexer);
        const list = try std.ArrayList(Token).initCapacity(allocator, 0);

        lexer.* = .{
            ._source = input,
            ._position = 0,
            ._tokens = list,
            ._allocator = allocator,
            ._span = .{ .line = 0, .column = 0 },
        };

        return lexer;
    }

    /// Scan produces tokens of type `Token` from the input source
    pub fn scan(self: *Lexer) TokenErrors!std.ArrayList(Token) {
        while (!self._is_at_end()) {
            const current = self._source[self._position];

            switch (current) {
                ' ', '\n', '\t', '\r' => {
                    self._next();
                    continue;
                },
                '}' => try self._add_token(.RightBrace, "}"),
                '{' => try self._add_token(.LeftBrace, "{"),
                '<' => try self._add_token(.LeftAngleBracket, "<"),
                '>' => try self._add_token(.RightAngleBracket, ">"),
                ':' => try self._add_token(.Colon, ":"),
                '(' => try self._add_token(.LeftParenthesis, "("),
                ')' => try self._add_token(.RightParenthesis, ")"),
                '-' => {
                    if (self._peek() == '>') {
                        self._next();
                        try self._add_token(.Arrow, "->");
                    }
                },
                '0'...'9' => {
                    const digits = try self._scan_digits();
                    try self._add_token(.Number, digits);
                },
                'a'...'z', '@' => {
                    const raw = try self._scan_letters();
                    const kind = TokenKind.FromStr(raw) orelse TokenKind{ .Identifier = raw };
                    try self._add_token(kind, raw);
                    continue;
                },
                else => {
                    log.err("unexpected character: '{c}'", .{current});
                    return TokenErrors.UnexpectedCharacter;
                },
            }

            self._next();
        }

        try self._add_token(.EOF, "0xHTO");
        return self._tokens;
    }

    pub fn close(self: *Lexer) void {
        self._tokens.deinit(self._allocator);
    }

    fn _is_at_end(self: *const Lexer) bool {
        return self._position >= self._source.len;
    }

    fn _scan_digits(self: *Lexer) std.mem.Allocator.Error![]u8 {
        const start = self._position;

        while (!self._is_at_end() and std.ascii.isDigit(self._source[self._position])) {
            self._next();
        }

        return self._source[start..self._position];
    }

    fn _scan_letters(self: *Lexer) std.mem.Allocator.Error![]u8 {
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
        const token = Token.Init(kind, raw);
        try self._tokens.append(self._allocator, token);
    }

    fn _next(self: *Lexer) void {
        if (self._position < self._source.len) {
            self._position += 1;
        }
    }

    fn _peek(self: *const Lexer) u8 {
        if (self._position + 1 >= self._source.len) {
            return 0;
        }
        return self._source[self._position + 1];
    }
};

const testing = std.testing;

test "Lexer - It initializes correctly" {
    const source =
        \\ task load(path: str) -> matrix<u8> {
        \\ }
    ;
    const lex = try Lexer.init(std.testing.allocator_instance.allocator(), source);
    try testing.expect(lex != null);
    lex.close();
}

test "Lexer - scans successfully and escapes whitespace" {
    const source =
        \\ task stencil(image: matrix<f32>) {
        \\  map(image) -> reduce
        \\}
    ;
    const lex = try Lexer.init(std.testing.allocator_instance.allocator(), source);
    const output = try lex.scan();
    try testing.expect(output.items.len > 0);
}
