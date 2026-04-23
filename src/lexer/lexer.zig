const std = @import("std");
const log = std.log.scoped(.lexer);

const tokens = @import("../tokens/tokens.zig");

const Token = tokens.Token;
const TokenKind = tokens.TokenKind;
const TokenErrors = tokens.TokenErrors;

pub const Lexer = struct {
    /// the source code being scanned
    source: []u8,

    /// current position in source
    position: u64,

    /// list of all scanned tokens
    tokens: std.ArrayList(Token),

    /// memory allocator
    allocator: std.mem.Allocator,

    /// span tracking for error reporting
    span: struct { line: u32, column: u64 },

    /// Init initializes the lexer with source code
    pub fn init(allocator: std.mem.Allocator, input: []u8) !*Lexer {
        const lexer = try allocator.create(Lexer);
        const list = try std.ArrayList(Token).initCapacity(allocator, 0);

        lexer.* = .{
            .source = input,
            .position = 0,
            .tokens = list,
            .allocator = allocator,
            .span = .{ .line = 0, .column = 0 },
        };

        return lexer;
    }

    /// Scan produces tokens of type `Token` from the input source
    pub fn scan(self: *Lexer) TokenErrors!std.ArrayList(Token) {
        while (!self.is_at_end()) {
            const current = self.source[self.position];

            switch (current) {
                ' ', '\n', '\t', '\r' => {
                    self.next();
                    continue;
                },
                '}' => try self.add_token(.RightBrace, "}"),
                '{' => try self.add_token(.LeftBrace, "{"),
                '<' => try self.add_token(.LeftAngleBracket, "<"),
                '>' => try self.add_token(.RightAngleBracket, ">"),
                ':' => try self.add_token(.Colon, ":"),
                '(' => try self.add_token(.LeftParenthesis, "("),
                ')' => try self.add_token(.RightParenthesis, ")"),
                '-' => {
                    if (self.peek() == '>') {
                        self.next();
                        try self.add_token(.Arrow, "->");
                    }
                },
                '0'...'9' => {
                    const digits = try self.scan_digits();
                    try self.add_token(.Number, digits);
                },
                'a'...'z', '@' => {
                    const raw = try self.scan_letters();
                    const kind = TokenKind.FromStr(raw) orelse TokenKind{ .Identifier = raw };
                    try self.add_token(kind, raw);
                    continue;
                },
                else => {
                    log.err("unexpected character: '{c}'", .{current});
                    return TokenErrors.UnexpectedCharacter;
                },
            }

            self.next();
        }

        try self.add_token(.EOF, "0xHTO");
        return self.tokens;
    }

    pub fn close(self: *Lexer) void {
        self.tokens.deinit(self.allocator);
    }

    fn is_at_end(self: *const Lexer) bool {
        return self.position >= self.source.len;
    }

    fn scan_digits(self: *Lexer) std.mem.Allocator.Error![]u8 {
        const start = self.position;

        while (!self.is_at_end() and std.ascii.isDigit(self.source[self.position])) {
            self.next();
        }

        return self.source[start..self.position];
    }

    fn scan_letters(self: *Lexer) std.mem.Allocator.Error![]u8 {
        const start = self.position;

        while (!self.is_at_end() and self.is_letter(self.source[self.position])) {
            self.next();
        }

        return self.source[start..self.position];
    }

    fn is_letter(_: *const Lexer, val: u8) bool {
        return !std.ascii.isWhitespace(val) and
            ((std.ascii.isAlphanumeric(val) or
              std.ascii.isDigit(val)) or
             (val == '@' or val == '_'));
    }

    fn add_token(self: *Lexer, kind: TokenKind, raw: []const u8) !void {
        const token = Token.Init(kind, raw);
        try self.tokens.append(self.allocator, token);
    }

    fn next(self: *Lexer) void {
        if (self.position < self.source.len) {
            self.position += 1;
        }
    }

    fn peek(self: *const Lexer) u8 {
        if (self.position + 1 >= self.source.len) {
            return 0;
        }
        return self.source[self.position + 1];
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
