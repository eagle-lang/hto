const std = @import("std");
const log = std.log.scoped(.lexer);

const tokens = @import("../tokens/tokens.zig");

const Token = tokens.Token;
const TokenKind = tokens.TokenKind;
const TokenErrors = tokens.TokenErrors;

pub const Lexer = struct {
    /// this is the source code
    _source: []u8,

    /// current cursors tracking
    _currCursor: u64,

    /// next cursor for peeking
    _nextCursor: u64,

    /// list of all scanned tokens
    _tokens: std.ArrayList(Token),

    /// memory allocator for handling all memory
    _allocator: std.mem.Allocator,

    span: struct { line: u32, column: u64 },

    /// Init initializes the lexer and accepts in the source code
    pub fn Init(allocator: std.mem.Allocator, input: []u8) !*Lexer {
        const lexer = try allocator.create(Lexer);
        const list = try std.ArrayList(Token).initCapacity(allocator, 0);

        lexer.* = .{ ._source = input, ._currCursor = 0, ._nextCursor = 1, ._tokens = list, ._allocator = allocator, .span = .{
            .line = 0,
            .column = 0,
        } };

        return lexer;
    }

    /// Scan produces tokens of type `Token` from the input source
    pub fn Scan(self: *Lexer) TokenErrors!std.ArrayList(Token) {
        while (!self.is_at_the_end()) {
            const val = self._source[self._currCursor];
            try switch (val) {
                ' ',
                '\n',
                '\t',
                => {
                    self.next();
                    continue;
                },
                '}' => self.add_token(.RightBrace, "}"),
                '{' => self.add_token(.LeftBrace, "{"),
                '<' => self.add_token(.LeftAngleBracket, "<"),
                '>' => self.add_token(.RightAngleBracket, ">"),
                ':' => self.add_token(.Colon, ":"),
                '(' => self.add_token(.RightParenthesis, ")"),
                ')' => self.add_token(.LeftParenthesis, "("),
                '-' => {
                    if (self.peek() == '>') {
                        self.add_token(.Arrow, "->") catch |err| switch (err) {
                            error.OutOfMemory => {
                                log.err("error parsing arrow expected={s} got={c} error={any}\n", .{ "->", self.peek(), err });
                                return TokenErrors.OutOfMemory;
                            },
                        };
                    }
                },
                '0'...'9' => {
                    const digits = self.scan_digits();
                    self.add_token(.Number, digits) catch |err| switch (err) {
                        error.OutOfMemory => {
                            log.err("error parsing arrow expected={s} got={c} error={any}\n", .{ TokenKind.Symbol(.Number), self.peek(), err }); //TODO:
                            return TokenErrors.OutOfMemory;
                        },
                    };
                },
                // scan letters and device hints '@'
                'a'...'z', '@' => {
                    // extract string characters or keywords
                    const raw = self.scan_letters() catch |err| switch (err) {
                        error.OutOfMemory => {
                            log.err("error parsing strings expected={s} got={c} error={any}\n", .{ TokenKind.Symbol(.String), self.peek(), err });
                            return TokenErrors.OutOfMemory;
                        },
                    };

                    // get the kind of token from the scanned string
                    var kind = TokenKind.FromStr(raw);
                    if (kind == null) {
                        kind = TokenKind{ .Identifier = raw };
                    }

                    // add token to list and mark it as a string
                    self.add_token(kind.?, raw) catch |err| switch (err) {
                        error.OutOfMemory => {
                            log.err("error adding token to token list. error={}\n", .{err});
                            return TokenErrors.OutOfMemory;
                        },
                    };
                    continue;
                },
                else => |v| {
                    log.err("val={c}\n", .{v});
                    return TokenErrors.UnexpectedCharacter;
                },
            };

            self.next();
        } else {
            try self.add_token(.EOF, "0xHTO");
        }

        return self._tokens;
    }

    pub fn Close(self: *Lexer) void {
        self._tokens.deinit(self._allocator);
    }

    fn is_at_the_end(self: *Lexer) bool {
        return self._currCursor == self._source.len;
    }

    fn scan_device_hints() void {}

    fn scan_digits(_: *Lexer) []const u8 {
        // get all the numbers "text"
        // var text: std.ArrayList(u8) = .empty;
        // while (std.ascii.isDigit(self._source[self._currChar])) {
        //     try text.append(self._allocator, self._source[self._currChar]);
        //     self.next();
        // }

        //TODO: capture cases for floating points.

        // convert them to base10 digits

        // return the value
        return "";
    }

    fn scan_letters(self: *Lexer) std.mem.Allocator.Error![]u8 {
        // store each characters here
        var text: std.ArrayList(u8) = .empty;

        // eat characters till we reach a whitespace
        while (self.is_letter(self._source[self._currCursor])) {
            try text.append(self._allocator, self._source[self._currCursor]);
            self.next();
        }

        // return the value to the caller
        return text.toOwnedSlice(self._allocator);
    }

    fn is_letter(self: *const Lexer, val: u8) bool {
        return !std.ascii.isWhitespace(val) and
            (std.ascii.isAlphanumeric(val) or
                std.ascii.isDigit(val)) or
            self.is_device_hint(val) or val == '_';
    }

    fn is_device_hint(_: *const Lexer, val: u8) bool {
        return val == '@';
    }

    fn add_token(self: *Lexer, kind: TokenKind, raw: []const u8) !void {
        const token = Token.Init(kind, raw);
        try self._tokens.append(self._allocator, token);
    }

    fn next(self: *Lexer) void {
        if (self._currCursor >= self._source.len) {
            self._currCursor = 0;
            self._nextCursor = 0;
            return;
        }

        self._currCursor = self._nextCursor;
        self._nextCursor += 1;
    }

    fn peek(self: *const Lexer) u8 {
        return self._source[self._nextCursor];
    }
};

const testing = std.testing;

test "Lexer - It initializes correctly" {
    const source =
        \\ task load(path: str) -> matrix<u8> {
        \\ }
    ;
    const lex = try Lexer.Init(std.testing.allocator_instance.allocator(), source);
    testing.expectEqual(*Lexer, lex);
}

test "Lexer - detects wrong or unexpected characters" {
    const source =
        \\
        \\
        \\
    ;
    const lex = try Lexer.Init(std.testing.allocator_instance.allocator(), source);
    const output = try lex.Scan() catch |err| {
        testing.expectError(TokenErrors, err);
    };
    testing.expect(output.len, 0);
}

test "Lexer - scans succesfully and escapes white spaces" {
    const source =
        \\ task stencil(image: matrix<f32>) {
        \\  map(image) -> reduce
        \\}
    ;
    const lex = try Lexer.Init(std.testing.allocator_instance.allocator(), source);
    const output = try lex.Scan() catch |err| {
        testing.expectError(TokenErrors, err);
    };
    testing.expectEqual(output.len, 18);
}
