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
    _currChar: u8,

    /// next cursor for peeking
    _nextChar: u8,

    /// list of all scanned tokens
    _tokens: std.ArrayList(Token),

    /// memory allocator for handling all memory
    _allocator: std.mem.Allocator,

    span: struct { line: u32, column: u64 },

    /// Init initializes the lexer and accepts in the source code
    pub fn Init(allocator: std.mem.Allocator, input: []u8) !*Lexer {
        const lexer = try allocator.create(Lexer);
        const list = try std.ArrayList(Token).initCapacity(allocator, 0);

        lexer.* = .{ ._source = input, ._currChar = 0, ._nextChar = 1, ._tokens = list, ._allocator = allocator, .span = .{
            .line = 0,
            .column = 0,
        } };

        return lexer;
    }

    /// Scan produces tokens of type `Token` from the input source
    pub fn Scan(self: *Lexer) TokenErrors!std.ArrayList(Token) {
        while (!self.isAtTheEnd()) {
            const val = self._source[self._currChar];
            try switch (val) {
                ' ',
                '\n',
                '\t',
                => {
                    self.next();
                    continue;
                },
                '}' => self.addToken(.RightBrace, TokenKind.RightBrace.Symbol()),
                '{' => self.addToken(.LeftBrace, TokenKind.LeftBrace.Symbol()),
                '<' => self.addToken(.RightAngleBracket, TokenKind.RightAngleBracket.Symbol()),
                '>' => self.addToken(.LeftAngleBracket, TokenKind.LeftAngleBracket.Symbol()),
                ':' => self.addToken(.Colon, TokenKind.Colon.Symbol()),
                '(' => self.addToken(.RightParenthesis, TokenKind.RightParenthesis.Symbol()),
                ')' => self.addToken(.LeftParenthesis, TokenKind.LeftParenthesis.Symbol()),
                '-' => {
                    if (self.peek() == '>') {
                        self.addToken(.Arrow, TokenKind.Arrow.Symbol()) catch |err| switch (err) {
                            error.OutOfMemory => {
                                log.err("error parsing arrow expected={s} got={c}\n error={any}", .{ TokenKind.Array.Symbol(), self.peek(), err });
                                return TokenErrors.OutOfMemory;
                            },
                        };
                    }
                },
                '0'...'9' => {
                    const digits = self.scanDigits();
                    self.addToken(.Number, digits) catch |err| switch (err) {
                        error.OutOfMemory => {
                            log.err("error parsing arrow expected={s} got={c} error={any}\n", .{ TokenKind.Number.Symbol(), self.peek(), err });
                            return TokenErrors.OutOfMemory;
                        },
                    };

                    // free memory
                    self._allocator.free(digits);
                },
                'a'...'z', '@' => {
                    // extract string characters or keywords
                    const raw = self.scanLetters() catch |err| switch (err) {
                        error.OutOfMemory => {
                            log.err("error parsing strings expected={s} got={c} error={any}\n", .{ TokenKind.String.Symbol(), self.peek(), err });
                            return TokenErrors.OutOfMemory;
                        },
                    };

                    // get the kind of token from the scanned string
                    var kind = TokenKind.FromStr(raw);
                    if (kind == null) {
                        kind = .Identifier;
                    }

                    // add token to list and mark it as a string
                    self.addToken(kind.?, raw) catch |err| switch (err) {
                        error.OutOfMemory => {
                            log.err("error adding token to token list. error={}\n", .{err});
                            return TokenErrors.OutOfMemory;
                        },
                    };

                    // free the memory
                    self._allocator.free(raw);

                    continue;
                },
                else => |v| {
                    log.err("val={c}\n", .{v});
                    return TokenErrors.UnexpectedCharacter;
                },
            };

            self.next();
        } else {
            try self.addToken(.EOF, "0xHTO");
        }

        return self._tokens;
    }

    pub fn Close(self: *Lexer) void {
        self._tokens.deinit(self._allocator);
    }

    fn isAtTheEnd(self: *Lexer) bool {
        return self._currChar == self._source.len;
    }

    fn scanDeviceHints() void {}

    fn scanDigits(_: *Lexer) []const u8 {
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

    fn scanLetters(self: *Lexer) std.mem.Allocator.Error![]u8 {
        // store each characters here
        var text: std.ArrayList(u8) = .empty;

        // eat characters till we reach a whitespace
        while (self.isLetter(self._source[self._currChar])) {
            try text.append(self._allocator, self._source[self._currChar]);
            self.next();
        }

        // return the value to the caller
        return text.toOwnedSlice(self._allocator);
    }

    fn isLetter(self: *const Lexer, val: u8) bool {
        return !std.ascii.isWhitespace(val) and
            (std.ascii.isAlphanumeric(val) or
                std.ascii.isDigit(val)) or
            self.isDeviceHint(val);
    }

    fn isDeviceHint(_: *const Lexer, val: u8) bool {
        return val == '@';
    }

    fn addToken(self: *Lexer, kind: TokenKind, raw: []const u8) !void {
        const token = Token{ .kind = kind, .Raw = raw };
        try self._tokens.append(self._allocator, token);
    }

    fn next(self: *Lexer) void {
        if (self._currChar >= self._source.len) {
            self._currChar = 0;
            self._nextChar = 0;
            return;
        }

        self._currChar = self._nextChar;
        self._nextChar += 1;
    }

    fn peek(self: *const Lexer) u8 {
        return self._source[self._nextChar];
    }
};
