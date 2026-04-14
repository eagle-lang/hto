const std = @import("std");

const tokens = @import("../tokens/tokens.zig");

const Token = tokens.Token;
const TokenKind = tokens.TokenKind;
const TokenErrors = tokens.TokenErrors;

pub const Lexer = struct {
    _source: []u8,

    // cursors tracking
    _currChar: u8,
    _nextChar: u8,

    _tokens: std.ArrayList(Token),
    _allocator: std.mem.Allocator,

    pub fn Init(allocator: std.mem.Allocator, input: []u8) !*Lexer {
        const lexer = try allocator.create(Lexer);
        const list = try std.ArrayList(Token).initCapacity(allocator, 0);

        lexer.* = .{
            ._source = input,

            ._currChar = 0,
            ._nextChar = 1,

            ._tokens = list,
            ._allocator = allocator,
        };

        return lexer;
    }

    pub fn Scan(self: *Lexer) TokenErrors!std.ArrayList(Token) {
        // check if it starts with # -> this is a comment.
        while (std.mem.eql(u8, self._source, TokenKind.Comment.Symbol())) {
            self.next();
        }

        while (!self.isAtTheEnd()) {
            const val = self._source[self._currChar];
            std.debug.print("val={c}\n", .{val});

            self.next();

            try switch (val) {
                ' ',
                '\n',
                '\t',
                => self.next(),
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
                                std.debug.print("error parsing arrow expected={s} got={c}\n error={any}", .{ TokenKind.Array.Symbol(), self.peek(), err });
                                return TokenErrors.OutOfMemory;
                            },
                        };
                    }
                },
                '0'...'9' => {
                    const digits = self.scanDigits();
                    self.addToken(.Number, digits) catch |err| switch (err) {
                        error.OutOfMemory => {
                            std.debug.print("error parsing arrow expected={s} got={c}\n error={any}", .{ TokenKind.Array.Symbol(), self.peek(), err });
                            return TokenErrors.OutOfMemory;
                        },
                    };
                },
                'a'...'z' => {
                    const string = self.scanLetters();
                    self.addToken(.String, string) catch |err| switch (err) {
                        error.OutOfMemory => {
                            std.debug.print("error parsing arrow expected={s} got={c}\n error={any}", .{ TokenKind.Array.Symbol(), self.peek(), err });
                            return TokenErrors.OutOfMemory;
                        },
                    };
                },
                else => |v| {
                    std.debug.print("val={c}\n", .{v});
                    return TokenErrors.UnexpectedCharacter;
                },
            };
        }

        return self._tokens;
    }

    pub fn Close(self: *Lexer) void {
        self._tokens.deinit(self._allocator);
    }

    fn isAtTheEnd(self: *Lexer) bool {
        return self._currChar == self._source.len;
    }

    fn scanDigits(self: *Lexer) []const u8 {
        const value: []const u8 = "";
        _ = self._allocator;
        return value;
    }

    fn scanLetters(self: *Lexer) ![]const u8 {
        const value: std.ArrayList(u8) = .empty;
        while (!std.ascii.isWhitespace(self._source[self._currChar])) {
            value.appendSlice(self._allocator, self._source[self._currChar]);
        }
        return value;
    }

    pub fn addToken(self: *Lexer, kind: TokenKind, raw: []const u8) !void {
        const token = Token{ .kind = kind, .Raw = raw };
        try self._tokens.appendBounded(token);
        self.next();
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
