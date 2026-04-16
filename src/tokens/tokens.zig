const std = @import("std");

pub const Token = struct {
    kind: TokenKind,
    Raw: []const u8,
};

pub const TokenKind = enum(u8) {
    Identifier,

    String,
    Number, //f32,i32 //TODO: rework this
    Matrix,
    Array,

    RightParenthesis,
    LeftParenthesis,

    RightBrace,
    LeftBrace,

    RightAngleBracket,
    LeftAngleBracket,

    Arrow,
    Colon,

    OnGPU,
    OnCPU,

    FallbackCPU,

    Task,
    DependsOn,

    // comment
    Comment,

    // bad tokens
    EOF,

    /// _keyworads tracks all keys in HTO language, it shouldn't be used outside TokenKind
    const _keywords = std.StaticStringMap(TokenKind).initComptime(.{
        // Types
        .{ "string", .String },
        .{ "number", .Number },
        .{ "matrix", .Matrix },
        .{ "array", .Array },

        // Symbols
        .{ ")", .RightParenthesis },
        .{ "(", .LeftParenthesis },
        .{ "}", .RightBrace },
        .{ "{", .LeftBrace },
        .{ ">", .RightAngleBracket },
        .{ "<", .LeftAngleBracket },
        .{ "->", .Arrow },
        .{ ":", .Colon },

        // Keywords
        .{ "@gpu", .OnGPU },
        .{ "@cpu", .OnCPU },
        .{ "@@cpu", .FallbackCPU },
        .{ "task", .Task },
        .{ "dependsOn", .DependsOn },

        //
        .{ "identifier", .Identifier },
    });

    pub fn IsKeyWord(word: []const u8) bool {
        return _keywords.get(word) != null;
    }

    pub fn FromStr(word: []u8) ?TokenKind {
        return _keywords.get(word);
    }

    pub fn Symbol(self: TokenKind) []const u8 {
        return switch (self) {
            .Arrow => "->",
            .Colon => ":",
            .Comment => "#",
            .OnCPU => "@cpu",
            .OnGPU => "@gpu",
            .DependsOn => "depends_on",
            .Number => "number",
            .String => "string",
            .Array => "array",
            .Matrix => "matrix",
            .Task => "task",
            .RightBrace => "}",
            .LeftBrace => "{",
            .RightAngleBracket => ">",
            .LeftAngleBracket => "<",
            .RightParenthesis => ")",
            .LeftParenthesis => "(",
            .FallbackCPU => "@@cpu",
            .Identifier => "identifier",
            .EOF => "eof",
        };
    }
};

pub const TokenErrors = error{ InvalidToken, UnexpectedCharacter, InvalidNumber, OutOfMemory };
