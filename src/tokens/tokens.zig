const std = @import("std");

pub const TToken = @This();

pub const Token = struct {
    _kind: TokenKind,
    _raw: []const u8,

    pub fn Init(kind: TokenKind, raw: []const u8) Token {
        return .{ ._kind = kind, ._raw = raw };
    }

    pub fn Kind(self: Token) TokenKind {
        return self._kind;
    }

    pub fn Literal(self: Token) []const u8 {
        return self._raw;
    }
};

pub const TokenKind = union(enum) {
    Identifier: []const u8,

    String,

    // number types
    F64: f64,
    F32: f32,
    U8: u8,
    U32: u32,
    U64: u64,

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

    // pipeline
    Pipeline,

    // comment
    Comment,

    // bad tokens
    EOF,

    /// _keyworads tracks all keys in HTO language, it shouldn't be used outside TokenKind
    const _keywords = std.StaticStringMap(TokenKind).initComptime(.{
        // Types
        .{ "string", .String },
        .{ "f32", TokenKind{ .F32 = 0 } },
        .{ "u32", TokenKind{ .U32 = 0 } },
        .{ "f64", TokenKind{ .F64 = 0 } },
        .{ "u64", TokenKind{ .U64 = 0 } },
        .{ "u8", TokenKind{ .U8 = 0 } },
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
        .{ "pipeline", .Pipeline },

        //
        .{ "identifier", TokenKind{ .Identifier = "" } },
    });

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
            .Number => "number", //TODO: remove later
            .F32 => "f32",
            .F64 => "f64",
            .U8 => "u8",
            .U32 => "u32",
            .U64 => "u64",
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
            .Pipeline => "pipeline",
            .EOF => "eof",
        };
    }
};

pub const TokenErrors = error{ InvalidToken, UnexpectedCharacter, InvalidNumber, OutOfMemory };
