const std = @import("std");
const diagnostics = @import("../diagnostics.zig");

pub const TToken = @This();

pub const Token = struct {
    _kind: TokenKind,
    _raw: []const u8,
    _span: diagnostics.Span,

    pub fn init(kind: TokenKind, raw: []const u8, source_span: diagnostics.Span) Token {
        return .{ ._kind = kind, ._raw = raw, ._span = source_span };
    }

    pub fn Kind(self: Token) TokenKind {
        return self._kind;
    }

    pub fn Literal(self: Token) []const u8 {
        return self._raw;
    }

    pub fn span(self: Token) diagnostics.Span {
        return self._span;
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
    Comma,
    Semicolon,

    OnGPU,
    OnCPU,
    OnAuto,

    Task,
    Map,
    Reduce,
    Using,
    Return,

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
        .{ ",", .Comma },
        .{ ";", .Semicolon },

        // Keywords
        .{ "@gpu", .OnGPU },
        .{ "@cpu", .OnCPU },
        .{ "@auto", .OnAuto },
        .{ "task", .Task },
        .{ "pipeline", .Pipeline },
        .{ "map", .Map },
        .{ "reduce", .Reduce },
        .{ "using", .Using },
        .{ "return", .Return },

        //
        .{ "identifier", TokenKind{ .Identifier = "" } },
    });

    pub fn FromStr(word: []const u8) ?TokenKind {
        return _keywords.get(word);
    }

    pub fn Symbol(self: TokenKind) []const u8 {
        return switch (self) {
            .Arrow => "->",
            .Colon => ":",
            .Comma => ",",
            .Semicolon => ";",
            .Comment => "#",
            .OnCPU => "@cpu",
            .OnGPU => "@gpu",
            .OnAuto => "@auto",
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
            .Map => "map",
            .Reduce => "reduce",
            .Using => "using",
            .Return => "return",
            .Identifier => "identifier",
            .Pipeline => "pipeline",
            .EOF => "eof",
        };
    }
};

pub const TokenErrors = error{ InvalidToken, UnexpectedCharacter, InvalidNumber, OutOfMemory };
