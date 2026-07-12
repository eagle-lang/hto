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

    // Scalar types. Literal values are represented by separate token kinds.
    Bool,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F16,
    F32,
    F64,

    IntegerLiteral,
    Matrix,
    Array,

    RightParenthesis,
    LeftParenthesis,

    RightBrace,
    LeftBrace,

    RightAngleBracket,
    LeftAngleBracket,
    RightSquareBracket,
    LeftSquareBracket,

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
    Matmul,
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
        .{ "bool", .Bool },
        .{ "i8", .I8 },
        .{ "i16", .I16 },
        .{ "i32", .I32 },
        .{ "i64", .I64 },
        .{ "u8", .U8 },
        .{ "u16", .U16 },
        .{ "u32", .U32 },
        .{ "u64", .U64 },
        .{ "f16", .F16 },
        .{ "f32", .F32 },
        .{ "f64", .F64 },
        .{ "matrix", .Matrix },
        .{ "array", .Array },

        // Symbols
        .{ ")", .RightParenthesis },
        .{ "(", .LeftParenthesis },
        .{ "}", .RightBrace },
        .{ "{", .LeftBrace },
        .{ ">", .RightAngleBracket },
        .{ "<", .LeftAngleBracket },
        .{ "]", .RightSquareBracket },
        .{ "[", .LeftSquareBracket },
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
        .{ "matmul", .Matmul },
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
            .IntegerLiteral => "integer literal",
            .Bool => "bool",
            .I8 => "i8",
            .I16 => "i16",
            .I32 => "i32",
            .I64 => "i64",
            .F32 => "f32",
            .F16 => "f16",
            .F64 => "f64",
            .U8 => "u8",
            .U16 => "u16",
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
            .RightSquareBracket => "]",
            .LeftSquareBracket => "[",
            .RightParenthesis => ")",
            .LeftParenthesis => "(",
            .Map => "map",
            .Reduce => "reduce",
            .Matmul => "matmul",
            .Return => "return",
            .Identifier => "identifier",
            .Pipeline => "pipeline",
            .EOF => "eof",
        };
    }
};

pub const TokenErrors = error{ InvalidToken, UnexpectedCharacter, InvalidNumber, OutOfMemory };
