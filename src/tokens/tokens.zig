const std = @import("std");

pub const Token = struct {
    kind: TokenKind,
    Raw: []const u8,
};

pub const TokenKind = enum(u8) {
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
    BadToken,

    pub fn IsKeyWord(self: TokenKind) bool {
        return switch (self) {
            .OnCPU, .OnGPU, .Task, .DependsOn, .FallbackCPU, .Array, .Matrix, .String => return true,
            else => false,
        };
    }

    pub fn Symbol(self: TokenKind) []const u8 {
        return switch (self) {
            .Arrow => "->",
            .Colon => ":",
            .Comment => "#",
            .RightBrace => "}",
            .LeftBrace => "{",
            .RightAngleBracket => "<",
            .LeftAngleBracket => ">",
            .RightParenthesis => "(",
            .LeftParenthesis => ")",
            else => "None", //TODO:
        };
    }
};

pub const TokenErrors = error{ InvalidToken, UnexpectedCharacter, InvalidNumber, OutOfMemory };
