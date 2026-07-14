//! Portable Graymap adapter used by the public image-processing demonstration.
//! This module converts an external file format to and from ordinary HTO
//! `buffer<f32>[height,width]` values. It is not part of the HTO language,
//! compiler IR, scheduler, or runtime execution model.

const std = @import("std");

pub const Image = struct {
    width: usize,
    height: usize,
    max_value: u16,
    pixels: []f32,
};

pub const Error = error{
    InvalidPgm,
    UnsupportedMaxValue,
    PixelCountMismatch,
    WriteFailed,
    OutOfMemory,
};

pub fn read(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !Image {
    const contents = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
    return decode(allocator, contents);
}

/// Decodes portable graymap P2 (ASCII) and P5 (8-bit binary) images. Samples
/// are normalized to [0,1], which is the image-kernel convention in HTO.
pub fn decode(allocator: std.mem.Allocator, contents: []const u8) Error!Image {
    var scanner = Scanner{ .contents = contents };
    const magic = scanner.next() orelse return Error.InvalidPgm;
    const ascii = std.mem.eql(u8, magic, "P2");
    if (!ascii and !std.mem.eql(u8, magic, "P5")) return Error.InvalidPgm;
    const width = parsePositive(scanner.next() orelse return Error.InvalidPgm);
    const height = parsePositive(scanner.next() orelse return Error.InvalidPgm);
    const max_value_usize = parsePositive(scanner.next() orelse return Error.InvalidPgm);
    if (width == 0 or height == 0 or max_value_usize == 0) return Error.InvalidPgm;
    if (max_value_usize > 255) return Error.UnsupportedMaxValue;
    const count = std.math.mul(usize, width, height) catch return Error.InvalidPgm;
    const pixels = try allocator.alloc(f32, count);
    const scale: f32 = @floatFromInt(max_value_usize);
    if (ascii) {
        for (pixels) |*pixel| {
            const sample = parseSample(scanner.next() orelse return Error.PixelCountMismatch, max_value_usize);
            if (sample > max_value_usize) return Error.InvalidPgm;
            pixel.* = @as(f32, @floatFromInt(sample)) / scale;
        }
        if (scanner.next() != null) return Error.PixelCountMismatch;
    } else {
        if (scanner.position >= contents.len or !std.ascii.isWhitespace(contents[scanner.position]))
            return Error.InvalidPgm;
        if (contents[scanner.position] == '\r' and scanner.position + 1 < contents.len and
            contents[scanner.position + 1] == '\n')
            scanner.position += 2
        else
            scanner.position += 1;
        if (contents.len - scanner.position != count) return Error.PixelCountMismatch;
        for (contents[scanner.position..], pixels) |sample, *pixel|
            pixel.* = @as(f32, @floatFromInt(sample)) / scale;
    }
    return .{ .width = width, .height = height, .max_value = @intCast(max_value_usize), .pixels = pixels };
}

pub fn write(allocator: std.mem.Allocator, io: std.Io, path: []const u8, image: Image) !void {
    const encoded = try encode(allocator, image);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = encoded });
}

pub fn encode(allocator: std.mem.Allocator, image: Image) Error![]const u8 {
    const count = std.math.mul(usize, image.width, image.height) catch return Error.InvalidPgm;
    if (image.width == 0 or image.height == 0 or image.max_value == 0 or image.max_value > 255)
        return Error.InvalidPgm;
    if (image.pixels.len != count) return Error.PixelCountMismatch;
    var output: std.Io.Writer.Allocating = .init(allocator);
    try output.writer.print("P5\n{d} {d}\n{d}\n", .{ image.width, image.height, image.max_value });
    for (image.pixels) |pixel| {
        const finite = if (std.math.isFinite(pixel)) pixel else 0;
        const normalized = std.math.clamp(finite, 0, 1);
        const scaled = @round(normalized * @as(f32, @floatFromInt(image.max_value)));
        try output.writer.writeByte(@intFromFloat(scaled));
    }
    return output.toOwnedSlice();
}

const Scanner = struct {
    contents: []const u8,
    position: usize = 0,

    fn next(self: *Scanner) ?[]const u8 {
        self.skipWhitespaceAndComments();
        if (self.position >= self.contents.len) return null;
        const start = self.position;
        while (self.position < self.contents.len and !std.ascii.isWhitespace(self.contents[self.position]) and
            self.contents[self.position] != '#') self.position += 1;
        return self.contents[start..self.position];
    }

    fn skipWhitespaceAndComments(self: *Scanner) void {
        while (self.position < self.contents.len) {
            if (std.ascii.isWhitespace(self.contents[self.position])) {
                self.position += 1;
            } else if (self.contents[self.position] == '#') {
                while (self.position < self.contents.len and self.contents[self.position] != '\n') self.position += 1;
            } else return;
        }
    }
};

fn parsePositive(value: []const u8) usize {
    const parsed = std.fmt.parseUnsigned(usize, value, 10) catch return 0;
    return parsed;
}

fn parseSample(value: []const u8, maximum: usize) usize {
    const parsed = std.fmt.parseUnsigned(usize, value, 10) catch return maximum + 1;
    return if (parsed <= maximum) parsed else maximum + 1;
}

const testing = std.testing;

test "PGM decodes ASCII comments and writes binary pixels" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const image = try decode(arena.allocator(), "P2\n# demo\n3 2\n255\n0 51 102 153 204 255\n");
    try testing.expectEqual(@as(usize, 3), image.width);
    try testing.expectEqual(@as(usize, 2), image.height);
    try testing.expectApproxEqAbs(@as(f32, 0.4), image.pixels[2], 1e-6);
    const encoded = try encode(arena.allocator(), image);
    try testing.expect(std.mem.startsWith(u8, encoded, "P5\n3 2\n255\n"));
    try testing.expectEqual(@as(u8, 255), encoded[encoded.len - 1]);
}

test "PGM decodes binary raster" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const image = try decode(arena.allocator(), "P5\n2 2\n255\n\x00\x7f\x80\xff");
    try testing.expectEqual(@as(usize, 4), image.pixels.len);
    try testing.expectApproxEqAbs(@as(f32, 1), image.pixels[3], 1e-6);
}

test "PGM preserves a whitespace-valued first binary pixel" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const image = try decode(arena.allocator(), "P5\n2 1\n255\n\x0a\x20");
    try testing.expectApproxEqAbs(@as(f32, 10.0 / 255.0), image.pixels[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 32.0 / 255.0), image.pixels[1], 1e-6);
}
