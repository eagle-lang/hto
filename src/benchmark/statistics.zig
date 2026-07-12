const std = @import("std");

pub const Summary = struct {
    sample_count: usize,
    mean_ns: f64,
    median_ns: f64,
    standard_deviation_ns: f64,
    coefficient_of_variation: f64,
    minimum_ns: u64,
    maximum_ns: u64,
    confidence_level: f64,
    mean_ci_low_ns: f64,
    mean_ci_high_ns: f64,
};

pub const Effect = struct {
    speedup_ratio: f64,
    speedup_ci_low: f64,
    speedup_ci_high: f64,
    paired_cohens_dz: ?f64,
};

pub const Rng = struct {
    state: u64,

    pub fn init(seed: u64) Rng {
        return .{ .state = if (seed == 0) 0x9e3779b97f4a7c15 else seed };
    }

    pub fn next(self: *Rng) u64 {
        var value = self.state;
        value ^= value >> 12;
        value ^= value << 25;
        value ^= value >> 27;
        self.state = value;
        return value *% 0x2545f4914f6cdd1d;
    }

    pub fn index(self: *Rng, upper_bound: usize) usize {
        std.debug.assert(upper_bound != 0);
        return @intCast(self.next() % upper_bound);
    }
};

pub fn summarize(
    allocator: std.mem.Allocator,
    samples: []const u64,
    bootstrap_iterations: usize,
    seed: u64,
) !Summary {
    if (samples.len == 0 or bootstrap_iterations == 0) return error.InsufficientSamples;
    const mean_value = mean(samples);
    const standard_deviation = sampleStandardDeviation(samples, mean_value);
    const sorted = try allocator.dupe(u64, samples);
    std.mem.sort(u64, sorted, {}, std.sort.asc(u64));

    const bootstrap_means = try allocator.alloc(f64, bootstrap_iterations);
    var rng = Rng.init(seed);
    for (bootstrap_means) |*bootstrap_mean| {
        var total: f64 = 0;
        for (0..samples.len) |_| total += @floatFromInt(samples[rng.index(samples.len)]);
        bootstrap_mean.* = total / @as(f64, @floatFromInt(samples.len));
    }
    std.mem.sort(f64, bootstrap_means, {}, std.sort.asc(f64));

    return .{
        .sample_count = samples.len,
        .mean_ns = mean_value,
        .median_ns = median(sorted),
        .standard_deviation_ns = standard_deviation,
        .coefficient_of_variation = if (mean_value == 0) 0 else standard_deviation / mean_value,
        .minimum_ns = sorted[0],
        .maximum_ns = sorted[sorted.len - 1],
        .confidence_level = 0.95,
        .mean_ci_low_ns = percentile(bootstrap_means, 0.025),
        .mean_ci_high_ns = percentile(bootstrap_means, 0.975),
    };
}

/// Computes the ratio of paired baseline/treatment means and a paired bootstrap
/// confidence interval. Cohen's dz summarizes the standardized paired change.
pub fn pairedEffect(
    allocator: std.mem.Allocator,
    baseline: []const u64,
    treatment: []const u64,
    bootstrap_iterations: usize,
    seed: u64,
) !Effect {
    if (baseline.len == 0 or baseline.len != treatment.len or bootstrap_iterations == 0)
        return error.InsufficientSamples;
    const baseline_mean = mean(baseline);
    const treatment_mean = mean(treatment);
    const ratios = try allocator.alloc(f64, bootstrap_iterations);
    var rng = Rng.init(seed);
    for (ratios) |*ratio| {
        var baseline_total: f64 = 0;
        var treatment_total: f64 = 0;
        for (0..baseline.len) |_| {
            const index = rng.index(baseline.len);
            baseline_total += @floatFromInt(baseline[index]);
            treatment_total += @floatFromInt(treatment[index]);
        }
        ratio.* = baseline_total / treatment_total;
    }
    std.mem.sort(f64, ratios, {}, std.sort.asc(f64));

    const differences = try allocator.alloc(f64, baseline.len);
    var difference_total: f64 = 0;
    for (differences, baseline, treatment) |*difference, baseline_value, treatment_value| {
        difference.* = @as(f64, @floatFromInt(baseline_value)) - @as(f64, @floatFromInt(treatment_value));
        difference_total += difference.*;
    }
    const difference_mean = difference_total / @as(f64, @floatFromInt(differences.len));
    const difference_sd = sampleStandardDeviationF64(differences, difference_mean);

    return .{
        .speedup_ratio = baseline_mean / treatment_mean,
        .speedup_ci_low = percentile(ratios, 0.025),
        .speedup_ci_high = percentile(ratios, 0.975),
        .paired_cohens_dz = if (difference_sd == 0) null else difference_mean / difference_sd,
    };
}

fn mean(samples: []const u64) f64 {
    var total: f64 = 0;
    for (samples) |sample| total += @floatFromInt(sample);
    return total / @as(f64, @floatFromInt(samples.len));
}

fn median(sorted: []const u64) f64 {
    const middle = sorted.len / 2;
    if (sorted.len % 2 == 1) return @floatFromInt(sorted[middle]);
    return (@as(f64, @floatFromInt(sorted[middle - 1])) + @as(f64, @floatFromInt(sorted[middle]))) / 2;
}

fn sampleStandardDeviation(samples: []const u64, mean_value: f64) f64 {
    if (samples.len < 2) return 0;
    var squared_total: f64 = 0;
    for (samples) |sample| {
        const difference = @as(f64, @floatFromInt(sample)) - mean_value;
        squared_total += difference * difference;
    }
    return @sqrt(squared_total / @as(f64, @floatFromInt(samples.len - 1)));
}

fn sampleStandardDeviationF64(samples: []const f64, mean_value: f64) f64 {
    if (samples.len < 2) return 0;
    var squared_total: f64 = 0;
    for (samples) |sample| {
        const difference = sample - mean_value;
        squared_total += difference * difference;
    }
    return @sqrt(squared_total / @as(f64, @floatFromInt(samples.len - 1)));
}

fn percentile(sorted: []const f64, probability: f64) f64 {
    const position = probability * @as(f64, @floatFromInt(sorted.len - 1));
    return sorted[@intFromFloat(@round(position))];
}

const testing = std.testing;

test "statistics report central tendency and paired speedup" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const baseline = [_]u64{ 100, 102, 98, 101, 99 };
    const treatment = [_]u64{ 50, 51, 49, 50, 50 };
    const summary = try summarize(arena.allocator(), &baseline, 500, 42);
    try testing.expectApproxEqAbs(@as(f64, 100), summary.mean_ns, 0.001);
    try testing.expectEqual(@as(usize, 5), summary.sample_count);
    const effect = try pairedEffect(arena.allocator(), &baseline, &treatment, 500, 42);
    try testing.expect(effect.speedup_ratio > 1.9 and effect.speedup_ratio < 2.1);
    try testing.expect(effect.speedup_ci_low > 1.8);
}

test "random generator is deterministic" {
    var first = Rng.init(1234);
    var second = Rng.init(1234);
    for (0..20) |_| try testing.expectEqual(first.next(), second.next());
}
