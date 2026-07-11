/// Placeholder for the portable CPU backend.
///
/// The first implementation will emit readable C from kernel IR, compile it
/// with the system compiler, and use it as both an execution target and a
/// correctness baseline for Metal kernels.
pub const Backend = struct {};
