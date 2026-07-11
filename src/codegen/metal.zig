/// Placeholder for the Metal compute backend.
///
/// Planned lowering:
///   scheduled task -> kernel IR -> Metal Shading Language -> compute pipeline
///
/// It intentionally contains no scheduling policy. Placement decisions belong
/// to the runtime scheduler and arrive here as an already scheduled plan.
pub const Backend = struct {};
