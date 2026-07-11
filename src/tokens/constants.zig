/// A logical execution device understood by Thea's scheduler.
///
/// Concrete APIs such as Metal and CUDA are deliberately not represented here:
/// they are GPU backends, not language-level devices.
pub const Device = enum {
    cpu,
    gpu,
};

/// A task may force a device or delegate placement to the runtime scheduler.
pub const Placement = union(enum) {
    automatic,
    explicit: Device,
};
