/// GPU APIs are backend choices below the scheduler. Metal is the only active
/// target for the first milestone; CUDA can be added without changing Graph IR.
pub const Target = enum {
    metal,
};
