const constants = @import("../tokens/constants.zig");
const diagnostics = @import("../diagnostics.zig");

pub const Device = constants.Device;
pub const Placement = constants.Placement;
pub const Span = diagnostics.Span;

/// The parsed program. All slices refer to memory owned by the compiler arena.
pub const Program = struct {
    declarations: []Declaration,
};

pub const Declaration = union(enum) {
    task: TaskDeclaration,
    pipeline: PipelineDeclaration,
};

/// A task is a schedulable unit. Its operations are intentionally restricted so
/// the compiler can estimate work and later lower the same task to CPU or GPU.
pub const TaskDeclaration = struct {
    name: []const u8,
    span: Span,
    params: []Parameter,
    /// A named output gives semantic analysis a concrete buffer to track.
    /// Tasks without an output are terminal/sink tasks.
    output: ?Parameter,
    placement: Placement,
    operations: []Operation,
};

/// A pipeline contains one or more dependency chains. Multiple chains may
/// share tasks to express fork/join DAGs while retaining concise arrow syntax.
pub const PipelineDeclaration = struct {
    name: []const u8,
    span: Span,
    chains: []const PipelineChain,
};

pub const PipelineChain = struct {
    steps: []const NameRef,
};

pub const NameRef = struct {
    name: []const u8,
    span: Span,
};

pub const Parameter = struct {
    name: []const u8,
    span: Span,
    type_expr: TypeExpression,
    shape: Shape,
};

pub const Dimension = union(enum) {
    constant: u64,
    symbolic: []const u8,
};

pub const MatrixShape = struct {
    rows: Dimension,
    columns: Dimension,
};

pub const Shape = union(enum) {
    scalar,
    dynamic_array,
    dynamic_matrix,
    array: Dimension,
    matrix: MatrixShape,
};

/// Minimal task-body operations for the first executable compiler milestone.
///
/// Example:
///   map add(left, right) -> output;
///   reduce sum(output) -> total;
///   matmul(left, right) -> product;
pub const Operation = union(enum) {
    map: DataParallelOperation,
    reduce: DataParallelOperation,
    matmul: DataParallelOperation,
    stencil: DataParallelOperation,
};

pub const DataParallelOperation = struct {
    inputs: []NameRef,
    /// Names a small, portable operation such as `add`, `square`, or `sum`.
    operator: NameRef,
    output: NameRef,
    span: Span,
};

pub const TypeExpression = union(enum) {
    scalar: ScalarType,
    array: *TypeExpression,
    matrix: *TypeExpression,
};

pub const ScalarType = enum {
    bool,
    string,
    i8,
    i16,
    i32,
    i64,
    u8,
    u16,
    u32,
    u64,
    f16,
    f32,
    f64,
};
