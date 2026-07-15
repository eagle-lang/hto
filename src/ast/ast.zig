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
    function: FunctionDeclaration,
    pipeline: PipelineDeclaration,
};

/// A pure scalar helper callable from task kernels and other helper functions.
/// Container parameters and side effects remain task-level concepts so calls
/// can be lowered identically by the reference, LLVM, and Metal backends.
pub const FunctionDeclaration = struct {
    name: []const u8,
    span: Span,
    params: []Parameter,
    return_type: TypeExpression,
    body: Block,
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
    /// Structured user-authored kernel statements. Legacy primitive operations
    /// remain in `operations`; a task may use one form, never both.
    body: ?Block = null,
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

/// Structured kernel syntax used by programmable task bodies. These nodes are
/// intentionally target-neutral: semantic analysis later decides whether a
/// statement is portable to both LLVM and Metal or restricted to the CPU.
pub const Block = struct {
    statements: []const *Statement,
    span: Span,
};

pub const Statement = union(enum) {
    variable: VariableDeclaration,
    assignment: Assignment,
    conditional: Conditional,
    loop: ForLoop,
    return_value: ?*Expression,
    expression: *Expression,
};

pub const VariableDeclaration = struct {
    name: NameRef,
    mutable: bool,
    declared_type: ?TypeExpression,
    initializer: *Expression,
    span: Span,
};

pub const Assignment = struct {
    target: *Expression,
    value: *Expression,
    span: Span,
};

pub const Conditional = struct {
    condition: *Expression,
    then_block: Block,
    else_block: ?Block,
    span: Span,
};

pub const ForLoop = struct {
    index: NameRef,
    start: *Expression,
    end: *Expression,
    parallel: bool,
    body: Block,
    span: Span,
};

pub const Expression = union(enum) {
    integer: IntegerLiteral,
    floating: FloatLiteral,
    boolean: BooleanLiteral,
    name: NameRef,
    index: IndexExpression,
    unary: UnaryExpression,
    binary: BinaryExpression,
    call: CallExpression,
};

pub const IntegerLiteral = struct { value: []const u8, span: Span };
pub const FloatLiteral = struct { value: []const u8, span: Span };
pub const BooleanLiteral = struct { value: bool, span: Span };
pub const IndexExpression = struct { base: *Expression, indices: []const *Expression, span: Span };
pub const UnaryExpression = struct { operator: UnaryOperator, operand: *Expression, span: Span };
pub const BinaryExpression = struct { left: *Expression, operator: BinaryOperator, right: *Expression, span: Span };
pub const CallExpression = struct { callee: NameRef, arguments: []const *Expression, span: Span };

pub const UnaryOperator = enum { negate, logical_not };
pub const BinaryOperator = enum {
    add,
    subtract,
    multiply,
    divide,
    remainder,
    equal,
    not_equal,
    less,
    less_equal,
    greater,
    greater_equal,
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
