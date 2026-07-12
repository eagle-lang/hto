const std = @import("std");
const KernelIR = @import("../ir/kernel.zig");

const llvm = @cImport({
    @cInclude("llvm-c/Core.h");
    @cInclude("llvm-c/Error.h");
    @cInclude("llvm-c/Analysis.h");
    @cInclude("llvm-c/Target.h");
    @cInclude("llvm-c/TargetMachine.h");
    @cInclude("llvm-c/Transforms/PassBuilder.h");
});

const log = std.log.scoped(.llvm_backend);

// LLVM's target registry is process-global, and its initialization routines are
// not safe to race. Zig's test runner may execute independent tests concurrently,
// so initialize the native backend exactly once before creating target machines.
var target_init_mutex: std.atomic.Mutex = .unlocked;
var target_initialized = false;

pub const Error = error{
    TargetInitializationFailed,
    TargetLookupFailed,
    TargetMachineCreationFailed,
    InvalidKernel,
    ModuleVerificationFailed,
    OptimizationFailed,
    ObjectEmissionFailed,
    VersionMismatch,
    OutOfMemory,
};

/// Owns all LLVM objects used to compile one Kernel IR program. LLVM's C API is
/// used intentionally to keep Zig integration independent of the C++ ABI.
pub const Backend = struct {
    allocator: std.mem.Allocator,
    context: llvm.LLVMContextRef,
    module: llvm.LLVMModuleRef,
    target_machine: llvm.LLVMTargetMachineRef,

    pub const TargetMetadata = struct {
        llvm_major: u32,
        llvm_minor: u32,
        llvm_patch: u32,
        triple: []u8,
        cpu: []u8,
        features: []u8,
    };

    pub fn init(allocator: std.mem.Allocator, module_name: []const u8) Error!Backend {
        var major: c_uint = 0;
        var minor: c_uint = 0;
        var patch: c_uint = 0;
        llvm.LLVMGetVersion(&major, &minor, &patch);
        if (major != 21) {
            log.err("LLVM 21.x is required; loaded LLVM {d}.{d}.{d}", .{ major, minor, patch });
            return Error.VersionMismatch;
        }
        try ensureNativeTargetInitialized();

        const context = llvm.LLVMContextCreate() orelse return Error.OutOfMemory;
        errdefer llvm.LLVMContextDispose(context);
        const name = try allocator.dupeZ(u8, module_name);
        const module = llvm.LLVMModuleCreateWithNameInContext(name.ptr, context) orelse return Error.OutOfMemory;
        errdefer llvm.LLVMDisposeModule(module);

        const triple = llvm.LLVMGetDefaultTargetTriple() orelse return Error.TargetLookupFailed;
        defer llvm.LLVMDisposeMessage(triple);
        llvm.LLVMSetTarget(module, triple);

        var target: llvm.LLVMTargetRef = null;
        var target_error: [*c]u8 = null;
        if (llvm.LLVMGetTargetFromTriple(triple, &target, &target_error) != 0) {
            logMessage("target lookup failed", target_error);
            return Error.TargetLookupFailed;
        }

        const cpu = llvm.LLVMGetHostCPUName() orelse return Error.TargetMachineCreationFailed;
        defer llvm.LLVMDisposeMessage(cpu);
        const features = llvm.LLVMGetHostCPUFeatures() orelse return Error.TargetMachineCreationFailed;
        defer llvm.LLVMDisposeMessage(features);
        const target_machine = llvm.LLVMCreateTargetMachine(
            target,
            triple,
            cpu,
            features,
            llvm.LLVMCodeGenLevelAggressive,
            llvm.LLVMRelocPIC,
            llvm.LLVMCodeModelDefault,
        ) orelse return Error.TargetMachineCreationFailed;
        errdefer llvm.LLVMDisposeTargetMachine(target_machine);

        const target_data = llvm.LLVMCreateTargetDataLayout(target_machine) orelse
            return Error.TargetMachineCreationFailed;
        defer llvm.LLVMDisposeTargetData(target_data);
        const data_layout = llvm.LLVMCopyStringRepOfTargetData(target_data) orelse
            return Error.TargetMachineCreationFailed;
        defer llvm.LLVMDisposeMessage(data_layout);
        llvm.LLVMSetDataLayout(module, data_layout);

        return .{
            .allocator = allocator,
            .context = context,
            .module = module,
            .target_machine = target_machine,
        };
    }

    pub fn deinit(self: *Backend) void {
        llvm.LLVMDisposeModule(self.module);
        llvm.LLVMDisposeTargetMachine(self.target_machine);
        llvm.LLVMContextDispose(self.context);
        self.* = undefined;
    }

    pub fn emit(self: *Backend, program: KernelIR.Program) Error!void {
        for (program.kernels) |kernel| switch (kernel.kind) {
            .map => try self.emitMap(kernel),
            .reduce => try self.emitReduce(kernel),
        };
        try self.verify();
    }

    pub fn optimize(self: *Backend) Error!void {
        const options = llvm.LLVMCreatePassBuilderOptions() orelse return Error.OutOfMemory;
        defer llvm.LLVMDisposePassBuilderOptions(options);
        llvm.LLVMPassBuilderOptionsSetVerifyEach(options, 1);
        if (llvm.LLVMRunPasses(self.module, "default<O3>", self.target_machine, options)) |run_error| {
            const message = llvm.LLVMGetErrorMessage(run_error);
            defer llvm.LLVMDisposeErrorMessage(message);
            log.err("optimization failed: {s}", .{std.mem.span(message)});
            return Error.OptimizationFailed;
        }
        try self.verify();
    }

    pub fn toString(self: *Backend, allocator: std.mem.Allocator) Error![]u8 {
        const text = llvm.LLVMPrintModuleToString(self.module) orelse return Error.OutOfMemory;
        defer llvm.LLVMDisposeMessage(text);
        return allocator.dupe(u8, std.mem.span(text));
    }

    pub fn emitObject(self: *Backend, path: []const u8) Error!void {
        const terminated_path = try self.allocator.dupeZ(u8, path);
        var message: [*c]u8 = null;
        if (llvm.LLVMTargetMachineEmitToFile(
            self.target_machine,
            self.module,
            terminated_path.ptr,
            llvm.LLVMObjectFile,
            &message,
        ) != 0) {
            logMessage("object emission failed", message);
            return Error.ObjectEmissionFailed;
        }
        if (message != null) llvm.LLVMDisposeMessage(message);
    }

    pub fn targetMetadata(self: *Backend, allocator: std.mem.Allocator) Error!TargetMetadata {
        var major: c_uint = 0;
        var minor: c_uint = 0;
        var patch: c_uint = 0;
        llvm.LLVMGetVersion(&major, &minor, &patch);
        const triple = llvm.LLVMGetTargetMachineTriple(self.target_machine) orelse return Error.OutOfMemory;
        defer llvm.LLVMDisposeMessage(triple);
        const cpu = llvm.LLVMGetTargetMachineCPU(self.target_machine) orelse return Error.OutOfMemory;
        defer llvm.LLVMDisposeMessage(cpu);
        const features = llvm.LLVMGetTargetMachineFeatureString(self.target_machine) orelse return Error.OutOfMemory;
        defer llvm.LLVMDisposeMessage(features);
        return .{
            .llvm_major = major,
            .llvm_minor = minor,
            .llvm_patch = patch,
            .triple = try allocator.dupe(u8, std.mem.span(triple)),
            .cpu = try allocator.dupe(u8, std.mem.span(cpu)),
            .features = try allocator.dupe(u8, std.mem.span(features)),
        };
    }

    fn emitMap(self: *Backend, kernel: KernelIR.Kernel) Error!void {
        if (!kernel.output.type.isContainer() or kernel.inputs.len == 0) return Error.InvalidKernel;
        for (kernel.inputs) |input| {
            if (!input.type.isContainer() or input.type.scalar != kernel.output.type.scalar)
                return Error.InvalidKernel;
        }

        const element_type = self.llvmScalarType(kernel.output.type.scalar);
        const floating_point = kernel.output.type.scalar == .f32;
        const i64_type = llvm.LLVMInt64TypeInContext(self.context);
        const pointer_type = llvm.LLVMPointerTypeInContext(self.context, 0);
        const parameter_count = kernel.inputs.len + 2;
        const parameter_types = try self.allocator.alloc(llvm.LLVMTypeRef, parameter_count);
        for (parameter_types[0..kernel.inputs.len]) |*parameter_type| parameter_type.* = pointer_type;
        parameter_types[kernel.inputs.len] = pointer_type;
        parameter_types[kernel.inputs.len + 1] = i64_type;

        const function_type = llvm.LLVMFunctionType(
            llvm.LLVMVoidTypeInContext(self.context),
            parameter_types.ptr,
            @intCast(parameter_types.len),
            0,
        );
        const function_name = try self.allocator.dupeZ(u8, kernel.name);
        const function = llvm.LLVMAddFunction(self.module, function_name.ptr, function_type);
        self.nameParameters(function, kernel);
        self.addPointerAttributes(function, kernel.inputs.len);

        const entry = llvm.LLVMAppendBasicBlockInContext(self.context, function, "entry");
        const loop = llvm.LLVMAppendBasicBlockInContext(self.context, function, "loop");
        const body = llvm.LLVMAppendBasicBlockInContext(self.context, function, "body");
        const exit = llvm.LLVMAppendBasicBlockInContext(self.context, function, "exit");
        const builder = llvm.LLVMCreateBuilderInContext(self.context) orelse return Error.OutOfMemory;
        defer llvm.LLVMDisposeBuilder(builder);

        llvm.LLVMPositionBuilderAtEnd(builder, entry);
        _ = llvm.LLVMBuildBr(builder, loop);

        llvm.LLVMPositionBuilderAtEnd(builder, loop);
        const index = llvm.LLVMBuildPhi(builder, i64_type, "i");
        const length = llvm.LLVMGetParam(function, @intCast(kernel.inputs.len + 1));
        const condition = llvm.LLVMBuildICmp(builder, llvm.LLVMIntULT, index, length, "in_bounds");
        _ = llvm.LLVMBuildCondBr(builder, condition, body, exit);

        llvm.LLVMPositionBuilderAtEnd(builder, body);
        const input_values = try self.allocator.alloc(llvm.LLVMValueRef, kernel.inputs.len);
        for (input_values, 0..) |*input_value, input_index| {
            const pointer = llvm.LLVMGetParam(function, @intCast(input_index));
            var indices = [_]llvm.LLVMValueRef{index};
            const address = llvm.LLVMBuildInBoundsGEP2(builder, element_type, pointer, &indices, 1, "input_ptr");
            input_value.* = llvm.LLVMBuildLoad2(builder, element_type, address, "input");
        }
        const result = switch (kernel.opcode) {
            .identity => if (input_values.len == 1) input_values[0] else return Error.InvalidKernel,
            .square => if (input_values.len == 1)
                if (floating_point)
                    llvm.LLVMBuildFMul(builder, input_values[0], input_values[0], "squared")
                else
                    llvm.LLVMBuildMul(builder, input_values[0], input_values[0], "squared")
            else
                return Error.InvalidKernel,
            .add => if (input_values.len == 2)
                if (floating_point)
                    llvm.LLVMBuildFAdd(builder, input_values[0], input_values[1], "sum")
                else
                    llvm.LLVMBuildAdd(builder, input_values[0], input_values[1], "sum")
            else
                return Error.InvalidKernel,
            .multiply => if (input_values.len == 2)
                if (floating_point)
                    llvm.LLVMBuildFMul(builder, input_values[0], input_values[1], "product")
                else
                    llvm.LLVMBuildMul(builder, input_values[0], input_values[1], "product")
            else
                return Error.InvalidKernel,
            .sum => return Error.InvalidKernel,
        };
        const output_pointer = llvm.LLVMGetParam(function, @intCast(kernel.inputs.len));
        var output_indices = [_]llvm.LLVMValueRef{index};
        const output_address = llvm.LLVMBuildInBoundsGEP2(
            builder,
            element_type,
            output_pointer,
            &output_indices,
            1,
            "output_ptr",
        );
        _ = llvm.LLVMBuildStore(builder, result, output_address);
        const next = llvm.LLVMBuildAdd(builder, index, llvm.LLVMConstInt(i64_type, 1, 0), "next");
        _ = llvm.LLVMBuildBr(builder, loop);
        var incoming_values = [_]llvm.LLVMValueRef{ llvm.LLVMConstInt(i64_type, 0, 0), next };
        var incoming_blocks = [_]llvm.LLVMBasicBlockRef{ entry, body };
        llvm.LLVMAddIncoming(index, &incoming_values, &incoming_blocks, 2);

        llvm.LLVMPositionBuilderAtEnd(builder, exit);
        _ = llvm.LLVMBuildRetVoid(builder);
    }

    fn emitReduce(self: *Backend, kernel: KernelIR.Kernel) Error!void {
        if (kernel.opcode != .sum or kernel.inputs.len != 1 or
            !kernel.inputs[0].type.isContainer() or kernel.output.type.container != .scalar or
            kernel.inputs[0].type.scalar != kernel.output.type.scalar)
            return Error.InvalidKernel;

        const element_type = self.llvmScalarType(kernel.output.type.scalar);
        const floating_point = kernel.output.type.scalar == .f32;
        const f64_type = llvm.LLVMDoubleTypeInContext(self.context);
        const i64_type = llvm.LLVMInt64TypeInContext(self.context);
        const accumulator_type = if (floating_point) f64_type else i64_type;
        const pointer_type = llvm.LLVMPointerTypeInContext(self.context, 0);
        var parameter_types = [_]llvm.LLVMTypeRef{ pointer_type, pointer_type, i64_type };
        const function_type = llvm.LLVMFunctionType(
            llvm.LLVMVoidTypeInContext(self.context),
            &parameter_types,
            parameter_types.len,
            0,
        );
        const function_name = try self.allocator.dupeZ(u8, kernel.name);
        const function = llvm.LLVMAddFunction(self.module, function_name.ptr, function_type);
        self.nameParameters(function, kernel);
        self.addPointerAttributes(function, kernel.inputs.len);

        const entry = llvm.LLVMAppendBasicBlockInContext(self.context, function, "entry");
        const loop = llvm.LLVMAppendBasicBlockInContext(self.context, function, "loop");
        const body = llvm.LLVMAppendBasicBlockInContext(self.context, function, "body");
        const exit = llvm.LLVMAppendBasicBlockInContext(self.context, function, "exit");
        const builder = llvm.LLVMCreateBuilderInContext(self.context) orelse return Error.OutOfMemory;
        defer llvm.LLVMDisposeBuilder(builder);

        llvm.LLVMPositionBuilderAtEnd(builder, entry);
        _ = llvm.LLVMBuildBr(builder, loop);
        llvm.LLVMPositionBuilderAtEnd(builder, loop);
        const index = llvm.LLVMBuildPhi(builder, i64_type, "i");
        const accumulator = llvm.LLVMBuildPhi(builder, accumulator_type, "accumulator");
        const length = llvm.LLVMGetParam(function, 2);
        const condition = llvm.LLVMBuildICmp(builder, llvm.LLVMIntULT, index, length, "in_bounds");
        _ = llvm.LLVMBuildCondBr(builder, condition, body, exit);

        llvm.LLVMPositionBuilderAtEnd(builder, body);
        const input_pointer = llvm.LLVMGetParam(function, 0);
        var indices = [_]llvm.LLVMValueRef{index};
        const address = llvm.LLVMBuildInBoundsGEP2(builder, element_type, input_pointer, &indices, 1, "input_ptr");
        const value = llvm.LLVMBuildLoad2(builder, element_type, address, "input");
        const extended = if (floating_point)
            llvm.LLVMBuildFPExt(builder, value, f64_type, "input_f64")
        else if (kernel.output.type.scalar == .i32)
            llvm.LLVMBuildSExt(builder, value, i64_type, "input_i64")
        else
            llvm.LLVMBuildZExt(builder, value, i64_type, "input_u64");
        const accumulated = if (floating_point)
            llvm.LLVMBuildFAdd(builder, accumulator, extended, "accumulated")
        else
            llvm.LLVMBuildAdd(builder, accumulator, extended, "accumulated");
        const next = llvm.LLVMBuildAdd(builder, index, llvm.LLVMConstInt(i64_type, 1, 0), "next");
        _ = llvm.LLVMBuildBr(builder, loop);
        var index_values = [_]llvm.LLVMValueRef{ llvm.LLVMConstInt(i64_type, 0, 0), next };
        var accumulator_values = [_]llvm.LLVMValueRef{
            if (floating_point) llvm.LLVMConstReal(f64_type, 0) else llvm.LLVMConstInt(i64_type, 0, 0),
            accumulated,
        };
        var incoming_blocks = [_]llvm.LLVMBasicBlockRef{ entry, body };
        llvm.LLVMAddIncoming(index, &index_values, &incoming_blocks, 2);
        llvm.LLVMAddIncoming(accumulator, &accumulator_values, &incoming_blocks, 2);

        llvm.LLVMPositionBuilderAtEnd(builder, exit);
        const rounded = if (floating_point)
            llvm.LLVMBuildFPTrunc(builder, accumulator, element_type, "result_f32")
        else
            llvm.LLVMBuildTrunc(builder, accumulator, element_type, "result_integer");
        _ = llvm.LLVMBuildStore(builder, rounded, llvm.LLVMGetParam(function, 1));
        _ = llvm.LLVMBuildRetVoid(builder);
    }

    fn llvmScalarType(self: *Backend, scalar: @import("../ast/ast.zig").ScalarType) llvm.LLVMTypeRef {
        return switch (scalar) {
            .f32 => llvm.LLVMFloatTypeInContext(self.context),
            .i32, .u32 => llvm.LLVMInt32TypeInContext(self.context),
            else => unreachable,
        };
    }

    fn nameParameters(self: *Backend, function: llvm.LLVMValueRef, kernel: KernelIR.Kernel) void {
        _ = self;
        for (kernel.inputs, 0..) |input, index| {
            llvm.LLVMSetValueName2(llvm.LLVMGetParam(function, @intCast(index)), input.name.ptr, input.name.len);
        }
        llvm.LLVMSetValueName2(
            llvm.LLVMGetParam(function, @intCast(kernel.inputs.len)),
            kernel.output.name.ptr,
            kernel.output.name.len,
        );
        llvm.LLVMSetValueName2(llvm.LLVMGetParam(function, @intCast(kernel.inputs.len + 1)), "length", 6);
    }

    /// The runtime allocates distinct output buffers, so these aliasing and
    /// access attributes are part of the backend ABI rather than speculation.
    fn addPointerAttributes(self: *Backend, function: llvm.LLVMValueRef, input_count: usize) void {
        for (0..input_count) |index| {
            self.addEnumAttribute(function, @intCast(index + 1), "noalias");
            self.addEnumAttribute(function, @intCast(index + 1), "readonly");
        }
        const output_index: llvm.LLVMAttributeIndex = @intCast(input_count + 1);
        self.addEnumAttribute(function, output_index, "noalias");
        self.addEnumAttribute(function, output_index, "writeonly");
    }

    fn addEnumAttribute(
        self: *Backend,
        function: llvm.LLVMValueRef,
        index: llvm.LLVMAttributeIndex,
        name: []const u8,
    ) void {
        const kind = llvm.LLVMGetEnumAttributeKindForName(name.ptr, name.len);
        std.debug.assert(kind != 0);
        llvm.LLVMAddAttributeAtIndex(
            function,
            index,
            llvm.LLVMCreateEnumAttribute(self.context, kind, 0),
        );
    }

    fn verify(self: *Backend) Error!void {
        var message: [*c]u8 = null;
        if (llvm.LLVMVerifyModule(self.module, llvm.LLVMReturnStatusAction, &message) != 0) {
            logMessage("module verification failed", message);
            return Error.ModuleVerificationFailed;
        }
        if (message != null) llvm.LLVMDisposeMessage(message);
    }
};

fn ensureNativeTargetInitialized() Error!void {
    while (!target_init_mutex.tryLock()) std.atomic.spinLoopHint();
    defer target_init_mutex.unlock();

    if (target_initialized) return;
    if (llvm.LLVMInitializeNativeTarget() != 0 or llvm.LLVMInitializeNativeAsmPrinter() != 0)
        return Error.TargetInitializationFailed;
    target_initialized = true;
}

fn logMessage(prefix: []const u8, message: [*c]u8) void {
    if (message == null) {
        log.err("{s}", .{prefix});
        return;
    }
    defer llvm.LLVMDisposeMessage(message);
    log.err("{s}: {s}", .{ prefix, std.mem.span(message) });
}

const testing = std.testing;

test "LLVM backend emits and verifies an f32 add loop" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const inputs = [_]KernelIR.Parameter{
        .{ .name = "a", .type = .{ .scalar = .f32, .container = .array }, .shape = .dynamic_array },
        .{ .name = "b", .type = .{ .scalar = .f32, .container = .array }, .shape = .dynamic_array },
    };
    const kernels = [_]KernelIR.Kernel{.{
        .name = "add",
        .kind = .map,
        .opcode = .add,
        .inputs = &inputs,
        .output = .{ .name = "output", .type = .{ .scalar = .f32, .container = .array }, .shape = .dynamic_array },
    }};
    var backend = try Backend.init(allocator, "llvm_backend_test");
    defer backend.deinit();
    try backend.emit(.{ .kernels = &kernels });
    const unoptimized = try backend.toString(allocator);
    try testing.expect(std.mem.indexOf(u8, unoptimized, "define void @add") != null);
    try testing.expect(std.mem.indexOf(u8, unoptimized, "fadd float") != null);
    try testing.expect(std.mem.indexOf(u8, unoptimized, "noalias") != null);

    try backend.optimize();
    const optimized = try backend.toString(allocator);
    try testing.expect(std.mem.indexOf(u8, optimized, "define void @add") != null);
}

test "LLVM backend emits and verifies an f64-accumulated f32 sum reduction" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const inputs = [_]KernelIR.Parameter{.{
        .name = "values",
        .type = .{ .scalar = .f32, .container = .array },
        .shape = .dynamic_array,
    }};
    const kernels = [_]KernelIR.Kernel{.{
        .name = "sum",
        .kind = .reduce,
        .opcode = .sum,
        .inputs = &inputs,
        .output = .{ .name = "total", .type = .{ .scalar = .f32, .container = .scalar }, .shape = .scalar },
    }};
    var backend = try Backend.init(allocator, "llvm_reduce_test");
    defer backend.deinit();
    try backend.emit(.{ .kernels = &kernels });
    const text = try backend.toString(allocator);
    try testing.expect(std.mem.indexOf(u8, text, "phi double") != null);
    try testing.expect(std.mem.indexOf(u8, text, "fpext float") != null);
    try testing.expect(std.mem.indexOf(u8, text, "fptrunc double") != null);
    try testing.expect(std.mem.indexOf(u8, text, "store float") != null);
}
