const std = @import("std");
const KernelIR = @import("../ir/kernel.zig");
const GraphIR = @import("../ir/tir.zig");
const Ast = @import("../ast/ast.zig");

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
        for (program.functions) |function| try self.emitPureFunction(function, program.functions);
        for (program.kernels) |kernel| switch (kernel.kind) {
            .structured => try self.emitStructured(kernel),
            .map => try self.emitMap(kernel),
            .reduce => try self.emitReduce(kernel),
            .matmul => try self.emitMatmul(kernel),
            .stencil => try self.emitStencil(kernel),
            .fused_map => try self.emitFusedMap(kernel),
        };
        try self.verify();
    }

    fn emitPureFunction(self: *Backend, function: Ast.FunctionDeclaration, functions: []const Ast.FunctionDeclaration) Error!void {
        const return_scalar = scalarType(function.return_type) orelse return Error.InvalidKernel;
        const parameter_types = try self.allocator.alloc(llvm.LLVMTypeRef, function.params.len);
        for (function.params, parameter_types) |parameter, *parameter_type|
            parameter_type.* = self.llvmScalarType(scalarType(parameter.type_expr) orelse return Error.InvalidKernel);
        const function_type = llvm.LLVMFunctionType(
            self.llvmScalarType(return_scalar),
            parameter_types.ptr,
            @intCast(parameter_types.len),
            0,
        );
        const name = try self.allocator.dupeZ(u8, function.name);
        const llvm_function = llvm.LLVMAddFunction(self.module, name.ptr, function_type);
        const entry = llvm.LLVMAppendBasicBlockInContext(self.context, llvm_function, "entry");
        const builder = llvm.LLVMCreateBuilderInContext(self.context) orelse return Error.OutOfMemory;
        defer llvm.LLVMDisposeBuilder(builder);
        llvm.LLVMPositionBuilderAtEnd(builder, entry);
        var emitter = PureFunctionEmitter.init(self, builder, llvm_function, functions, return_scalar);
        for (function.params, 0..) |parameter, index| {
            const scalar = scalarType(parameter.type_expr) orelse return Error.InvalidKernel;
            const value = llvm.LLVMGetParam(llvm_function, @intCast(index));
            llvm.LLVMSetValueName2(value, parameter.name.ptr, parameter.name.len);
            try emitter.symbols.put(parameter.name, .{ .value = value, .scalar = scalar });
        }
        try emitter.emitBlock(function.body);
        if (llvm.LLVMGetBasicBlockTerminator(llvm.LLVMGetInsertBlock(builder)) == null)
            _ = llvm.LLVMBuildUnreachable(builder);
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

    /// Lowers the portable structured-kernel subset to ordinary native LLVM
    /// functions. Dimensions are explicit ABI parameters so benchmark inputs
    /// never depend on hidden global state or backend-specific shape guesses.
    fn emitStructured(self: *Backend, kernel: KernelIR.Kernel) Error!void {
        const body = kernel.structured_body orelse return Error.InvalidKernel;
        const dimensions = try collectKernelDimensions(self.allocator, kernel);
        const pointer_type = llvm.LLVMPointerTypeInContext(self.context, 0);
        const i64_type = llvm.LLVMInt64TypeInContext(self.context);
        const dimension_parameter_count = @max(dimensions.len, 1);
        const parameter_count = kernel.inputs.len + 1 + dimension_parameter_count;
        const parameter_types = try self.allocator.alloc(llvm.LLVMTypeRef, parameter_count);
        for (kernel.inputs, 0..) |input, index| {
            parameter_types[index] = if (input.type.isContainer()) pointer_type else self.llvmScalarType(input.type.scalar);
        }
        parameter_types[kernel.inputs.len] = pointer_type;
        for (parameter_types[kernel.inputs.len + 1 ..]) |*parameter_type| parameter_type.* = i64_type;

        const function_type = llvm.LLVMFunctionType(
            llvm.LLVMVoidTypeInContext(self.context),
            parameter_types.ptr,
            @intCast(parameter_types.len),
            0,
        );
        const function_name = try self.allocator.dupeZ(u8, kernel.name);
        const function = llvm.LLVMAddFunction(self.module, function_name.ptr, function_type);
        const entry = llvm.LLVMAppendBasicBlockInContext(self.context, function, "entry");
        const builder = llvm.LLVMCreateBuilderInContext(self.context) orelse return Error.OutOfMemory;
        defer llvm.LLVMDisposeBuilder(builder);
        llvm.LLVMPositionBuilderAtEnd(builder, entry);

        var emitter = StructuredEmitter.init(self, builder, function, kernel);
        for (kernel.inputs, 0..) |input, index| {
            const value = llvm.LLVMGetParam(function, @intCast(index));
            llvm.LLVMSetValueName2(value, input.name.ptr, input.name.len);
            try emitter.symbols.put(input.name, if (input.type.isContainer())
                .{ .buffer = .{ .pointer = value, .type = input.type, .shape = input.shape } }
            else
                .{ .value = .{ .value = value, .scalar = input.type.scalar } });
        }
        const output = llvm.LLVMGetParam(function, @intCast(kernel.inputs.len));
        llvm.LLVMSetValueName2(output, kernel.output.name.ptr, kernel.output.name.len);
        try emitter.symbols.put(kernel.output.name, .{ .buffer = .{ .pointer = output, .type = kernel.output.type, .shape = kernel.output.shape } });
        for (dimensions, 0..) |name, index| {
            const value = llvm.LLVMGetParam(function, @intCast(kernel.inputs.len + 1 + index));
            llvm.LLVMSetValueName2(value, name.ptr, name.len);
            try emitter.symbols.put(name, .{ .value = .{ .value = value, .scalar = .u64 } });
        }
        if (dimensions.len == 0) {
            const value = llvm.LLVMGetParam(function, @intCast(kernel.inputs.len + 1));
            llvm.LLVMSetValueName2(value, "element_count", "element_count".len);
        }
        try emitter.emitBlock(body);
        if (llvm.LLVMGetBasicBlockTerminator(llvm.LLVMGetInsertBlock(builder)) == null)
            _ = llvm.LLVMBuildRetVoid(builder);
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
            .matmul, .box_blur_3x3, .fused => return Error.InvalidKernel,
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

    fn emitMatmul(self: *Backend, kernel: KernelIR.Kernel) Error!void {
        if (kernel.opcode != .matmul or kernel.inputs.len != 2 or
            kernel.inputs[0].type.container != .matrix or kernel.inputs[1].type.container != .matrix or
            kernel.output.type.container != .matrix or
            kernel.inputs[0].type.scalar != kernel.inputs[1].type.scalar or
            kernel.inputs[0].type.scalar != kernel.output.type.scalar)
            return Error.InvalidKernel;

        const element_type = self.llvmScalarType(kernel.output.type.scalar);
        const floating_point = kernel.output.type.scalar == .f32;
        const i64_type = llvm.LLVMInt64TypeInContext(self.context);
        const pointer_type = llvm.LLVMPointerTypeInContext(self.context, 0);
        var parameter_types = [_]llvm.LLVMTypeRef{
            pointer_type,
            pointer_type,
            pointer_type,
            i64_type,
            i64_type,
            i64_type,
        };
        const function_type = llvm.LLVMFunctionType(
            llvm.LLVMVoidTypeInContext(self.context),
            &parameter_types,
            parameter_types.len,
            0,
        );
        const function_name = try self.allocator.dupeZ(u8, kernel.name);
        const function = llvm.LLVMAddFunction(self.module, function_name.ptr, function_type);
        self.nameParameters(function, kernel);
        self.addPointerAttributes(function, 2);

        const entry = llvm.LLVMAppendBasicBlockInContext(self.context, function, "entry");
        const outer_loop = llvm.LLVMAppendBasicBlockInContext(self.context, function, "outer.loop");
        const outer_body = llvm.LLVMAppendBasicBlockInContext(self.context, function, "outer.body");
        const inner_loop = llvm.LLVMAppendBasicBlockInContext(self.context, function, "inner.loop");
        const inner_body = llvm.LLVMAppendBasicBlockInContext(self.context, function, "inner.body");
        const inner_exit = llvm.LLVMAppendBasicBlockInContext(self.context, function, "inner.exit");
        const exit = llvm.LLVMAppendBasicBlockInContext(self.context, function, "exit");
        const builder = llvm.LLVMCreateBuilderInContext(self.context) orelse return Error.OutOfMemory;
        defer llvm.LLVMDisposeBuilder(builder);

        const rows = llvm.LLVMGetParam(function, 3);
        const inner_size = llvm.LLVMGetParam(function, 4);
        const columns = llvm.LLVMGetParam(function, 5);
        const output_count = blk: {
            llvm.LLVMPositionBuilderAtEnd(builder, entry);
            const count = llvm.LLVMBuildMul(builder, rows, columns, "output.count");
            _ = llvm.LLVMBuildBr(builder, outer_loop);
            break :blk count;
        };

        llvm.LLVMPositionBuilderAtEnd(builder, outer_loop);
        const output_index = llvm.LLVMBuildPhi(builder, i64_type, "output.index");
        const output_in_bounds = llvm.LLVMBuildICmp(builder, llvm.LLVMIntULT, output_index, output_count, "output.in.bounds");
        _ = llvm.LLVMBuildCondBr(builder, output_in_bounds, outer_body, exit);

        llvm.LLVMPositionBuilderAtEnd(builder, outer_body);
        const row = llvm.LLVMBuildUDiv(builder, output_index, columns, "row");
        const column = llvm.LLVMBuildURem(builder, output_index, columns, "column");
        _ = llvm.LLVMBuildBr(builder, inner_loop);

        llvm.LLVMPositionBuilderAtEnd(builder, inner_loop);
        const inner_index = llvm.LLVMBuildPhi(builder, i64_type, "inner.index");
        const accumulator = llvm.LLVMBuildPhi(builder, element_type, "accumulator");
        const inner_in_bounds = llvm.LLVMBuildICmp(builder, llvm.LLVMIntULT, inner_index, inner_size, "inner.in.bounds");
        _ = llvm.LLVMBuildCondBr(builder, inner_in_bounds, inner_body, inner_exit);

        llvm.LLVMPositionBuilderAtEnd(builder, inner_body);
        const left_index = llvm.LLVMBuildAdd(
            builder,
            llvm.LLVMBuildMul(builder, row, inner_size, "left.row.offset"),
            inner_index,
            "left.index",
        );
        const right_index = llvm.LLVMBuildAdd(
            builder,
            llvm.LLVMBuildMul(builder, inner_index, columns, "right.row.offset"),
            column,
            "right.index",
        );
        var left_indices = [_]llvm.LLVMValueRef{left_index};
        var right_indices = [_]llvm.LLVMValueRef{right_index};
        const left_address = llvm.LLVMBuildInBoundsGEP2(builder, element_type, llvm.LLVMGetParam(function, 0), &left_indices, 1, "left.ptr");
        const right_address = llvm.LLVMBuildInBoundsGEP2(builder, element_type, llvm.LLVMGetParam(function, 1), &right_indices, 1, "right.ptr");
        const left_value = llvm.LLVMBuildLoad2(builder, element_type, left_address, "left.value");
        const right_value = llvm.LLVMBuildLoad2(builder, element_type, right_address, "right.value");
        const product = if (floating_point)
            llvm.LLVMBuildFMul(builder, left_value, right_value, "product")
        else
            llvm.LLVMBuildMul(builder, left_value, right_value, "product");
        const accumulated = if (floating_point)
            llvm.LLVMBuildFAdd(builder, accumulator, product, "accumulated")
        else
            llvm.LLVMBuildAdd(builder, accumulator, product, "accumulated");
        const next_inner = llvm.LLVMBuildAdd(builder, inner_index, llvm.LLVMConstInt(i64_type, 1, 0), "next.inner");
        _ = llvm.LLVMBuildBr(builder, inner_loop);

        var inner_values = [_]llvm.LLVMValueRef{ llvm.LLVMConstInt(i64_type, 0, 0), next_inner };
        var accumulator_values = [_]llvm.LLVMValueRef{
            if (floating_point) llvm.LLVMConstReal(element_type, 0) else llvm.LLVMConstInt(element_type, 0, 0),
            accumulated,
        };
        var inner_blocks = [_]llvm.LLVMBasicBlockRef{ outer_body, inner_body };
        llvm.LLVMAddIncoming(inner_index, &inner_values, &inner_blocks, 2);
        llvm.LLVMAddIncoming(accumulator, &accumulator_values, &inner_blocks, 2);

        llvm.LLVMPositionBuilderAtEnd(builder, inner_exit);
        var output_indices = [_]llvm.LLVMValueRef{output_index};
        const output_address = llvm.LLVMBuildInBoundsGEP2(builder, element_type, llvm.LLVMGetParam(function, 2), &output_indices, 1, "output.ptr");
        _ = llvm.LLVMBuildStore(builder, accumulator, output_address);
        const next_output = llvm.LLVMBuildAdd(builder, output_index, llvm.LLVMConstInt(i64_type, 1, 0), "next.output");
        _ = llvm.LLVMBuildBr(builder, outer_loop);
        var output_values = [_]llvm.LLVMValueRef{ llvm.LLVMConstInt(i64_type, 0, 0), next_output };
        var output_blocks = [_]llvm.LLVMBasicBlockRef{ entry, inner_exit };
        llvm.LLVMAddIncoming(output_index, &output_values, &output_blocks, 2);

        llvm.LLVMPositionBuilderAtEnd(builder, exit);
        _ = llvm.LLVMBuildRetVoid(builder);
    }

    fn emitStencil(self: *Backend, kernel: KernelIR.Kernel) Error!void {
        if (kernel.opcode != .box_blur_3x3 or kernel.inputs.len != 1 or
            kernel.inputs[0].type.container != .matrix or kernel.output.type.container != .matrix or
            kernel.inputs[0].type.scalar != .f32 or kernel.output.type.scalar != .f32)
            return Error.InvalidKernel;
        const i64_type = llvm.LLVMInt64TypeInContext(self.context);
        const f32_type = llvm.LLVMFloatTypeInContext(self.context);
        const pointer_type = llvm.LLVMPointerTypeInContext(self.context, 0);
        var parameter_types = [_]llvm.LLVMTypeRef{ pointer_type, pointer_type, i64_type, i64_type };
        const function_type = llvm.LLVMFunctionType(llvm.LLVMVoidTypeInContext(self.context), &parameter_types, parameter_types.len, 0);
        const name = try self.allocator.dupeZ(u8, kernel.name);
        const function = llvm.LLVMAddFunction(self.module, name.ptr, function_type);
        llvm.LLVMSetValueName2(llvm.LLVMGetParam(function, 0), "input", 5);
        llvm.LLVMSetValueName2(llvm.LLVMGetParam(function, 1), "output", 6);
        llvm.LLVMSetValueName2(llvm.LLVMGetParam(function, 2), "rows", 4);
        llvm.LLVMSetValueName2(llvm.LLVMGetParam(function, 3), "columns", 7);
        self.addPointerAttributes(function, 1);
        const entry = llvm.LLVMAppendBasicBlockInContext(self.context, function, "entry");
        const loop = llvm.LLVMAppendBasicBlockInContext(self.context, function, "loop");
        const body = llvm.LLVMAppendBasicBlockInContext(self.context, function, "body");
        const exit = llvm.LLVMAppendBasicBlockInContext(self.context, function, "exit");
        const builder = llvm.LLVMCreateBuilderInContext(self.context) orelse return Error.OutOfMemory;
        defer llvm.LLVMDisposeBuilder(builder);
        const zero = llvm.LLVMConstInt(i64_type, 0, 0);
        const one = llvm.LLVMConstInt(i64_type, 1, 0);
        llvm.LLVMPositionBuilderAtEnd(builder, entry);
        const count = llvm.LLVMBuildMul(builder, llvm.LLVMGetParam(function, 2), llvm.LLVMGetParam(function, 3), "count");
        _ = llvm.LLVMBuildBr(builder, loop);
        llvm.LLVMPositionBuilderAtEnd(builder, loop);
        const index = llvm.LLVMBuildPhi(builder, i64_type, "index");
        const in_bounds = llvm.LLVMBuildICmp(builder, llvm.LLVMIntULT, index, count, "in.bounds");
        _ = llvm.LLVMBuildCondBr(builder, in_bounds, body, exit);
        llvm.LLVMPositionBuilderAtEnd(builder, body);
        const columns = llvm.LLVMGetParam(function, 3);
        const rows = llvm.LLVMGetParam(function, 2);
        const row = llvm.LLVMBuildUDiv(builder, index, columns, "row");
        const column = llvm.LLVMBuildURem(builder, index, columns, "column");
        const row_prev = llvm.LLVMBuildSelect(builder, llvm.LLVMBuildICmp(builder, llvm.LLVMIntEQ, row, zero, "row.first"), zero, llvm.LLVMBuildSub(builder, row, one, "row.prev.raw"), "row.prev");
        const row_next_raw = llvm.LLVMBuildAdd(builder, row, one, "row.next.raw");
        const row_next = llvm.LLVMBuildSelect(builder, llvm.LLVMBuildICmp(builder, llvm.LLVMIntULT, row_next_raw, rows, "row.next.valid"), row_next_raw, llvm.LLVMBuildSub(builder, rows, one, "row.last"), "row.next");
        const column_prev = llvm.LLVMBuildSelect(builder, llvm.LLVMBuildICmp(builder, llvm.LLVMIntEQ, column, zero, "column.first"), zero, llvm.LLVMBuildSub(builder, column, one, "column.prev.raw"), "column.prev");
        const column_next_raw = llvm.LLVMBuildAdd(builder, column, one, "column.next.raw");
        const column_next = llvm.LLVMBuildSelect(builder, llvm.LLVMBuildICmp(builder, llvm.LLVMIntULT, column_next_raw, columns, "column.next.valid"), column_next_raw, llvm.LLVMBuildSub(builder, columns, one, "column.last"), "column.next");
        const sample_rows = [_]llvm.LLVMValueRef{ row_prev, row, row_next };
        const sample_columns = [_]llvm.LLVMValueRef{ column_prev, column, column_next };
        var total = llvm.LLVMConstReal(f32_type, 0);
        for (sample_rows) |sample_row| for (sample_columns) |sample_column| {
            const sample_index = llvm.LLVMBuildAdd(builder, llvm.LLVMBuildMul(builder, sample_row, columns, "sample.row"), sample_column, "sample.index");
            var indices = [_]llvm.LLVMValueRef{sample_index};
            const pointer = llvm.LLVMBuildInBoundsGEP2(builder, f32_type, llvm.LLVMGetParam(function, 0), &indices, 1, "sample.ptr");
            total = llvm.LLVMBuildFAdd(builder, total, llvm.LLVMBuildLoad2(builder, f32_type, pointer, "sample"), "blur.sum");
        };
        const blurred = llvm.LLVMBuildFDiv(builder, total, llvm.LLVMConstReal(f32_type, 9), "blurred");
        var output_indices = [_]llvm.LLVMValueRef{index};
        const output_pointer = llvm.LLVMBuildInBoundsGEP2(builder, f32_type, llvm.LLVMGetParam(function, 1), &output_indices, 1, "output.ptr");
        _ = llvm.LLVMBuildStore(builder, blurred, output_pointer);
        const next = llvm.LLVMBuildAdd(builder, index, one, "next");
        _ = llvm.LLVMBuildBr(builder, loop);
        var incoming_values = [_]llvm.LLVMValueRef{ zero, next };
        var incoming_blocks = [_]llvm.LLVMBasicBlockRef{ entry, body };
        llvm.LLVMAddIncoming(index, &incoming_values, &incoming_blocks, 2);
        llvm.LLVMPositionBuilderAtEnd(builder, exit);
        _ = llvm.LLVMBuildRetVoid(builder);
    }

    fn emitFusedMap(self: *Backend, kernel: KernelIR.Kernel) Error!void {
        const fused = kernel.fused_map orelse return Error.InvalidKernel;
        if (kernel.opcode != .fused or kernel.inputs.len == 0 or kernel.inputs.len > 2 or
            !kernel.output.type.isContainer() or fused.steps.len < 2)
            return Error.InvalidKernel;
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
            var indices = [_]llvm.LLVMValueRef{index};
            const address = llvm.LLVMBuildInBoundsGEP2(
                builder,
                element_type,
                llvm.LLVMGetParam(function, @intCast(input_index)),
                &indices,
                1,
                "input.ptr",
            );
            input_value.* = llvm.LLVMBuildLoad2(builder, element_type, address, "input");
        }
        const step_values = try self.allocator.alloc(llvm.LLVMValueRef, fused.steps.len);
        for (fused.steps, 0..) |step, step_index| {
            if (step.sources.len == 0) return Error.InvalidKernel;
            const completed = step_values[0..step_index];
            const left = try fusedLlvmValue(step.sources[0], input_values, completed);
            step_values[step_index] = switch (step.opcode) {
                .identity => left,
                .square => if (floating_point)
                    llvm.LLVMBuildFMul(builder, left, left, "fused.square")
                else
                    llvm.LLVMBuildMul(builder, left, left, "fused.square"),
                .add, .multiply => binary: {
                    if (step.sources.len != 2) return Error.InvalidKernel;
                    const right = try fusedLlvmValue(step.sources[1], input_values, completed);
                    break :binary if (step.opcode == .add)
                        if (floating_point)
                            llvm.LLVMBuildFAdd(builder, left, right, "fused.add")
                        else
                            llvm.LLVMBuildAdd(builder, left, right, "fused.add")
                    else if (floating_point)
                        llvm.LLVMBuildFMul(builder, left, right, "fused.multiply")
                    else
                        llvm.LLVMBuildMul(builder, left, right, "fused.multiply");
                },
                else => return Error.InvalidKernel,
            };
        }
        const output_pointer = llvm.LLVMGetParam(function, @intCast(kernel.inputs.len));
        var output_indices = [_]llvm.LLVMValueRef{index};
        const output_address = llvm.LLVMBuildInBoundsGEP2(builder, element_type, output_pointer, &output_indices, 1, "output.ptr");
        _ = llvm.LLVMBuildStore(builder, step_values[step_values.len - 1], output_address);
        const next = llvm.LLVMBuildAdd(builder, index, llvm.LLVMConstInt(i64_type, 1, 0), "next");
        _ = llvm.LLVMBuildBr(builder, loop);
        var incoming_values = [_]llvm.LLVMValueRef{ llvm.LLVMConstInt(i64_type, 0, 0), next };
        var incoming_blocks = [_]llvm.LLVMBasicBlockRef{ entry, body };
        llvm.LLVMAddIncoming(index, &incoming_values, &incoming_blocks, 2);
        llvm.LLVMPositionBuilderAtEnd(builder, exit);
        _ = llvm.LLVMBuildRetVoid(builder);
    }

    fn llvmScalarType(self: *Backend, scalar: @import("../ast/ast.zig").ScalarType) llvm.LLVMTypeRef {
        return switch (scalar) {
            .bool => llvm.LLVMInt1TypeInContext(self.context),
            .i8, .u8 => llvm.LLVMInt8TypeInContext(self.context),
            .i16, .u16 => llvm.LLVMInt16TypeInContext(self.context),
            .f32 => llvm.LLVMFloatTypeInContext(self.context),
            .i32, .u32 => llvm.LLVMInt32TypeInContext(self.context),
            .i64, .u64 => llvm.LLVMInt64TypeInContext(self.context),
            .f16 => llvm.LLVMHalfTypeInContext(self.context),
            .f64 => llvm.LLVMDoubleTypeInContext(self.context),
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
        if (kernel.kind == .matmul) {
            llvm.LLVMSetValueName2(llvm.LLVMGetParam(function, 3), "rows", 4);
            llvm.LLVMSetValueName2(llvm.LLVMGetParam(function, 4), "inner", 5);
            llvm.LLVMSetValueName2(llvm.LLVMGetParam(function, 5), "columns", 7);
        } else {
            llvm.LLVMSetValueName2(llvm.LLVMGetParam(function, @intCast(kernel.inputs.len + 1)), "length", 6);
        }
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

const StructuredValue = struct { value: llvm.LLVMValueRef, scalar: Ast.ScalarType };

const PureFunctionEmitter = struct {
    backend: *Backend,
    builder: llvm.LLVMBuilderRef,
    function: llvm.LLVMValueRef,
    functions: []const Ast.FunctionDeclaration,
    return_scalar: Ast.ScalarType,
    symbols: std.StringHashMap(StructuredValue),

    fn init(backend: *Backend, builder: llvm.LLVMBuilderRef, function: llvm.LLVMValueRef, functions: []const Ast.FunctionDeclaration, return_scalar: Ast.ScalarType) PureFunctionEmitter {
        return .{ .backend = backend, .builder = builder, .function = function, .functions = functions, .return_scalar = return_scalar, .symbols = std.StringHashMap(StructuredValue).init(backend.allocator) };
    }

    fn emitBlock(self: *PureFunctionEmitter, block: Ast.Block) Error!void {
        for (block.statements) |statement| {
            if (llvm.LLVMGetBasicBlockTerminator(llvm.LLVMGetInsertBlock(self.builder)) != null) break;
            try self.emitStatement(statement.*);
        }
    }

    fn emitStatement(self: *PureFunctionEmitter, statement: Ast.Statement) Error!void {
        switch (statement) {
            .variable => |variable| {
                const value = try self.emitExpression(variable.initializer.*);
                const target = if (variable.declared_type) |declared| scalarType(declared) orelse return Error.InvalidKernel else value.scalar;
                try self.symbols.put(variable.name.name, try self.cast(value, target));
            },
            .assignment => |assignment| {
                const name = switch (assignment.target.*) {
                    .name => |name| name.name,
                    else => return Error.InvalidKernel,
                };
                const previous = self.symbols.get(name) orelse return Error.InvalidKernel;
                try self.symbols.put(name, try self.cast(try self.emitExpression(assignment.value.*), previous.scalar));
            },
            .conditional => |conditional| try self.emitConditional(conditional),
            .loop => return Error.InvalidKernel,
            .return_value => |expression| {
                const value = expression orelse return Error.InvalidKernel;
                const result = try self.cast(try self.emitExpression(value.*), self.return_scalar);
                _ = llvm.LLVMBuildRet(self.builder, result.value);
            },
            .expression => |expression| _ = try self.emitExpression(expression.*),
        }
    }

    fn emitConditional(self: *PureFunctionEmitter, conditional: Ast.Conditional) Error!void {
        const condition = try self.cast(try self.emitExpression(conditional.condition.*), .bool);
        const then_block = llvm.LLVMAppendBasicBlockInContext(self.backend.context, self.function, "if.then");
        const else_block = llvm.LLVMAppendBasicBlockInContext(self.backend.context, self.function, "if.else");
        const merge_block = llvm.LLVMAppendBasicBlockInContext(self.backend.context, self.function, "if.end");
        _ = llvm.LLVMBuildCondBr(self.builder, condition.value, then_block, else_block);
        llvm.LLVMPositionBuilderAtEnd(self.builder, then_block);
        try self.emitBlock(conditional.then_block);
        if (llvm.LLVMGetBasicBlockTerminator(llvm.LLVMGetInsertBlock(self.builder)) == null) _ = llvm.LLVMBuildBr(self.builder, merge_block);
        llvm.LLVMPositionBuilderAtEnd(self.builder, else_block);
        if (conditional.else_block) |alternative| try self.emitBlock(alternative);
        if (llvm.LLVMGetBasicBlockTerminator(llvm.LLVMGetInsertBlock(self.builder)) == null) _ = llvm.LLVMBuildBr(self.builder, merge_block);
        llvm.LLVMPositionBuilderAtEnd(self.builder, merge_block);
    }

    fn emitExpression(self: *PureFunctionEmitter, expression: Ast.Expression) Error!StructuredValue {
        return switch (expression) {
            .integer => |literal| .{ .value = llvm.LLVMConstInt(llvm.LLVMInt64TypeInContext(self.backend.context), std.fmt.parseInt(u64, literal.value, 10) catch return Error.InvalidKernel, 0), .scalar = .i64 },
            .floating => |literal| .{ .value = llvm.LLVMConstReal(llvm.LLVMFloatTypeInContext(self.backend.context), std.fmt.parseFloat(f64, literal.value) catch return Error.InvalidKernel), .scalar = .f32 },
            .boolean => |literal| .{ .value = llvm.LLVMConstInt(llvm.LLVMInt1TypeInContext(self.backend.context), @intFromBool(literal.value), 0), .scalar = .bool },
            .name => |name| self.symbols.get(name.name) orelse Error.InvalidKernel,
            .unary => |unary| try self.emitUnary(unary),
            .binary => |binary| try self.emitBinary(binary),
            .call => |call| try self.emitCall(call),
            .index => return Error.InvalidKernel,
        };
    }

    fn emitCall(self: *PureFunctionEmitter, call: Ast.CallExpression) Error!StructuredValue {
        var declaration: ?Ast.FunctionDeclaration = null;
        for (self.functions) |candidate| if (std.mem.eql(u8, candidate.name, call.callee.name)) {
            declaration = candidate;
            break;
        };
        const target = declaration orelse return Error.InvalidKernel;
        if (target.params.len != call.arguments.len) return Error.InvalidKernel;
        const name = try self.backend.allocator.dupeZ(u8, target.name);
        const function = llvm.LLVMGetNamedFunction(self.backend.module, name.ptr) orelse return Error.InvalidKernel;
        const arguments = try self.backend.allocator.alloc(llvm.LLVMValueRef, call.arguments.len);
        const parameter_types = try self.backend.allocator.alloc(llvm.LLVMTypeRef, call.arguments.len);
        for (call.arguments, target.params, arguments, parameter_types) |argument, parameter, *result, *parameter_type| {
            const scalar = scalarType(parameter.type_expr) orelse return Error.InvalidKernel;
            result.* = (try self.cast(try self.emitExpression(argument.*), scalar)).value;
            parameter_type.* = self.backend.llvmScalarType(scalar);
        }
        const return_type = scalarType(target.return_type) orelse return Error.InvalidKernel;
        const function_type = llvm.LLVMFunctionType(self.backend.llvmScalarType(return_type), parameter_types.ptr, @intCast(parameter_types.len), 0);
        return .{ .value = llvm.LLVMBuildCall2(self.builder, function_type, function, arguments.ptr, @intCast(arguments.len), "call"), .scalar = return_type };
    }

    fn emitUnary(self: *PureFunctionEmitter, unary: Ast.UnaryExpression) Error!StructuredValue {
        const operand = try self.emitExpression(unary.operand.*);
        return switch (unary.operator) {
            .logical_not => blk: {
                const value = try self.cast(operand, .bool);
                break :blk .{ .value = llvm.LLVMBuildNot(self.builder, value.value, "not"), .scalar = .bool };
            },
            .negate => if (isFloating(operand.scalar)) .{ .value = llvm.LLVMBuildFNeg(self.builder, operand.value, "negate"), .scalar = operand.scalar } else .{ .value = llvm.LLVMBuildNeg(self.builder, operand.value, "negate"), .scalar = operand.scalar },
        };
    }

    fn emitBinary(self: *PureFunctionEmitter, binary: Ast.BinaryExpression) Error!StructuredValue {
        var left = try self.emitExpression(binary.left.*);
        var right = try self.emitExpression(binary.right.*);
        const scalar = commonNumericType(left.scalar, right.scalar) orelse return Error.InvalidKernel;
        left = try self.cast(left, scalar);
        right = try self.cast(right, scalar);
        const floating = isFloating(scalar);
        const result = switch (binary.operator) {
            .add => if (floating) llvm.LLVMBuildFAdd(self.builder, left.value, right.value, "add") else llvm.LLVMBuildAdd(self.builder, left.value, right.value, "add"),
            .subtract => if (floating) llvm.LLVMBuildFSub(self.builder, left.value, right.value, "sub") else llvm.LLVMBuildSub(self.builder, left.value, right.value, "sub"),
            .multiply => if (floating) llvm.LLVMBuildFMul(self.builder, left.value, right.value, "mul") else llvm.LLVMBuildMul(self.builder, left.value, right.value, "mul"),
            .divide => if (floating) llvm.LLVMBuildFDiv(self.builder, left.value, right.value, "div") else if (isSigned(scalar)) llvm.LLVMBuildSDiv(self.builder, left.value, right.value, "div") else llvm.LLVMBuildUDiv(self.builder, left.value, right.value, "div"),
            .remainder => if (floating) llvm.LLVMBuildFRem(self.builder, left.value, right.value, "rem") else if (isSigned(scalar)) llvm.LLVMBuildSRem(self.builder, left.value, right.value, "rem") else llvm.LLVMBuildURem(self.builder, left.value, right.value, "rem"),
            .equal, .not_equal, .less, .less_equal, .greater, .greater_equal => return .{ .value = if (floating) llvm.LLVMBuildFCmp(self.builder, floatPredicate(binary.operator), left.value, right.value, "compare") else llvm.LLVMBuildICmp(self.builder, integerPredicate(binary.operator, isSigned(scalar)), left.value, right.value, "compare"), .scalar = .bool },
        };
        return .{ .value = result, .scalar = scalar };
    }

    fn cast(self: *PureFunctionEmitter, value: StructuredValue, target: Ast.ScalarType) Error!StructuredValue {
        if (value.scalar == target) return value;
        const target_type = self.backend.llvmScalarType(target);
        if (isFloating(target) and isInteger(value.scalar)) return .{ .value = if (isSigned(value.scalar)) llvm.LLVMBuildSIToFP(self.builder, value.value, target_type, "to.float") else llvm.LLVMBuildUIToFP(self.builder, value.value, target_type, "to.float"), .scalar = target };
        if (value.scalar == .f32 and target == .f64) return .{ .value = llvm.LLVMBuildFPExt(self.builder, value.value, target_type, "extend.float"), .scalar = target };
        if (value.scalar == .f64 and target == .f32) return .{ .value = llvm.LLVMBuildFPTrunc(self.builder, value.value, target_type, "truncate.float"), .scalar = target };
        if (isInteger(target) and isInteger(value.scalar)) {
            const result = if (scalarBits(value.scalar) < scalarBits(target)) if (isSigned(value.scalar)) llvm.LLVMBuildSExt(self.builder, value.value, target_type, "extend") else llvm.LLVMBuildZExt(self.builder, value.value, target_type, "extend") else if (scalarBits(value.scalar) > scalarBits(target)) llvm.LLVMBuildTrunc(self.builder, value.value, target_type, "truncate") else value.value;
            return .{ .value = result, .scalar = target };
        }
        return Error.InvalidKernel;
    }
};
const StructuredBuffer = struct {
    pointer: llvm.LLVMValueRef,
    type: KernelIR.Type,
    shape: Ast.Shape,
};
const StructuredSymbol = union(enum) {
    value: StructuredValue,
    address: struct { pointer: llvm.LLVMValueRef, scalar: Ast.ScalarType },
    buffer: StructuredBuffer,
};

const StructuredEmitter = struct {
    backend: *Backend,
    builder: llvm.LLVMBuilderRef,
    function: llvm.LLVMValueRef,
    kernel: KernelIR.Kernel,
    symbols: std.StringHashMap(StructuredSymbol),
    block_sequence: usize = 0,

    fn init(backend: *Backend, builder: llvm.LLVMBuilderRef, function: llvm.LLVMValueRef, kernel: KernelIR.Kernel) StructuredEmitter {
        return .{
            .backend = backend,
            .builder = builder,
            .function = function,
            .kernel = kernel,
            .symbols = std.StringHashMap(StructuredSymbol).init(backend.allocator),
        };
    }

    fn emitBlock(self: *StructuredEmitter, block: Ast.Block) Error!void {
        for (block.statements) |statement| {
            if (llvm.LLVMGetBasicBlockTerminator(llvm.LLVMGetInsertBlock(self.builder)) != null) break;
            try self.emitStatement(statement.*);
        }
    }

    fn emitStatement(self: *StructuredEmitter, statement: Ast.Statement) Error!void {
        switch (statement) {
            .variable => |variable| {
                const initializer = try self.emitExpression(variable.initializer.*);
                const declared_scalar = if (variable.declared_type) |declared| scalarType(declared) orelse return Error.InvalidKernel else initializer.scalar;
                const value = try self.cast(initializer, declared_scalar);
                const variable_name = try self.backend.allocator.dupeZ(u8, variable.name.name);
                const address = llvm.LLVMBuildAlloca(self.builder, self.backend.llvmScalarType(declared_scalar), variable_name.ptr);
                _ = llvm.LLVMBuildStore(self.builder, value.value, address);
                try self.symbols.put(variable.name.name, .{ .address = .{ .pointer = address, .scalar = declared_scalar } });
            },
            .assignment => |assignment| try self.emitAssignment(assignment),
            .conditional => |conditional| try self.emitConditional(conditional),
            .loop => |loop| try self.emitLoop(loop),
            .return_value => |optional| {
                if (optional) |expression| {
                    const result = try self.emitExpression(expression.*);
                    const output = switch (self.symbols.get(self.kernel.output.name) orelse return Error.InvalidKernel) {
                        .buffer => |buffer| buffer,
                        else => return Error.InvalidKernel,
                    };
                    const casted = try self.cast(result, output.type.scalar);
                    _ = llvm.LLVMBuildStore(self.builder, casted.value, output.pointer);
                }
                _ = llvm.LLVMBuildRetVoid(self.builder);
            },
            .expression => |expression| _ = try self.emitExpression(expression.*),
        }
    }

    fn emitAssignment(self: *StructuredEmitter, assignment: Ast.Assignment) Error!void {
        const source = try self.emitExpression(assignment.value.*);
        switch (assignment.target.*) {
            .name => |name| switch (self.symbols.get(name.name) orelse return Error.InvalidKernel) {
                .address => |address| {
                    const casted = try self.cast(source, address.scalar);
                    _ = llvm.LLVMBuildStore(self.builder, casted.value, address.pointer);
                },
                .buffer => |buffer| {
                    if (buffer.type.container != .scalar) return Error.InvalidKernel;
                    const casted = try self.cast(source, buffer.type.scalar);
                    _ = llvm.LLVMBuildStore(self.builder, casted.value, buffer.pointer);
                },
                else => return Error.InvalidKernel,
            },
            .index => |index| {
                const buffer = try self.resolveIndexBuffer(index);
                const offset = try self.emitIndexOffset(buffer, index.indices);
                const element_type = self.backend.llvmScalarType(buffer.type.scalar);
                var indices = [_]llvm.LLVMValueRef{offset};
                const address = llvm.LLVMBuildInBoundsGEP2(self.builder, element_type, buffer.pointer, &indices, 1, "element.ptr");
                const casted = try self.cast(source, buffer.type.scalar);
                _ = llvm.LLVMBuildStore(self.builder, casted.value, address);
            },
            else => return Error.InvalidKernel,
        }
    }

    fn emitConditional(self: *StructuredEmitter, conditional: Ast.Conditional) Error!void {
        const condition = try self.cast(try self.emitExpression(conditional.condition.*), .bool);
        const then_block = self.appendBlock("if.then");
        const else_block = self.appendBlock("if.else");
        const merge_block = self.appendBlock("if.end");
        _ = llvm.LLVMBuildCondBr(self.builder, condition.value, then_block, else_block);

        llvm.LLVMPositionBuilderAtEnd(self.builder, then_block);
        try self.emitBlock(conditional.then_block);
        if (llvm.LLVMGetBasicBlockTerminator(llvm.LLVMGetInsertBlock(self.builder)) == null) _ = llvm.LLVMBuildBr(self.builder, merge_block);

        llvm.LLVMPositionBuilderAtEnd(self.builder, else_block);
        if (conditional.else_block) |body| try self.emitBlock(body);
        if (llvm.LLVMGetBasicBlockTerminator(llvm.LLVMGetInsertBlock(self.builder)) == null) _ = llvm.LLVMBuildBr(self.builder, merge_block);
        llvm.LLVMPositionBuilderAtEnd(self.builder, merge_block);
    }

    fn emitLoop(self: *StructuredEmitter, loop: Ast.ForLoop) Error!void {
        const i64_type = llvm.LLVMInt64TypeInContext(self.backend.context);
        const start = try self.castIntegerToI64(try self.emitExpression(loop.start.*));
        const end = try self.castIntegerToI64(try self.emitExpression(loop.end.*));
        const index_name = try self.backend.allocator.dupeZ(u8, loop.index.name);
        const index_address = llvm.LLVMBuildAlloca(self.builder, i64_type, index_name.ptr);
        _ = llvm.LLVMBuildStore(self.builder, start, index_address);
        const previous = self.symbols.get(loop.index.name);
        try self.symbols.put(loop.index.name, .{ .address = .{ .pointer = index_address, .scalar = .u64 } });

        const header = self.appendBlock("for.header");
        const body = self.appendBlock("for.body");
        const exit = self.appendBlock("for.end");
        _ = llvm.LLVMBuildBr(self.builder, header);
        llvm.LLVMPositionBuilderAtEnd(self.builder, header);
        const index = llvm.LLVMBuildLoad2(self.builder, i64_type, index_address, "index");
        const condition = llvm.LLVMBuildICmp(self.builder, llvm.LLVMIntULT, index, end, "in.range");
        _ = llvm.LLVMBuildCondBr(self.builder, condition, body, exit);
        llvm.LLVMPositionBuilderAtEnd(self.builder, body);
        try self.emitBlock(loop.body);
        if (llvm.LLVMGetBasicBlockTerminator(llvm.LLVMGetInsertBlock(self.builder)) == null) {
            const current = llvm.LLVMBuildLoad2(self.builder, i64_type, index_address, "index.current");
            const next = llvm.LLVMBuildAdd(self.builder, current, llvm.LLVMConstInt(i64_type, 1, 0), "index.next");
            _ = llvm.LLVMBuildStore(self.builder, next, index_address);
            _ = llvm.LLVMBuildBr(self.builder, header);
        }
        llvm.LLVMPositionBuilderAtEnd(self.builder, exit);
        if (previous) |symbol| try self.symbols.put(loop.index.name, symbol) else _ = self.symbols.remove(loop.index.name);
    }

    fn emitExpression(self: *StructuredEmitter, expression: Ast.Expression) Error!StructuredValue {
        return switch (expression) {
            .integer => |literal| .{ .value = llvm.LLVMConstInt(llvm.LLVMInt32TypeInContext(self.backend.context), std.fmt.parseInt(u64, literal.value, 10) catch return Error.InvalidKernel, 0), .scalar = .i32 },
            .floating => |literal| .{ .value = llvm.LLVMConstReal(llvm.LLVMFloatTypeInContext(self.backend.context), std.fmt.parseFloat(f64, literal.value) catch return Error.InvalidKernel), .scalar = .f32 },
            .boolean => |literal| .{ .value = llvm.LLVMConstInt(llvm.LLVMInt1TypeInContext(self.backend.context), @intFromBool(literal.value), 0), .scalar = .bool },
            .name => |name| try self.loadSymbol(name.name),
            .index => |index| try self.emitIndex(index),
            .unary => |unary| try self.emitUnary(unary),
            .binary => |binary| try self.emitBinary(binary),
            .call => |call| try self.emitCall(call),
        };
    }

    fn emitCall(self: *StructuredEmitter, call: Ast.CallExpression) Error!StructuredValue {
        var declaration: ?Ast.FunctionDeclaration = null;
        for (self.kernel.functions) |candidate| if (std.mem.eql(u8, candidate.name, call.callee.name)) {
            declaration = candidate;
            break;
        };
        const target = declaration orelse return Error.InvalidKernel;
        if (target.params.len != call.arguments.len) return Error.InvalidKernel;
        const name = try self.backend.allocator.dupeZ(u8, target.name);
        const function = llvm.LLVMGetNamedFunction(self.backend.module, name.ptr) orelse return Error.InvalidKernel;
        const arguments = try self.backend.allocator.alloc(llvm.LLVMValueRef, call.arguments.len);
        const parameter_types = try self.backend.allocator.alloc(llvm.LLVMTypeRef, call.arguments.len);
        for (call.arguments, target.params, arguments, parameter_types) |argument, parameter, *result, *parameter_type| {
            const scalar = scalarType(parameter.type_expr) orelse return Error.InvalidKernel;
            result.* = (try self.cast(try self.emitExpression(argument.*), scalar)).value;
            parameter_type.* = self.backend.llvmScalarType(scalar);
        }
        const return_scalar = scalarType(target.return_type) orelse return Error.InvalidKernel;
        const function_type = llvm.LLVMFunctionType(
            self.backend.llvmScalarType(return_scalar),
            parameter_types.ptr,
            @intCast(parameter_types.len),
            0,
        );
        return .{
            .value = llvm.LLVMBuildCall2(self.builder, function_type, function, arguments.ptr, @intCast(arguments.len), "call"),
            .scalar = return_scalar,
        };
    }

    fn loadSymbol(self: *StructuredEmitter, name: []const u8) Error!StructuredValue {
        return switch (self.symbols.get(name) orelse return Error.InvalidKernel) {
            .value => |value| value,
            .address => |address| .{ .value = llvm.LLVMBuildLoad2(self.builder, self.backend.llvmScalarType(address.scalar), address.pointer, "load"), .scalar = address.scalar },
            .buffer => |buffer| if (buffer.type.container == .scalar)
                .{ .value = llvm.LLVMBuildLoad2(self.builder, self.backend.llvmScalarType(buffer.type.scalar), buffer.pointer, "load.scalar"), .scalar = buffer.type.scalar }
            else
                Error.InvalidKernel,
        };
    }

    fn emitIndex(self: *StructuredEmitter, index: Ast.IndexExpression) Error!StructuredValue {
        const buffer = try self.resolveIndexBuffer(index);
        const offset = try self.emitIndexOffset(buffer, index.indices);
        const element_type = self.backend.llvmScalarType(buffer.type.scalar);
        var indices = [_]llvm.LLVMValueRef{offset};
        const address = llvm.LLVMBuildInBoundsGEP2(self.builder, element_type, buffer.pointer, &indices, 1, "element.ptr");
        return .{ .value = llvm.LLVMBuildLoad2(self.builder, element_type, address, "element"), .scalar = buffer.type.scalar };
    }

    fn resolveIndexBuffer(self: *StructuredEmitter, index: Ast.IndexExpression) Error!StructuredBuffer {
        const name = switch (index.base.*) {
            .name => |name| name.name,
            else => return Error.InvalidKernel,
        };
        return switch (self.symbols.get(name) orelse return Error.InvalidKernel) {
            .buffer => |buffer| buffer,
            else => Error.InvalidKernel,
        };
    }

    fn emitIndexOffset(self: *StructuredEmitter, buffer: StructuredBuffer, indices: []const *Ast.Expression) Error!llvm.LLVMValueRef {
        if (indices.len == 1) return self.castIntegerToI64(try self.emitExpression(indices[0].*));
        if (indices.len != 2) return Error.InvalidKernel;
        const row = try self.castIntegerToI64(try self.emitExpression(indices[0].*));
        const column = try self.castIntegerToI64(try self.emitExpression(indices[1].*));
        const matrix = switch (buffer.shape) {
            .matrix => |shape| shape,
            else => return Error.InvalidKernel,
        };
        const columns = try self.emitDimension(matrix.columns);
        return llvm.LLVMBuildAdd(self.builder, llvm.LLVMBuildMul(self.builder, row, columns, "row.offset"), column, "matrix.offset");
    }

    fn emitDimension(self: *StructuredEmitter, dimension: Ast.Dimension) Error!llvm.LLVMValueRef {
        return switch (dimension) {
            .constant => |value| llvm.LLVMConstInt(llvm.LLVMInt64TypeInContext(self.backend.context), value, 0),
            .symbolic => |name| self.castIntegerToI64(try self.loadSymbol(name)),
        };
    }

    fn emitUnary(self: *StructuredEmitter, unary: Ast.UnaryExpression) Error!StructuredValue {
        const operand = try self.emitExpression(unary.operand.*);
        return switch (unary.operator) {
            .logical_not => value: {
                const boolean = try self.cast(operand, .bool);
                break :value .{ .value = llvm.LLVMBuildNot(self.builder, boolean.value, "not"), .scalar = .bool };
            },
            .negate => if (isFloating(operand.scalar))
                .{ .value = llvm.LLVMBuildFNeg(self.builder, operand.value, "negate"), .scalar = operand.scalar }
            else
                .{ .value = llvm.LLVMBuildNeg(self.builder, operand.value, "negate"), .scalar = operand.scalar },
        };
    }

    fn emitBinary(self: *StructuredEmitter, binary: Ast.BinaryExpression) Error!StructuredValue {
        var left = try self.emitExpression(binary.left.*);
        var right = try self.emitExpression(binary.right.*);
        const result_scalar = commonNumericType(left.scalar, right.scalar) orelse return Error.InvalidKernel;
        left = try self.cast(left, result_scalar);
        right = try self.cast(right, result_scalar);
        const floating = isFloating(result_scalar);
        const value = switch (binary.operator) {
            .add => if (floating) llvm.LLVMBuildFAdd(self.builder, left.value, right.value, "add") else llvm.LLVMBuildAdd(self.builder, left.value, right.value, "add"),
            .subtract => if (floating) llvm.LLVMBuildFSub(self.builder, left.value, right.value, "subtract") else llvm.LLVMBuildSub(self.builder, left.value, right.value, "subtract"),
            .multiply => if (floating) llvm.LLVMBuildFMul(self.builder, left.value, right.value, "multiply") else llvm.LLVMBuildMul(self.builder, left.value, right.value, "multiply"),
            .divide => if (floating) llvm.LLVMBuildFDiv(self.builder, left.value, right.value, "divide") else if (isSigned(result_scalar)) llvm.LLVMBuildSDiv(self.builder, left.value, right.value, "divide") else llvm.LLVMBuildUDiv(self.builder, left.value, right.value, "divide"),
            .remainder => if (floating) llvm.LLVMBuildFRem(self.builder, left.value, right.value, "remainder") else if (isSigned(result_scalar)) llvm.LLVMBuildSRem(self.builder, left.value, right.value, "remainder") else llvm.LLVMBuildURem(self.builder, left.value, right.value, "remainder"),
            .equal, .not_equal, .less, .less_equal, .greater, .greater_equal => return .{
                .value = if (floating) llvm.LLVMBuildFCmp(self.builder, floatPredicate(binary.operator), left.value, right.value, "compare") else llvm.LLVMBuildICmp(self.builder, integerPredicate(binary.operator, isSigned(result_scalar)), left.value, right.value, "compare"),
                .scalar = .bool,
            },
        };
        return .{ .value = value, .scalar = result_scalar };
    }

    fn cast(self: *StructuredEmitter, value: StructuredValue, target: Ast.ScalarType) Error!StructuredValue {
        if (value.scalar == target) return value;
        const target_type = self.backend.llvmScalarType(target);
        if (isFloating(target) and isInteger(value.scalar))
            return .{ .value = if (isSigned(value.scalar)) llvm.LLVMBuildSIToFP(self.builder, value.value, target_type, "to.float") else llvm.LLVMBuildUIToFP(self.builder, value.value, target_type, "to.float"), .scalar = target };
        if (value.scalar == .f32 and target == .f64)
            return .{ .value = llvm.LLVMBuildFPExt(self.builder, value.value, target_type, "extend.float"), .scalar = target };
        if (value.scalar == .f64 and target == .f32)
            return .{ .value = llvm.LLVMBuildFPTrunc(self.builder, value.value, target_type, "truncate.float"), .scalar = target };
        if (isInteger(target) and isInteger(value.scalar)) {
            const source_bits = scalarBits(value.scalar);
            const target_bits = scalarBits(target);
            const result = if (source_bits < target_bits)
                if (isSigned(value.scalar)) llvm.LLVMBuildSExt(self.builder, value.value, target_type, "extend") else llvm.LLVMBuildZExt(self.builder, value.value, target_type, "extend")
            else if (source_bits > target_bits)
                llvm.LLVMBuildTrunc(self.builder, value.value, target_type, "truncate")
            else
                value.value;
            return .{ .value = result, .scalar = target };
        }
        return Error.InvalidKernel;
    }

    fn castIntegerToI64(self: *StructuredEmitter, value: StructuredValue) Error!llvm.LLVMValueRef {
        if (!isInteger(value.scalar)) return Error.InvalidKernel;
        return (try self.cast(value, if (isSigned(value.scalar)) .i64 else .u64)).value;
    }

    fn appendBlock(self: *StructuredEmitter, prefix: []const u8) llvm.LLVMBasicBlockRef {
        _ = prefix;
        self.block_sequence += 1;
        return llvm.LLVMAppendBasicBlockInContext(self.backend.context, self.function, "structured.block");
    }
};

fn collectKernelDimensions(allocator: std.mem.Allocator, kernel: KernelIR.Kernel) Error![]const []const u8 {
    var dimensions = try std.ArrayList([]const u8).initCapacity(allocator, 0);
    for (kernel.inputs) |input| try appendShapeDimensions(allocator, &dimensions, input.shape);
    try appendShapeDimensions(allocator, &dimensions, kernel.output.shape);
    return dimensions.toOwnedSlice(allocator);
}

fn appendShapeDimensions(allocator: std.mem.Allocator, dimensions: *std.ArrayList([]const u8), shape: Ast.Shape) Error!void {
    switch (shape) {
        .array => |dimension| try appendDimension(allocator, dimensions, dimension),
        .matrix => |matrix| {
            try appendDimension(allocator, dimensions, matrix.rows);
            try appendDimension(allocator, dimensions, matrix.columns);
        },
        else => {},
    }
}

fn appendDimension(allocator: std.mem.Allocator, dimensions: *std.ArrayList([]const u8), dimension: Ast.Dimension) Error!void {
    const name = switch (dimension) {
        .symbolic => |name| name,
        .constant => return,
    };
    for (dimensions.items) |existing| if (std.mem.eql(u8, existing, name)) return;
    try dimensions.append(allocator, name);
}

fn scalarType(type_expression: Ast.TypeExpression) ?Ast.ScalarType {
    return switch (type_expression) {
        .scalar => |scalar| scalar,
        else => null,
    };
}

fn isInteger(scalar: Ast.ScalarType) bool {
    return switch (scalar) {
        .i8, .i16, .i32, .i64, .u8, .u16, .u32, .u64, .bool => true,
        else => false,
    };
}

fn isSigned(scalar: Ast.ScalarType) bool {
    return switch (scalar) {
        .i8, .i16, .i32, .i64 => true,
        else => false,
    };
}

fn scalarBits(scalar: Ast.ScalarType) u8 {
    return switch (scalar) {
        .bool => 1,
        .i8, .u8 => 8,
        .i16, .u16 => 16,
        .i32, .u32 => 32,
        .i64, .u64 => 64,
        else => 0,
    };
}

fn commonNumericType(left: Ast.ScalarType, right: Ast.ScalarType) ?Ast.ScalarType {
    if (left == .f64 or right == .f64) return .f64;
    if (left == .f32 or right == .f32) return .f32;
    if (!isInteger(left) or !isInteger(right)) return null;
    if (scalarBits(left) >= scalarBits(right)) return left;
    return right;
}

fn isFloating(scalar: Ast.ScalarType) bool {
    return scalar == .f32 or scalar == .f64;
}

fn integerPredicate(operator: Ast.BinaryOperator, signed: bool) llvm.LLVMIntPredicate {
    return switch (operator) {
        .equal => llvm.LLVMIntEQ,
        .not_equal => llvm.LLVMIntNE,
        .less => if (signed) llvm.LLVMIntSLT else llvm.LLVMIntULT,
        .less_equal => if (signed) llvm.LLVMIntSLE else llvm.LLVMIntULE,
        .greater => if (signed) llvm.LLVMIntSGT else llvm.LLVMIntUGT,
        .greater_equal => if (signed) llvm.LLVMIntSGE else llvm.LLVMIntUGE,
        else => unreachable,
    };
}

fn floatPredicate(operator: Ast.BinaryOperator) llvm.LLVMRealPredicate {
    return switch (operator) {
        .equal => llvm.LLVMRealOEQ,
        .not_equal => llvm.LLVMRealONE,
        .less => llvm.LLVMRealOLT,
        .less_equal => llvm.LLVMRealOLE,
        .greater => llvm.LLVMRealOGT,
        .greater_equal => llvm.LLVMRealOGE,
        else => unreachable,
    };
}

fn fusedLlvmValue(
    source: GraphIR.FusedValueSource,
    inputs: []const llvm.LLVMValueRef,
    steps: []const llvm.LLVMValueRef,
) Error!llvm.LLVMValueRef {
    return switch (source) {
        .input => |index| if (index < inputs.len) inputs[index] else Error.InvalidKernel,
        .step => |index| if (index < steps.len) steps[index] else Error.InvalidKernel,
    };
}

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

test "LLVM backend emits and verifies matrix multiplication loops" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const matrix_shape = @import("../ast/ast.zig").Shape{ .matrix = .{
        .rows = .{ .symbolic = "n" },
        .columns = .{ .symbolic = "n" },
    } };
    const inputs = [_]KernelIR.Parameter{
        .{ .name = "a", .type = .{ .scalar = .f32, .container = .matrix }, .shape = matrix_shape },
        .{ .name = "b", .type = .{ .scalar = .f32, .container = .matrix }, .shape = matrix_shape },
    };
    const kernels = [_]KernelIR.Kernel{.{
        .name = "multiply",
        .kind = .matmul,
        .opcode = .matmul,
        .inputs = &inputs,
        .output = .{ .name = "out", .type = .{ .scalar = .f32, .container = .matrix }, .shape = matrix_shape },
    }};
    var backend = try Backend.init(allocator, "llvm_matmul_test");
    defer backend.deinit();
    try backend.emit(.{ .kernels = &kernels });
    const text = try backend.toString(allocator);
    try testing.expect(std.mem.indexOf(u8, text, "inner.loop") != null);
    try testing.expect(std.mem.indexOf(u8, text, "fmul float") != null);
    try testing.expect(std.mem.indexOf(u8, text, "fadd float") != null);
    try backend.optimize();
}

test "LLVM backend emits one loop for a fused add-square chain" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const inputs = [_]KernelIR.Parameter{
        .{ .name = "a", .type = .{ .scalar = .f32, .container = .array }, .shape = .dynamic_array },
        .{ .name = "b", .type = .{ .scalar = .f32, .container = .array }, .shape = .dynamic_array },
    };
    const add_sources = [_]GraphIR.FusedValueSource{ .{ .input = 0 }, .{ .input = 1 } };
    const square_sources = [_]GraphIR.FusedValueSource{.{ .step = 0 }};
    const steps = [_]GraphIR.FusedMapStep{
        .{ .opcode = .add, .sources = &add_sources },
        .{ .opcode = .square, .sources = &square_sources },
    };
    const kernels = [_]KernelIR.Kernel{.{
        .name = "add__square__fused",
        .kind = .fused_map,
        .opcode = .fused,
        .inputs = &inputs,
        .output = .{ .name = "out", .type = .{ .scalar = .f32, .container = .array }, .shape = .dynamic_array },
        .fused_map = .{ .steps = &steps },
    }};
    var backend = try Backend.init(allocator, "llvm_fused_test");
    defer backend.deinit();
    try backend.emit(.{ .kernels = &kernels });
    const text = try backend.toString(allocator);
    try testing.expect(std.mem.indexOf(u8, text, "fused.add") != null);
    try testing.expect(std.mem.indexOf(u8, text, "fused.square") != null);
    try backend.optimize();
}

test "LLVM backend lowers a structured SAXPY loop with a branch" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const Lexer = @import("../lexer/lexer.zig").Lexer;
    const Parser = @import("../parser/parser.zig").Parser;
    const GraphBuilder = @import("../ir/tir.zig").Builder;
    const lowerKernels = @import("../ir/kernel.zig").lower;
    const source =
        "task saxpy(x: array<f32>[n], y: array<f32>[n], a: f32) -> output: array<f32>[n] { " ++
        "parallel for i in 0..n { let scaled: f32 = a * x[i]; " ++
        "if scaled > 0.0 { output[i] = scaled + y[i]; } else { output[i] = y[i]; } } }";
    const lexer = try Lexer.init(allocator, source);
    const parser = try Parser.init(allocator, lexer);
    const ast_program = try parser.parse();
    var graph_builder = GraphBuilder.init(allocator);
    const graph = try graph_builder.lowerProgram(ast_program);
    const program = try lowerKernels(allocator, graph);

    var backend = try Backend.init(allocator, "llvm_structured_saxpy_test");
    defer backend.deinit();
    try backend.emit(program);
    const text = try backend.toString(allocator);
    try testing.expect(std.mem.indexOf(u8, text, "define void @saxpy(ptr %x, ptr %y, float %a, ptr %output, i64 %n)") != null);
    try testing.expect(std.mem.indexOf(u8, text, "for.header") == null); // block names are deliberately backend-neutral
    try testing.expect(std.mem.indexOf(u8, text, "fmul float") != null);
    try testing.expect(std.mem.indexOf(u8, text, "fcmp ogt float") != null);
    try testing.expect(std.mem.indexOf(u8, text, "br i1") != null);
    try backend.optimize();
}
