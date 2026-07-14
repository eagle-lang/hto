const std = @import("std");
const KernelIR = @import("../ir/kernel.zig");
const GraphIR = @import("../ir/tir.zig");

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
            .matmul => try self.emitMatmul(kernel),
            .stencil => try self.emitStencil(kernel),
            .fused_map => try self.emitFusedMap(kernel),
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
