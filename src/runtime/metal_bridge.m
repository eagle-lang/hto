#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>

typedef struct {
    pthread_mutex_t mutex;
    pthread_cond_t condition;
    uint64_t epoch;
} HTOCompletionHub;

void *hto_completion_hub_create(void) {
    HTOCompletionHub *hub = calloc(1, sizeof(HTOCompletionHub));
    if (hub == NULL) return NULL;
    if (pthread_mutex_init(&hub->mutex, NULL) != 0 ||
        pthread_cond_init(&hub->condition, NULL) != 0) {
        free(hub);
        return NULL;
    }
    return hub;
}

void hto_completion_hub_destroy(void *opaque_hub) {
    HTOCompletionHub *hub = opaque_hub;
    if (hub == NULL) return;
    pthread_cond_destroy(&hub->condition);
    pthread_mutex_destroy(&hub->mutex);
    free(hub);
}

void hto_completion_hub_notify(void *opaque_hub) {
    HTOCompletionHub *hub = opaque_hub;
    if (hub == NULL) return;
    pthread_mutex_lock(&hub->mutex);
    hub->epoch += 1;
    pthread_cond_broadcast(&hub->condition);
    pthread_mutex_unlock(&hub->mutex);
}

uint64_t hto_completion_hub_snapshot(void *opaque_hub) {
    HTOCompletionHub *hub = opaque_hub;
    if (hub == NULL) return 0;
    pthread_mutex_lock(&hub->mutex);
    const uint64_t epoch = hub->epoch;
    pthread_mutex_unlock(&hub->mutex);
    return epoch;
}

uint64_t hto_completion_hub_wait_change(void *opaque_hub, uint64_t observed_epoch) {
    HTOCompletionHub *hub = opaque_hub;
    if (hub == NULL) return observed_epoch;
    pthread_mutex_lock(&hub->mutex);
    while (hub->epoch == observed_epoch)
        pthread_cond_wait(&hub->condition, &hub->mutex);
    const uint64_t epoch = hub->epoch;
    pthread_mutex_unlock(&hub->mutex);
    return epoch;
}

@interface HTOMetalSession : NSObject
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, strong) id<MTLCommandQueue> queue;
@property(nonatomic, strong) id<MTLLibrary> library;
@property(nonatomic, strong) NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipelines;
@end

@implementation HTOMetalSession
@end

@interface HTOMetalCommand : NSObject
@property(nonatomic, strong) id<MTLCommandBuffer> commandBuffer;
@end

@implementation HTOMetalCommand
@end

static void set_error(char **error_message, NSString *message) {
    if (error_message == NULL) return;
    const char *utf8 = message.UTF8String ?: "unknown Metal error";
    *error_message = strdup(utf8);
}

bool hto_metal_available(void) {
    return MTLCreateSystemDefaultDevice() != nil;
}

char *hto_metal_device_name(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) return NULL;
        return strdup((device.name ?: @"unknown Metal device").UTF8String);
    }
}

void *hto_metal_session_create(const char *source, uint64_t *compilation_ns, char **error_message) {
    @autoreleasepool {
        uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            set_error(error_message, @"no Metal device is available");
            return NULL;
        }
        NSError *error = nil;
        NSString *source_string = [NSString stringWithUTF8String:source];
        id<MTLLibrary> library = [device newLibraryWithSource:source_string options:nil error:&error];
        if (library == nil) {
            set_error(error_message, error.localizedDescription ?: @"Metal source compilation failed");
            return NULL;
        }
        HTOMetalSession *session = [HTOMetalSession new];
        session.device = device;
        session.queue = [device newCommandQueue];
        session.library = library;
        session.pipelines = [NSMutableDictionary dictionary];
        if (session.queue == nil) {
            set_error(error_message, @"failed to create Metal command queue");
            return NULL;
        }
        if (compilation_ns != NULL) *compilation_ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start;
        return (__bridge_retained void *)session;
    }
}

void hto_metal_session_destroy(void *opaque_session) {
    if (opaque_session == NULL) return;
    CFBridgingRelease(opaque_session);
}

void *hto_metal_buffer_create(
    void *opaque_session,
    const float *initial_data,
    size_t element_count,
    char **error_message
) {
    @autoreleasepool {
        HTOMetalSession *session = (__bridge HTOMetalSession *)opaque_session;
        if (session == nil || element_count == 0) {
            set_error(error_message, @"invalid Metal buffer request");
            return NULL;
        }
        const NSUInteger byte_count = element_count * sizeof(float);
        id<MTLBuffer> buffer = initial_data == NULL
            ? [session.device newBufferWithLength:byte_count options:MTLResourceStorageModeShared]
            : [session.device newBufferWithBytes:initial_data
                                          length:byte_count
                                         options:MTLResourceStorageModeShared];
        if (buffer == nil) {
            set_error(error_message, @"Metal buffer allocation failed");
            return NULL;
        }
        return (__bridge_retained void *)buffer;
    }
}

void hto_metal_buffer_destroy(void *opaque_buffer) {
    if (opaque_buffer == NULL) return;
    CFBridgingRelease(opaque_buffer);
}

int hto_metal_buffer_read(
    void *opaque_buffer,
    float *destination,
    size_t element_count,
    char **error_message
) {
    @autoreleasepool {
        id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)opaque_buffer;
        const NSUInteger byte_count = element_count * sizeof(float);
        if (buffer == nil || destination == NULL || byte_count > buffer.length) {
            set_error(error_message, @"invalid Metal buffer read");
            return 1;
        }
        memcpy(destination, buffer.contents, byte_count);
        return 0;
    }
}

static id<MTLComputePipelineState> get_pipeline(
    HTOMetalSession *session,
    NSString *name,
    char **error_message
) {
    id<MTLComputePipelineState> pipeline = session.pipelines[name];
    if (pipeline != nil) return pipeline;

    id<MTLFunction> function = [session.library newFunctionWithName:name];
    if (function == nil) {
        set_error(error_message, [NSString stringWithFormat:@"missing Metal kernel '%@'", name]);
        return nil;
    }
    NSError *pipeline_error = nil;
    pipeline = [session.device newComputePipelineStateWithFunction:function error:&pipeline_error];
    if (pipeline == nil) {
        set_error(error_message, pipeline_error.localizedDescription ?: @"pipeline creation failed");
        return nil;
    }
    session.pipelines[name] = pipeline;
    return pipeline;
}

static void attach_completion_handler(id<MTLCommandBuffer> command_buffer, void *opaque_hub) {
    if (opaque_hub != NULL) {
        [command_buffer addCompletedHandler:^(id<MTLCommandBuffer> completed) {
            (void)completed;
            hto_completion_hub_notify(opaque_hub);
        }];
    }
}

static void *retain_command(id<MTLCommandBuffer> command_buffer) {
    HTOMetalCommand *command = [HTOMetalCommand new];
    command.commandBuffer = command_buffer;
    return (__bridge_retained void *)command;
}

int hto_metal_command_wait(
    void *opaque_command,
    uint64_t *gpu_ns,
    char **error_message
) {
    @autoreleasepool {
        HTOMetalCommand *command = (__bridge HTOMetalCommand *)opaque_command;
        if (command == nil || command.commandBuffer == nil) {
            set_error(error_message, @"invalid Metal command handle");
            return 1;
        }
        [command.commandBuffer waitUntilCompleted];
        if (command.commandBuffer.status == MTLCommandBufferStatusError) {
            set_error(error_message, command.commandBuffer.error.localizedDescription ?: @"Metal command failed");
            return 2;
        }
        if (gpu_ns != NULL && command.commandBuffer.GPUEndTime >= command.commandBuffer.GPUStartTime)
            *gpu_ns = (uint64_t)((command.commandBuffer.GPUEndTime - command.commandBuffer.GPUStartTime) * 1e9);
        return 0;
    }
}

bool hto_metal_command_completed(void *opaque_command) {
    @autoreleasepool {
        HTOMetalCommand *command = (__bridge HTOMetalCommand *)opaque_command;
        if (command == nil || command.commandBuffer == nil) return false;
        const MTLCommandBufferStatus status = command.commandBuffer.status;
        return status == MTLCommandBufferStatusCompleted || status == MTLCommandBufferStatusError;
    }
}

void hto_metal_command_destroy(void *opaque_command) {
    if (opaque_command == NULL) return;
    CFBridgingRelease(opaque_command);
}

void *hto_metal_submit_buffers(
    void *opaque_session,
    const char *kernel_name,
    void *const *opaque_inputs,
    size_t input_count,
    void *opaque_output,
    size_t length,
    bool reduction,
    void *completion_hub,
    char **error_message
) {
    @autoreleasepool {
        HTOMetalSession *session = (__bridge HTOMetalSession *)opaque_session;
        id<MTLBuffer> output_buffer = (__bridge id<MTLBuffer>)opaque_output;
        if (session == nil || output_buffer == nil || length == 0) {
            set_error(error_message, @"invalid Metal execution request");
            return NULL;
        }
        id<MTLComputePipelineState> pipeline = get_pipeline(
            session, [NSString stringWithUTF8String:kernel_name], error_message);
        if (pipeline == nil) return NULL;
        id<MTLCommandBuffer> command_buffer = [session.queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        if (command_buffer == nil || encoder == nil) {
            set_error(error_message, @"failed to create Metal command encoder");
            return NULL;
        }
        [encoder setComputePipelineState:pipeline];
        for (size_t i = 0; i < input_count; ++i) {
            id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)opaque_inputs[i];
            // The Zig runtime validates each buffer against its declared HTO
            // shape. Structured kernels may legally consume inputs whose
            // lengths differ from the output dispatch domain (for example
            // A^T(Ax)), so the bridge must not reimpose map-only equality.
            if (buffer == nil) {
                set_error(error_message, @"invalid Metal input buffer");
                [encoder endEncoding];
                return NULL;
            }
            [encoder setBuffer:buffer offset:0 atIndex:i];
        }
        const NSUInteger output_count = reduction ? 1 : length;
        if (output_count * sizeof(float) > output_buffer.length) {
            set_error(error_message, @"invalid Metal output buffer");
            [encoder endEncoding];
            return NULL;
        }
        [encoder setBuffer:output_buffer offset:0 atIndex:input_count];
        unsigned long dispatch_length = (unsigned long)length;
        [encoder setBytes:&dispatch_length length:sizeof(dispatch_length) atIndex:input_count + 1];
        NSUInteger threads = length;
        NSUInteger group_width = MIN(threads, pipeline.maxTotalThreadsPerThreadgroup);
        if (reduction) {
            const NSUInteger upper_bound = MIN((NSUInteger)256, pipeline.maxTotalThreadsPerThreadgroup);
            group_width = 1;
            while ((group_width << 1) <= upper_bound) group_width <<= 1;
            threads = group_width;
        }
        [encoder dispatchThreads:MTLSizeMake(threads, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(group_width, 1, 1)];
        [encoder endEncoding];
        attach_completion_handler(command_buffer, completion_hub);
        [command_buffer commit];
        return retain_command(command_buffer);
    }
}

void *hto_metal_submit_matmul_buffers(
    void *opaque_session, const char *kernel_name,
    void *opaque_left, void *opaque_right, void *opaque_output,
    size_t rows, size_t inner, size_t columns,
    void *completion_hub, char **error_message
) {
    @autoreleasepool {
        HTOMetalSession *session = (__bridge HTOMetalSession *)opaque_session;
        id<MTLBuffer> left = (__bridge id<MTLBuffer>)opaque_left;
        id<MTLBuffer> right = (__bridge id<MTLBuffer>)opaque_right;
        id<MTLBuffer> output = (__bridge id<MTLBuffer>)opaque_output;
        if (session == nil || left == nil || right == nil || output == nil ||
            rows == 0 || inner == 0 || columns == 0 ||
            rows * inner * sizeof(float) > left.length ||
            inner * columns * sizeof(float) > right.length ||
            rows * columns * sizeof(float) > output.length) {
            set_error(error_message, @"invalid asynchronous Metal matrix request");
            return NULL;
        }
        id<MTLComputePipelineState> pipeline = get_pipeline(
            session, [NSString stringWithUTF8String:kernel_name], error_message);
        if (pipeline == nil) return NULL;
        id<MTLCommandBuffer> command_buffer = [session.queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        if (command_buffer == nil || encoder == nil) {
            set_error(error_message, @"failed to create asynchronous Metal matrix encoder");
            return NULL;
        }
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:left offset:0 atIndex:0];
        [encoder setBuffer:right offset:0 atIndex:1];
        [encoder setBuffer:output offset:0 atIndex:2];
        unsigned long m = (unsigned long)rows, k = (unsigned long)inner, n = (unsigned long)columns;
        [encoder setBytes:&m length:sizeof(m) atIndex:3];
        [encoder setBytes:&k length:sizeof(k) atIndex:4];
        [encoder setBytes:&n length:sizeof(n) atIndex:5];
        NSUInteger group_width = MIN((NSUInteger)16, columns);
        NSUInteger max_height = MAX((NSUInteger)1, pipeline.maxTotalThreadsPerThreadgroup / group_width);
        NSUInteger group_height = MIN(MIN((NSUInteger)16, rows), max_height);
        [encoder dispatchThreads:MTLSizeMake(columns, rows, 1)
           threadsPerThreadgroup:MTLSizeMake(group_width, group_height, 1)];
        [encoder endEncoding];
        attach_completion_handler(command_buffer, completion_hub);
        [command_buffer commit];
        return retain_command(command_buffer);
    }
}

void *hto_metal_submit_stencil_buffer(
    void *opaque_session, const char *kernel_name,
    void *opaque_input, void *opaque_output,
    size_t rows, size_t columns, void *completion_hub, char **error_message
) {
    @autoreleasepool {
        HTOMetalSession *session = (__bridge HTOMetalSession *)opaque_session;
        id<MTLBuffer> input = (__bridge id<MTLBuffer>)opaque_input;
        id<MTLBuffer> output = (__bridge id<MTLBuffer>)opaque_output;
        if (session == nil || input == nil || output == nil || rows == 0 || columns == 0 ||
            rows * columns * sizeof(float) > input.length ||
            rows * columns * sizeof(float) > output.length) {
            set_error(error_message, @"invalid asynchronous Metal stencil request");
            return NULL;
        }
        id<MTLComputePipelineState> pipeline = get_pipeline(
            session, [NSString stringWithUTF8String:kernel_name], error_message);
        if (pipeline == nil) return NULL;
        id<MTLCommandBuffer> command_buffer = [session.queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        if (command_buffer == nil || encoder == nil) {
            set_error(error_message, @"failed to create asynchronous Metal stencil encoder");
            return NULL;
        }
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:input offset:0 atIndex:0];
        [encoder setBuffer:output offset:0 atIndex:1];
        unsigned long row_count = (unsigned long)rows, column_count = (unsigned long)columns;
        [encoder setBytes:&row_count length:sizeof(row_count) atIndex:2];
        [encoder setBytes:&column_count length:sizeof(column_count) atIndex:3];
        NSUInteger group_width = MIN((NSUInteger)16, columns);
        NSUInteger max_height = MAX((NSUInteger)1, pipeline.maxTotalThreadsPerThreadgroup / group_width);
        NSUInteger group_height = MIN(MIN((NSUInteger)16, rows), max_height);
        [encoder dispatchThreads:MTLSizeMake(columns, rows, 1)
           threadsPerThreadgroup:MTLSizeMake(group_width, group_height, 1)];
        [encoder endEncoding];
        attach_completion_handler(command_buffer, completion_hub);
        [command_buffer commit];
        return retain_command(command_buffer);
    }
}

int hto_metal_run_buffers(
    void *opaque_session,
    const char *kernel_name,
    void *const *opaque_inputs,
    size_t input_count,
    void *opaque_output,
    size_t length,
    bool reduction,
    uint64_t *gpu_ns,
    char **error_message
) {
    @autoreleasepool {
        HTOMetalSession *session = (__bridge HTOMetalSession *)opaque_session;
        id<MTLBuffer> output_buffer = (__bridge id<MTLBuffer>)opaque_output;
        if (session == nil || output_buffer == nil || length == 0) {
            set_error(error_message, @"invalid Metal execution request");
            return 1;
        }
        NSString *name = [NSString stringWithUTF8String:kernel_name];
        id<MTLComputePipelineState> pipeline = get_pipeline(session, name, error_message);
        if (pipeline == nil) return 2;

        id<MTLCommandBuffer> command_buffer = [session.queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        if (command_buffer == nil || encoder == nil) {
            set_error(error_message, @"failed to create Metal command encoder");
            return 3;
        }
        [encoder setComputePipelineState:pipeline];
        for (size_t i = 0; i < input_count; ++i) {
            id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)opaque_inputs[i];
            if (buffer == nil) {
                set_error(error_message, @"invalid Metal input buffer");
                [encoder endEncoding];
                return 4;
            }
            [encoder setBuffer:buffer offset:0 atIndex:i];
        }
        const NSUInteger output_count = reduction ? 1 : length;
        if (output_count * sizeof(float) > output_buffer.length) {
            set_error(error_message, @"invalid Metal output buffer");
            [encoder endEncoding];
            return 5;
        }
        [encoder setBuffer:output_buffer offset:0 atIndex:input_count];
        unsigned long dispatch_length = (unsigned long)length;
        [encoder setBytes:&dispatch_length length:sizeof(dispatch_length) atIndex:input_count + 1];

        NSUInteger threads = length;
        NSUInteger group_width = MIN(threads, pipeline.maxTotalThreadsPerThreadgroup);
        if (reduction) {
            // The generated reduction uses a fixed 256-element threadgroup
            // array and requires a power-of-two width for tree reduction.
            const NSUInteger upper_bound = MIN((NSUInteger)256, pipeline.maxTotalThreadsPerThreadgroup);
            group_width = 1;
            while ((group_width << 1) <= upper_bound) group_width <<= 1;
            threads = group_width; // exactly one threadgroup
        }
        [encoder dispatchThreads:MTLSizeMake(threads, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(group_width, 1, 1)];
        [encoder endEncoding];
        [command_buffer commit];
        [command_buffer waitUntilCompleted];
        if (command_buffer.status == MTLCommandBufferStatusError) {
            set_error(error_message, command_buffer.error.localizedDescription ?: @"Metal command failed");
            return 6;
        }
        if (gpu_ns != NULL && command_buffer.GPUEndTime >= command_buffer.GPUStartTime) {
            *gpu_ns = (uint64_t)((command_buffer.GPUEndTime - command_buffer.GPUStartTime) * 1e9);
        }
        return 0;
    }
}

int hto_metal_run_matmul_buffers(
    void *opaque_session,
    const char *kernel_name,
    void *opaque_left,
    void *opaque_right,
    void *opaque_output,
    size_t rows,
    size_t inner,
    size_t columns,
    uint64_t *gpu_ns,
    char **error_message
) {
    @autoreleasepool {
        HTOMetalSession *session = (__bridge HTOMetalSession *)opaque_session;
        id<MTLBuffer> left = (__bridge id<MTLBuffer>)opaque_left;
        id<MTLBuffer> right = (__bridge id<MTLBuffer>)opaque_right;
        id<MTLBuffer> output = (__bridge id<MTLBuffer>)opaque_output;
        if (session == nil || left == nil || right == nil || output == nil ||
            rows == 0 || inner == 0 || columns == 0) {
            set_error(error_message, @"invalid Metal matrix multiplication request");
            return 1;
        }
        if (rows * inner * sizeof(float) > left.length ||
            inner * columns * sizeof(float) > right.length ||
            rows * columns * sizeof(float) > output.length) {
            set_error(error_message, @"matrix dimensions exceed Metal buffer lengths");
            return 2;
        }

        NSString *name = [NSString stringWithUTF8String:kernel_name];
        id<MTLComputePipelineState> pipeline = get_pipeline(session, name, error_message);
        if (pipeline == nil) return 3;
        id<MTLCommandBuffer> command_buffer = [session.queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        if (command_buffer == nil || encoder == nil) {
            set_error(error_message, @"failed to create Metal matrix command encoder");
            return 4;
        }
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:left offset:0 atIndex:0];
        [encoder setBuffer:right offset:0 atIndex:1];
        [encoder setBuffer:output offset:0 atIndex:2];
        unsigned long m = (unsigned long)rows;
        unsigned long k = (unsigned long)inner;
        unsigned long n = (unsigned long)columns;
        [encoder setBytes:&m length:sizeof(m) atIndex:3];
        [encoder setBytes:&k length:sizeof(k) atIndex:4];
        [encoder setBytes:&n length:sizeof(n) atIndex:5];

        NSUInteger group_width = MIN((NSUInteger)16, columns);
        NSUInteger max_height = MAX((NSUInteger)1, pipeline.maxTotalThreadsPerThreadgroup / group_width);
        NSUInteger group_height = MIN(MIN((NSUInteger)16, rows), max_height);
        [encoder dispatchThreads:MTLSizeMake(columns, rows, 1)
           threadsPerThreadgroup:MTLSizeMake(group_width, group_height, 1)];
        [encoder endEncoding];
        [command_buffer commit];
        [command_buffer waitUntilCompleted];
        if (command_buffer.status == MTLCommandBufferStatusError) {
            set_error(error_message, command_buffer.error.localizedDescription ?: @"Metal matrix command failed");
            return 5;
        }
        if (gpu_ns != NULL && command_buffer.GPUEndTime >= command_buffer.GPUStartTime) {
            *gpu_ns = (uint64_t)((command_buffer.GPUEndTime - command_buffer.GPUStartTime) * 1e9);
        }
        return 0;
    }
}

int hto_metal_run_stencil_buffer(
    void *opaque_session,
    const char *kernel_name,
    void *opaque_input,
    void *opaque_output,
    size_t rows,
    size_t columns,
    uint64_t *gpu_ns,
    char **error_message
) {
    @autoreleasepool {
        HTOMetalSession *session = (__bridge HTOMetalSession *)opaque_session;
        id<MTLBuffer> input = (__bridge id<MTLBuffer>)opaque_input;
        id<MTLBuffer> output = (__bridge id<MTLBuffer>)opaque_output;
        if (session == nil || input == nil || output == nil || rows == 0 || columns == 0) {
            set_error(error_message, @"invalid Metal stencil request");
            return 1;
        }
        if (rows * columns * sizeof(float) > input.length ||
            rows * columns * sizeof(float) > output.length) {
            set_error(error_message, @"stencil dimensions exceed Metal buffer lengths");
            return 2;
        }
        NSString *name = [NSString stringWithUTF8String:kernel_name];
        id<MTLComputePipelineState> pipeline = get_pipeline(session, name, error_message);
        if (pipeline == nil) return 3;
        id<MTLCommandBuffer> command_buffer = [session.queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        if (command_buffer == nil || encoder == nil) {
            set_error(error_message, @"failed to create Metal stencil command encoder");
            return 4;
        }
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:input offset:0 atIndex:0];
        [encoder setBuffer:output offset:0 atIndex:1];
        unsigned long row_count = (unsigned long)rows;
        unsigned long column_count = (unsigned long)columns;
        [encoder setBytes:&row_count length:sizeof(row_count) atIndex:2];
        [encoder setBytes:&column_count length:sizeof(column_count) atIndex:3];
        NSUInteger group_width = MIN((NSUInteger)16, columns);
        NSUInteger max_height = MAX((NSUInteger)1, pipeline.maxTotalThreadsPerThreadgroup / group_width);
        NSUInteger group_height = MIN(MIN((NSUInteger)16, rows), max_height);
        [encoder dispatchThreads:MTLSizeMake(columns, rows, 1)
           threadsPerThreadgroup:MTLSizeMake(group_width, group_height, 1)];
        [encoder endEncoding];
        [command_buffer commit];
        [command_buffer waitUntilCompleted];
        if (command_buffer.status == MTLCommandBufferStatusError) {
            set_error(error_message, command_buffer.error.localizedDescription ?: @"Metal stencil command failed");
            return 5;
        }
        if (gpu_ns != NULL && command_buffer.GPUEndTime >= command_buffer.GPUStartTime)
            *gpu_ns = (uint64_t)((command_buffer.GPUEndTime - command_buffer.GPUStartTime) * 1e9);
        return 0;
    }
}

void hto_metal_error_free(char *message) {
    free(message);
}
