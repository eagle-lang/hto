#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// Non-Apple builds retain the same ABI as the Objective-C Metal bridge. This
// allows all platform-independent compiler and scheduler tests to link while
// making GPU unavailability explicit at runtime.

bool hto_metal_available(void) {
    return false;
}

char *hto_metal_device_name(void) {
    return NULL;
}

void *hto_metal_session_create(
    const char *source,
    uint64_t *compilation_ns,
    char **error_message
) {
    (void)source;
    if (compilation_ns != NULL) *compilation_ns = 0;
    if (error_message != NULL) *error_message = NULL;
    return NULL;
}

void hto_metal_session_destroy(void *session) {
    (void)session;
}

void *hto_metal_buffer_create(
    void *session,
    const float *initial_data,
    size_t element_count,
    char **error_message
) {
    (void)session;
    (void)initial_data;
    (void)element_count;
    if (error_message != NULL) *error_message = NULL;
    return NULL;
}

void hto_metal_buffer_destroy(void *buffer) {
    (void)buffer;
}

int hto_metal_buffer_read(
    void *buffer,
    float *destination,
    size_t element_count,
    char **error_message
) {
    (void)buffer;
    (void)destination;
    (void)element_count;
    if (error_message != NULL) *error_message = NULL;
    return 1;
}

int hto_metal_run_buffers(
    void *session,
    const char *kernel_name,
    void *const *inputs,
    size_t input_count,
    void *output,
    size_t length,
    bool reduction,
    uint64_t *gpu_ns,
    char **error_message
) {
    (void)session;
    (void)kernel_name;
    (void)inputs;
    (void)input_count;
    (void)output;
    (void)length;
    (void)reduction;
    if (gpu_ns != NULL) *gpu_ns = 0;
    if (error_message != NULL) *error_message = NULL;
    return 1;
}

int hto_metal_run_matmul_buffers(
    void *session,
    const char *kernel_name,
    void *left,
    void *right,
    void *output,
    size_t rows,
    size_t inner,
    size_t columns,
    uint64_t *gpu_ns,
    char **error_message
) {
    (void)session;
    (void)kernel_name;
    (void)left;
    (void)right;
    (void)output;
    (void)rows;
    (void)inner;
    (void)columns;
    if (gpu_ns != NULL) *gpu_ns = 0;
    if (error_message != NULL) *error_message = NULL;
    return 1;
}

void hto_metal_error_free(char *message) {
    (void)message;
}
