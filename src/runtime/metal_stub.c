#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <pthread.h>

typedef struct {
    pthread_mutex_t mutex;
    pthread_cond_t condition;
    uint64_t epoch;
} HTOCompletionHub;

void *hto_completion_hub_create(void) {
    HTOCompletionHub *hub = calloc(1, sizeof(HTOCompletionHub));
    if (hub == NULL) return NULL;
    pthread_mutex_init(&hub->mutex, NULL);
    pthread_cond_init(&hub->condition, NULL);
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
    uint64_t epoch = hub->epoch;
    pthread_mutex_unlock(&hub->mutex);
    return epoch;
}

uint64_t hto_completion_hub_wait_change(void *opaque_hub, uint64_t observed_epoch) {
    HTOCompletionHub *hub = opaque_hub;
    if (hub == NULL) return observed_epoch;
    pthread_mutex_lock(&hub->mutex);
    while (hub->epoch == observed_epoch)
        pthread_cond_wait(&hub->condition, &hub->mutex);
    uint64_t epoch = hub->epoch;
    pthread_mutex_unlock(&hub->mutex);
    return epoch;
}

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

int hto_metal_run_stencil_buffer(
    void *session, const char *kernel_name, void *input, void *output,
    size_t rows, size_t columns, uint64_t *gpu_ns, char **error_message
) {
    (void)session; (void)kernel_name; (void)input; (void)output;
    (void)rows; (void)columns; (void)gpu_ns; (void)error_message;
    return 1;
}

void *hto_metal_submit_buffers(
    void *session, const char *kernel_name, void *const *inputs,
    size_t input_count, void *output, size_t length, bool reduction, void *completion_hub,
    char **error_message
) {
    (void)session; (void)kernel_name; (void)inputs; (void)input_count;
    (void)output; (void)length; (void)reduction; (void)completion_hub;
    if (error_message != NULL) *error_message = NULL;
    return NULL;
}

void *hto_metal_submit_matmul_buffers(
    void *session, const char *kernel_name, void *left, void *right,
    void *output, size_t rows, size_t inner, size_t columns, void *completion_hub,
    char **error_message
) {
    (void)session; (void)kernel_name; (void)left; (void)right; (void)output;
    (void)rows; (void)inner; (void)columns; (void)completion_hub;
    if (error_message != NULL) *error_message = NULL;
    return NULL;
}

void *hto_metal_submit_stencil_buffer(
    void *session, const char *kernel_name, void *input, void *output,
    size_t rows, size_t columns, void *completion_hub, char **error_message
) {
    (void)session; (void)kernel_name; (void)input; (void)output;
    (void)rows; (void)columns; (void)completion_hub;
    if (error_message != NULL) *error_message = NULL;
    return NULL;
}

int hto_metal_command_wait(void *command, uint64_t *gpu_ns, char **error_message) {
    (void)command;
    if (gpu_ns != NULL) *gpu_ns = 0;
    if (error_message != NULL) *error_message = NULL;
    return 1;
}

bool hto_metal_command_completed(void *command) {
    (void)command;
    return false;
}

void hto_metal_command_destroy(void *command) {
    (void)command;
}

void hto_metal_error_free(char *message) {
    (void)message;
}
