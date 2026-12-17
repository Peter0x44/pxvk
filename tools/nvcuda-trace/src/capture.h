#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <wchar.h>

typedef int (*capture_sync_fn)(void);
typedef int (*capture_dtoh_fn)(void *destination, uint64_t source, size_t bytes);

typedef int (*capture_htod_fn)(uint64_t destination, const void *source, size_t bytes);
typedef int (*capture_relaunch_fn)(void *context);
/* Repeats the launch with the GPU kept busy before it, so that *ms is the
 * kernel's own GPU time; for PXVK_CAPTURE_TIME. */
typedef int (*capture_timed_relaunch_fn)(void *context, float *ms);

/* A CUDA array as cuArray3DGetDescriptor gives it: height is 0 for 1D arrays,
 * depth for 1D and 2D ones. */
typedef struct capture_array {
    size_t width, height, depth;
    int format, channels;
    size_t row_bytes;
} capture_array;
/* Copies a whole array to or from tightly packed host memory. */
typedef int (*capture_array_fn)(void *array, const capture_array *shape, void *host, bool to_array);

void capture_initialize(const wchar_t *directory, capture_sync_fn sync, capture_dtoh_fn dtoh, capture_htod_fn htod,
                        capture_array_fn copy_array);
void capture_note_module(void *module, unsigned int fatbin_ordinal);
void capture_note_function(void *function, void *module, const char *name);
void capture_note_alloc(uint64_t base, uint64_t size);
void capture_note_free(uint64_t base);
void capture_forget_module(void *module); /* cuModuleUnload */
void capture_forget_all(void);            /* cuCtxDestroy: every module and allocation */
void capture_note_global(void *module, const char *name, uint64_t base, uint64_t size);
void capture_note_texref(void *texref, void *module, const char *name);
void capture_note_texref_address(void *texref, uint64_t base, uint64_t bytes);
void capture_note_texref_format(void *texref, int format, int components);
/* Texture objects on linear memory. */
void capture_note_texobj(uint64_t object, uint64_t base, uint64_t bytes, int format, int components);
void capture_note_texobj_destroy(uint64_t object);
void capture_note_array(void *array, const capture_array *shape);
void capture_note_array_destroy(void *array);
/* Texture references and objects, and surface objects, on arrays. */
void capture_note_texref_array(void *texref, void *array);
void capture_note_texobj_array(uint64_t object, void *array);
void capture_note_surfobj(uint64_t object, void *array);
void capture_note_surfobj_destroy(uint64_t object);
/* Returns a nonzero token when this launch is captured; pass it to _end. */
unsigned int capture_launch_begin(void *function, const unsigned int grid[3],
                                  const unsigned int block[3], unsigned int shared_bytes,
                                  const void *params, size_t param_bytes);
/* relaunch repeats the launch, for PXVK_CAPTURE_RERUNS; timed_relaunch, for
 * PXVK_CAPTURE_TIME. */
void capture_launch_end(unsigned int token, capture_relaunch_fn relaunch, capture_timed_relaunch_fn timed_relaunch,
                        void *context);
