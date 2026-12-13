#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <wchar.h>

typedef int (*capture_sync_fn)(void);
typedef int (*capture_dtoh_fn)(void *destination, uint64_t source, size_t bytes);

typedef int (*capture_htod_fn)(uint64_t destination, const void *source, size_t bytes);
typedef int (*capture_relaunch_fn)(void *context);

void capture_initialize(const wchar_t *directory, capture_sync_fn sync, capture_dtoh_fn dtoh, capture_htod_fn htod);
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
/* Returns a nonzero token when this launch is captured; pass it to _end. */
unsigned int capture_launch_begin(void *function, const unsigned int grid[3],
                                  const unsigned int block[3], unsigned int shared_bytes,
                                  const void *params, size_t param_bytes);
/* relaunch repeats the launch, for PXVK_CAPTURE_RERUNS. */
void capture_launch_end(unsigned int token, capture_relaunch_fn relaunch, void *context);
