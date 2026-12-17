/* Kernel launch capture for differential testing.
 *
 * With PXVK_CAPTURE_LAUNCHES="a-b,c,..." (1-based launch ordinals), or
 * PXVK_CAPTURE_KERNEL=<name substring>[|<substring>...] (the first
 * PXVK_CAPTURE_COUNT launches, default 4, of each matching kernel), each
 * selected cuLaunchKernel is bracketed by full snapshots of every live device
 * allocation and module global. PXVK_CAPTURE_KERNEL=* takes every kernel.
 * With both, the count starts again in each launch range.
 *
 * With PXVK_CAPTURE_KEY=<F1..F24>, PXVK_CAPTURE_KERNEL captures nothing until
 * that key is pressed, and each press starts the counts again: the next
 * PXVK_CAPTURE_COUNT launches of each kernel after it are captured.
 *
 * PXVK_CAPTURE_RERUNS=n then repeats the launch n times from the same memory,
 * and writes the pages that differ from .after as .after2, .after3, ... There
 * the native result depends on thread timing. Memory and CUDA arrays are
 * restored in between.
 *
 * PXVK_CAPTURE_TIME=n times the launch natively: n more runs from the same
 * memory, each after a short busy kernel so that the host's launch call is
 * not in the time. The best goes into the .txt as "native_gpu_ms", the
 * counterpart of pxvk-replay --time; the memory after the launch is then put
 * back.
 *
 * A capture is three files:
 *
 *   capture_NNNNNN.txt     metadata (kernel, fatbin, launch shape, params,
 *                          module globals, CUDA arrays, texture bindings,
 *                          texture and surface objects)
 *   capture_NNNNNN.before  sparse memory image before the launch
 *   capture_NNNNNN.after   sparse memory image after the launch
 *
 * Sparse images are a sequence of {u32 address, u32 bytes, data} records
 * covering only 4 KiB pages that contain a nonzero byte. 64-bit processes
 * write {u64 address, u64 bytes, data} records instead, with 16-digit
 * addresses in the metadata, marked by a first line "pointer_bits 64".
 * .after2 and later hold the 4 KiB pages that differ from .after, zero or not.
 *
 * A CUDA array has no address, so each gets a made-up one, above any real
 * address, under which its rows appear in the images without padding:
 * "array <address> <width> <height> <depth> <format> <channels>". A texture
 * reference or object whose address is such an address is on that array, as is
 * the surface object in "surfobj <handle> <address>". 32-bit processes have no
 * room for such addresses, and their arrays are not captured.
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "capture.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CAPTURE_MAX_RANGES 1024
#define CAPTURE_SPEC_BYTES 16384
#define CAPTURE_PAGE 4096u
#ifdef _WIN64
#define CAPTURE_ADDRESS "%016llx"
#else
#define CAPTURE_ADDRESS "%08llx"
#endif

typedef struct record {
    struct record *next;
    uint64_t key;     /* handle or device address */
    uintptr_t owner;  /* module handle */
    uint64_t base, size;
    int format, components;
    unsigned int ordinal;
    char name[512];
    capture_array array; /* g_arrays */
} record;

/* Made-up addresses of arrays: 4 GiB apart, above every user-mode address. */
#define CAPTURE_ARRAY_BASE 0xA000000000000000ull

static CRITICAL_SECTION g_capture_lock;
static bool g_capture_enabled;
static unsigned int g_ranges[CAPTURE_MAX_RANGES][2];
static unsigned int g_range_count;
static unsigned int g_frames[CAPTURE_MAX_RANGES];
static unsigned int g_frame_count;
static volatile LONG g_launch_ordinal;
static char g_kernel_filter[256]; /* PXVK_CAPTURE_KERNEL: name substring */
static unsigned int g_kernel_limit;
/* Launches taken per kernel name, for PXVK_CAPTURE_KERNEL. */
#define CAPTURE_MAX_KERNELS 512
static struct {
    char name[512];
    unsigned int taken;
} g_kernel_taken[CAPTURE_MAX_KERNELS];
static unsigned int g_kernel_count;
static int g_key;        /* PXVK_CAPTURE_KEY: virtual-key code, 0 if unset */
static bool g_key_down;
static bool g_armed;     /* the key has been pressed */
static unsigned int g_reruns; /* PXVK_CAPTURE_RERUNS */
static unsigned int g_time_runs; /* PXVK_CAPTURE_TIME */

/* Whether name contains one of the '|'-separated substrings of the filter. */
static bool kernel_matches(const char *name)
{
    const char *cursor = g_kernel_filter;
    if (strcmp(cursor, "*") == 0) return true;
    while (*cursor != '\0') {
        const char *end = strchr(cursor, '|');
        const size_t length = end != NULL ? (size_t)(end - cursor) : strlen(cursor);
        if (length != 0) {
            for (const char *at = name; *at != '\0'; ++at)
                if (strncmp(at, cursor, length) == 0) return true;
        }
        if (end == NULL) break;
        cursor = end + 1;
    }
    return false;
}

/* Counts one more launch of this kernel; false once it has its quota. */
static bool take_kernel_launch(const char *name)
{
    unsigned int i;
    for (i = 0; i < g_kernel_count; ++i)
        if (strcmp(g_kernel_taken[i].name, name) == 0) break;
    if (i == g_kernel_count) {
        if (g_kernel_count == CAPTURE_MAX_KERNELS) return false;
        strncpy(g_kernel_taken[i].name, name, sizeof(g_kernel_taken[i].name) - 1);
        ++g_kernel_count;
    }
    if (g_kernel_taken[i].taken >= g_kernel_limit) return false;
    ++g_kernel_taken[i].taken;
    return true;
}

static record *g_modules, *g_functions, *g_allocations, *g_globals, *g_texrefs, *g_texobjs;
static record *g_arrays, *g_surfobjs;
static capture_array_fn g_copy_array;
static wchar_t g_directory[1024];
static capture_sync_fn g_sync;
static capture_dtoh_fn g_dtoh;
static capture_htod_fn g_htod;

/* The memory before a launch, to repeat it from. */
typedef struct image {
    struct image *next;
    record source; /* a copy */
    uint64_t base, size;
    unsigned char data[];
} image;
static image *g_before, *g_after;

static record *find(record *list, uint64_t key)
{
    for (; list != NULL; list = list->next)
        if (list->key == key) return list;
    return NULL;
}

static record *upsert(record **list, uint64_t key)
{
    record *r = find(*list, key);
    if (r != NULL) return r;
    r = calloc(1, sizeof(*r));
    if (r == NULL) return NULL;
    r->key = key;
    r->next = *list;
    *list = r;
    return r;
}

static void remove_key(record **list, uint64_t key)
{
    for (record **link = list; *link != NULL; link = &(*link)->next) {
        if ((*link)->key == key) {
            record *dead = *link;
            *link = dead->next;
            free(dead);
            return;
        }
    }
}

void capture_initialize(const wchar_t *directory, capture_sync_fn sync, capture_dtoh_fn dtoh, capture_htod_fn htod,
                        capture_array_fn copy_array)
{
    static char spec[CAPTURE_SPEC_BYTES];
    DWORD length;
    InitializeCriticalSection(&g_capture_lock);
    wcsncpy(g_directory, directory, 1023);
    g_sync = sync;
    g_dtoh = dtoh;
    g_htod = htod;
    g_copy_array = copy_array;
    length = GetEnvironmentVariableA("PXVK_CAPTURE_RERUNS", spec, sizeof(spec));
    if (length != 0 && length < sizeof(spec)) g_reruns = (unsigned int)strtoul(spec, NULL, 10);
    if (g_reruns > 7) g_reruns = 7; /* .after2 to .after8 */
    length = GetEnvironmentVariableA("PXVK_CAPTURE_TIME", spec, sizeof(spec));
    if (length != 0 && length < sizeof(spec)) g_time_runs = (unsigned int)strtoul(spec, NULL, 10);
    length = GetEnvironmentVariableA("PXVK_CAPTURE_KEY", spec, sizeof(spec));
    if (length != 0 && length < sizeof(spec)) {
        const unsigned long number = (spec[0] == 'F' || spec[0] == 'f') ? strtoul(spec + 1, NULL, 10) : 0;
        if (number >= 1 && number <= 24)
            g_key = VK_F1 + (int)number - 1;
        else
            fprintf(stderr, "pxvk-trace: PXVK_CAPTURE_KEY must be F1 to F24\n");
    }
    length = GetEnvironmentVariableA("PXVK_CAPTURE_FRAMES", spec, sizeof(spec));
    if (length >= sizeof(spec)) {
        fprintf(stderr, "pxvk-trace: PXVK_CAPTURE_FRAMES longer than %u characters is ignored\n",
                (unsigned)sizeof(spec) - 1);
    } else if (length != 0) {
        char *cursor = spec;
        while (*cursor != '\0' && g_frame_count < CAPTURE_MAX_RANGES) {
            char *end = NULL;
            const unsigned long frame = strtoul(cursor, &end, 10);
            if (end == cursor) break;
            g_frames[g_frame_count++] = (unsigned int)frame;
            cursor = *end == ',' ? end + 1 : end;
        }
        if (*cursor != '\0')
            fprintf(stderr, "pxvk-trace: PXVK_CAPTURE_FRAMES: only the first %u frames are used\n", g_frame_count);
        g_capture_enabled = g_frame_count != 0;
    }
    length = GetEnvironmentVariableA("PXVK_CAPTURE_KERNEL", g_kernel_filter, sizeof(g_kernel_filter));
    if (length >= sizeof(g_kernel_filter)) g_kernel_filter[0] = '\0';
    if (g_kernel_filter[0] != '\0') {
        g_kernel_limit = 4;
        length = GetEnvironmentVariableA("PXVK_CAPTURE_COUNT", spec, sizeof(spec));
        if (length != 0 && length < sizeof(spec)) g_kernel_limit = (unsigned int)strtoul(spec, NULL, 10);
        g_capture_enabled = true;
    }
    length = GetEnvironmentVariableA("PXVK_CAPTURE_LAUNCHES", spec, sizeof(spec));
    if (length == 0 || length >= sizeof(spec)) return;
    for (char *cursor = spec; *cursor != '\0' && g_range_count < CAPTURE_MAX_RANGES;) {
        char *end = NULL;
        unsigned long first = strtoul(cursor, &end, 10);
        unsigned long last = first;
        if (end == cursor) break;
        if (*end == '-') {
            cursor = end + 1;
            last = strtoul(cursor, &end, 10);
        }
        g_ranges[g_range_count][0] = (unsigned int)first;
        g_ranges[g_range_count][1] = (unsigned int)last;
        ++g_range_count;
        cursor = *end == ',' ? end + 1 : end;
    }
    g_capture_enabled = g_capture_enabled || g_range_count != 0;
}

static unsigned int current_frame(void)
{
    char text[32];
    const DWORD length = GetEnvironmentVariableA("PXVK_FRAME", text, sizeof(text));
    return length == 0 || length >= sizeof(text) ? 0u : (unsigned int)strtoul(text, NULL, 10);
}

void capture_note_module(void *module, unsigned int fatbin_ordinal)
{
    record *r;
    EnterCriticalSection(&g_capture_lock);
    r = upsert(&g_modules, (uintptr_t)module);
    if (r != NULL) r->ordinal = fatbin_ordinal;
    LeaveCriticalSection(&g_capture_lock);
}

void capture_note_function(void *function, void *module, const char *name)
{
    record *r;
    EnterCriticalSection(&g_capture_lock);
    r = upsert(&g_functions, (uintptr_t)function);
    if (r != NULL) {
        r->owner = (uintptr_t)module;
        strncpy(r->name, name, sizeof(r->name) - 1);
    }
    LeaveCriticalSection(&g_capture_lock);
}

void capture_note_alloc(uint64_t base, uint64_t size)
{
    record *r;
    EnterCriticalSection(&g_capture_lock);
    r = upsert(&g_allocations, base);
    if (r != NULL) {
        r->base = base;
        r->size = size;
    }
    LeaveCriticalSection(&g_capture_lock);
}

void capture_note_free(uint64_t base)
{
    EnterCriticalSection(&g_capture_lock);
    remove_key(&g_allocations, base);
    LeaveCriticalSection(&g_capture_lock);
}

static void remove_owned(record **list, uintptr_t owner, bool all)
{
    for (record **link = list; *link != NULL;) {
        if (all || (*link)->owner == owner) {
            record *dead = *link;
            *link = dead->next;
            free(dead);
        } else {
            link = &(*link)->next;
        }
    }
}

void capture_forget_module(void *module)
{
    EnterCriticalSection(&g_capture_lock);
    remove_owned(&g_globals, (uintptr_t)module, false);
    remove_owned(&g_texrefs, (uintptr_t)module, false);
    remove_owned(&g_functions, (uintptr_t)module, false);
    remove_key(&g_modules, (uintptr_t)module);
    LeaveCriticalSection(&g_capture_lock);
}

void capture_forget_all(void)
{
    EnterCriticalSection(&g_capture_lock);
    remove_owned(&g_globals, 0, true);
    remove_owned(&g_texrefs, 0, true);
    remove_owned(&g_texobjs, 0, true);
    remove_owned(&g_surfobjs, 0, true);
    remove_owned(&g_arrays, 0, true);
    remove_owned(&g_functions, 0, true);
    remove_owned(&g_modules, 0, true);
    remove_owned(&g_allocations, 0, true);
    LeaveCriticalSection(&g_capture_lock);
}

void capture_note_global(void *module, const char *name, uint64_t base, uint64_t size)
{
    record *r;
    EnterCriticalSection(&g_capture_lock);
    r = upsert(&g_globals, base);
    if (r != NULL) {
        r->owner = (uintptr_t)module;
        r->base = base;
        r->size = size;
        strncpy(r->name, name, sizeof(r->name) - 1);
    }
    LeaveCriticalSection(&g_capture_lock);
}

void capture_note_texref(void *texref, void *module, const char *name)
{
    record *r;
    EnterCriticalSection(&g_capture_lock);
    r = upsert(&g_texrefs, (uintptr_t)texref);
    if (r != NULL) {
        r->owner = (uintptr_t)module;
        strncpy(r->name, name, sizeof(r->name) - 1);
    }
    LeaveCriticalSection(&g_capture_lock);
}

void capture_note_texref_address(void *texref, uint64_t base, uint64_t bytes)
{
    record *r;
    EnterCriticalSection(&g_capture_lock);
    r = upsert(&g_texrefs, (uintptr_t)texref);
    if (r != NULL) {
        r->base = base;
        r->size = bytes;
    }
    LeaveCriticalSection(&g_capture_lock);
}

void capture_note_texref_format(void *texref, int format, int components)
{
    record *r;
    EnterCriticalSection(&g_capture_lock);
    r = upsert(&g_texrefs, (uintptr_t)texref);
    if (r != NULL) {
        r->format = format;
        r->components = components;
    }
    LeaveCriticalSection(&g_capture_lock);
}

void capture_note_texobj(uint64_t object, uint64_t base, uint64_t bytes, int format, int components)
{
    record *r;
    EnterCriticalSection(&g_capture_lock);
    r = upsert(&g_texobjs, object);
    if (r != NULL) {
        r->base = base;
        r->size = bytes;
        r->format = format;
        r->components = components;
    }
    LeaveCriticalSection(&g_capture_lock);
}

void capture_note_texobj_destroy(uint64_t object)
{
    EnterCriticalSection(&g_capture_lock);
    remove_key(&g_texobjs, object);
    LeaveCriticalSection(&g_capture_lock);
}

void capture_note_array(void *array, const capture_array *shape)
{
    static unsigned int count;
    record *r;
    if (sizeof(void *) != 8) return; /* no room for made-up addresses */
    EnterCriticalSection(&g_capture_lock);
    remove_key(&g_arrays, (uintptr_t)array);
    r = upsert(&g_arrays, (uintptr_t)array);
    if (r != NULL) {
        r->array = *shape;
        r->base = CAPTURE_ARRAY_BASE + ((uint64_t)count++ << 32);
        r->size = (uint64_t)shape->row_bytes * (shape->height ? shape->height : 1) * (shape->depth ? shape->depth : 1);
        r->format = shape->format;
        r->components = shape->channels;
    }
    LeaveCriticalSection(&g_capture_lock);
}

void capture_note_array_destroy(void *array)
{
    EnterCriticalSection(&g_capture_lock);
    remove_key(&g_arrays, (uintptr_t)array);
    LeaveCriticalSection(&g_capture_lock);
}

/* Makes the reference or object in `list` one on an array. */
static void note_on_array(record **list, uint64_t key, void *array)
{
    record *r, *a;
    EnterCriticalSection(&g_capture_lock);
    a = find(g_arrays, (uintptr_t)array);
    r = upsert(list, key);
    if (r != NULL) {
        r->base = a != NULL ? a->base : 0;
        r->size = a != NULL ? a->size : 0;
        r->format = a != NULL ? a->format : 0;
        r->components = a != NULL ? a->components : 0;
    }
    LeaveCriticalSection(&g_capture_lock);
}

void capture_note_texref_array(void *texref, void *array) { note_on_array(&g_texrefs, (uintptr_t)texref, array); }
void capture_note_texobj_array(uint64_t object, void *array) { note_on_array(&g_texobjs, object, array); }
void capture_note_surfobj(uint64_t object, void *array) { note_on_array(&g_surfobjs, object, array); }

void capture_note_surfobj_destroy(uint64_t object)
{
    EnterCriticalSection(&g_capture_lock);
    remove_key(&g_surfobjs, object);
    LeaveCriticalSection(&g_capture_lock);
}

/* An allocation, module global or array, whose record r is. */
static int read_memory(const record *r, void *destination)
{
    if (r->array.width != 0) return g_copy_array((void *)(uintptr_t)r->key, &r->array, destination, false);
    return g_dtoh(destination, r->base, (size_t)r->size);
}

static FILE *open_file(unsigned int ordinal, const wchar_t *suffix)
{
    wchar_t path[1200];
    swprintf(path, 1200, L"%ls\\capture_%06u.%ls", g_directory, ordinal, suffix);
    return _wfopen(path, L"wb");
}

static void write_region(FILE *file, const record *r, unsigned char *buffer)
{
    const uint64_t base = r->base, size = r->size;
    if (read_memory(r, buffer) != 0) return;
    /* Emit runs of nonzero pages. */
    for (uint64_t page = 0; page < size;) {
        uint64_t length = size - page < CAPTURE_PAGE ? size - page : CAPTURE_PAGE;
        bool nonzero = false;
        for (uint64_t i = 0; i < length && !nonzero; ++i) nonzero = buffer[page + i] != 0;
        if (!nonzero) {
            page += length;
            continue;
        }
        uint64_t run_end = page + length;
        while (run_end < size) {
            uint64_t next = size - run_end < CAPTURE_PAGE ? size - run_end : CAPTURE_PAGE;
            bool any = false;
            for (uint64_t i = 0; i < next && !any; ++i) any = buffer[run_end + i] != 0;
            if (!any) break;
            run_end += next;
        }
        {
            const uintptr_t header[2] = {(uintptr_t)(base + page), (uintptr_t)(run_end - page)};
            fwrite(header, sizeof(header), 1, file);
            fwrite(buffer + page, 1, (size_t)(run_end - page), file);
        }
        page = run_end;
    }
}

static void snapshot(unsigned int ordinal, const wchar_t *suffix)
{
    FILE *file = open_file(ordinal, suffix);
    uint64_t largest = 0;
    unsigned char *buffer;
    if (file == NULL) return;
    for (record *r = g_allocations; r != NULL; r = r->next)
        if (r->size > largest) largest = r->size;
    for (record *r = g_globals; r != NULL; r = r->next)
        if (r->size > largest) largest = r->size;
    for (record *r = g_arrays; r != NULL; r = r->next)
        if (r->size > largest) largest = r->size;
    buffer = malloc(largest ? (size_t)largest : 1);
    if (buffer != NULL) {
        for (record *r = g_allocations; r != NULL; r = r->next) write_region(file, r, buffer);
        for (record *r = g_globals; r != NULL; r = r->next) write_region(file, r, buffer);
        for (record *r = g_arrays; r != NULL; r = r->next) write_region(file, r, buffer);
        free(buffer);
    }
    fclose(file);
}

static void free_images(image **list)
{
    while (*list != NULL) {
        image *dead = *list;
        *list = dead->next;
        free(dead);
    }
}

static void keep_records(record *list, image **kept)
{
    for (record *r = list; r != NULL; r = r->next) {
        image *i = malloc(sizeof(*i) + (size_t)r->size);
        if (i == NULL) continue;
        i->source = *r;
        i->base = r->base;
        i->size = r->size;
        if (read_memory(r, i->data) != 0) {
            free(i);
            continue;
        }
        i->next = *kept;
        *kept = i;
    }
}

static void keep_memory(image **kept)
{
    keep_records(g_allocations, kept);
    keep_records(g_globals, kept);
    keep_records(g_arrays, kept);
}

/* The pages that differ from the kept image. */
static void snapshot_changes(unsigned int ordinal, const wchar_t *suffix, const image *list)
{
    FILE *file = open_file(ordinal, suffix);
    if (file == NULL) return;
    for (const image *i = list; i != NULL; i = i->next) {
        unsigned char *now = malloc((size_t)i->size);
        if (now != NULL && read_memory(&i->source, now) == 0) {
            for (uint64_t page = 0; page < i->size; page += CAPTURE_PAGE) {
                const uint64_t length = i->size - page < CAPTURE_PAGE ? i->size - page : CAPTURE_PAGE;
                const uintptr_t header[2] = {(uintptr_t)(i->base + page), (uintptr_t)length};
                if (memcmp(now + page, i->data + page, (size_t)length) == 0) continue;
                fwrite(header, sizeof(header), 1, file);
                fwrite(now + page, 1, (size_t)length, file);
            }
        }
        free(now);
    }
    fclose(file);
}

/* Whether the capture key has been pressed, starting the counts again at each
 * press. GetAsyncKeyState's low bit also catches a press between launches. */
static bool key_armed(void)
{
    const SHORT state = GetAsyncKeyState(g_key);
    const bool down = (state & 0x8000) != 0;
    if ((down && !g_key_down) || (!down && (state & 1) != 0)) {
        g_armed = true;
        g_kernel_count = 0;
        memset(g_kernel_taken, 0, sizeof(g_kernel_taken));
        MessageBeep(MB_OK);
    }
    g_key_down = down;
    return g_armed;
}

/* The launch range that holds this ordinal, or -1. */
static int launch_range(unsigned int ordinal)
{
    for (unsigned int i = 0; i < g_range_count; ++i)
        if (ordinal >= g_ranges[i][0] && ordinal <= g_ranges[i][1]) return (int)i;
    return -1;
}

static bool selected(unsigned int ordinal)
{
    if (g_frame_count != 0) {
        const unsigned int frame = current_frame();
        for (unsigned int i = 0; i < g_frame_count; ++i)
            if (g_frames[i] == frame) return true;
    }
    return launch_range(ordinal) >= 0;
}

unsigned int capture_launch_begin(void *function, const unsigned int grid[3], const unsigned int block[3],
                                  unsigned int shared_bytes, const void *params, size_t param_bytes)
{
    const unsigned int ordinal = (unsigned int)InterlockedIncrement(&g_launch_ordinal);
    FILE *meta;
    record *fn, *module;
    if (!g_capture_enabled) return 0;
    if (g_kernel_filter[0] != '\0') {
        /* By name: the first PXVK_CAPTURE_COUNT matching launches, in each of
         * the PXVK_CAPTURE_LAUNCHES ranges when those are also given. */
        static int last_range = -1;
        const int range = launch_range(ordinal);
        if (g_range_count != 0 && range < 0) return 0;
        EnterCriticalSection(&g_capture_lock);
        if (range != last_range) {
            last_range = range;
            g_kernel_count = 0;
            memset(g_kernel_taken, 0, sizeof(g_kernel_taken));
        }
        if (g_key != 0 && !key_armed()) {
            LeaveCriticalSection(&g_capture_lock);
            return 0;
        }
        fn = find(g_functions, (uintptr_t)function);
        if (fn == NULL || !kernel_matches(fn->name) || !take_kernel_launch(fn->name)) {
            LeaveCriticalSection(&g_capture_lock);
            return 0;
        }
    } else {
        if (!selected(ordinal)) return 0;
        EnterCriticalSection(&g_capture_lock);
    }
    g_sync();
    fn = find(g_functions, (uintptr_t)function);
    module = fn != NULL ? find(g_modules, fn->owner) : NULL;
    meta = open_file(ordinal, L"txt");
    if (meta != NULL) {
        if (sizeof(void *) == 8) fprintf(meta, "pointer_bits 64\n");
        fprintf(meta, "kernel %s\n", fn != NULL ? fn->name : "?");
        fprintf(meta, "frame %u\nlaunch %u\n", current_frame(), ordinal);
        fprintf(meta, "fatbin %u\n", module != NULL ? module->ordinal : 0u);
        fprintf(meta, "grid %u %u %u\nblock %u %u %u\nshared %u\n", grid[0], grid[1], grid[2],
                block[0], block[1], block[2], shared_bytes);
        fprintf(meta, "params ");
        for (size_t i = 0; i < param_bytes; ++i) fprintf(meta, "%02x", ((const unsigned char *)params)[i]);
        fprintf(meta, "\n");
        for (record *g = g_globals; g != NULL; g = g->next)
            if (fn != NULL && g->owner == fn->owner)
                fprintf(meta, "global %s " CAPTURE_ADDRESS " %llu\n", g->name, (unsigned long long)g->base,
                        (unsigned long long)g->size);
        for (record *a = g_arrays; a != NULL; a = a->next)
            fprintf(meta, "array " CAPTURE_ADDRESS " %llu %llu %llu %d %d\n", (unsigned long long)a->base,
                    (unsigned long long)a->array.width, (unsigned long long)a->array.height,
                    (unsigned long long)a->array.depth, a->format, a->components);
        for (record *t = g_texrefs; t != NULL; t = t->next)
            if (fn != NULL && t->owner == fn->owner)
                fprintf(meta, "texref %s " CAPTURE_ADDRESS " %llu %d %d\n", t->name, (unsigned long long)t->base,
                        (unsigned long long)t->size, t->format, t->components);
        for (record *t = g_texobjs; t != NULL; t = t->next)
            fprintf(meta, "texobj %016llx " CAPTURE_ADDRESS " %llu %d %d\n", (unsigned long long)t->key,
                    (unsigned long long)t->base, (unsigned long long)t->size, t->format, t->components);
        for (record *t = g_surfobjs; t != NULL; t = t->next)
            fprintf(meta, "surfobj %016llx " CAPTURE_ADDRESS "\n", (unsigned long long)t->key, (unsigned long long)t->base);
        for (record *a = g_allocations; a != NULL; a = a->next)
            fprintf(meta, "allocation " CAPTURE_ADDRESS " %llu\n", (unsigned long long)a->base, (unsigned long long)a->size);
        fclose(meta);
    }
    snapshot(ordinal, L"before");
    if (g_reruns != 0 || g_time_runs != 0) keep_memory(&g_before);
    return ordinal;
}

/* Puts a kept image back into device memory and CUDA arrays. */
static bool restore_images(const image *list)
{
    bool restored = true;
    for (const image *b = list; b != NULL; b = b->next)
        if ((b->source.array.width != 0
                 ? g_copy_array((void *)(uintptr_t)b->source.key, &b->source.array, (void *)b->data, true)
                 : g_htod(b->base, b->data, (size_t)b->size)) != 0)
            restored = false;
    return restored;
}

void capture_launch_end(unsigned int token, capture_relaunch_fn relaunch, capture_timed_relaunch_fn timed_relaunch,
                        void *context)
{
    if (token == 0) return;
    g_sync();
    snapshot(token, L"after");
    if (g_reruns != 0 || g_time_runs != 0) keep_memory(&g_after);
    for (unsigned int i = 0; i < g_reruns; ++i) {
        wchar_t suffix[16];
        const bool restored = restore_images(g_before);
        if (relaunch(context) != 0 || !restored) break;
        g_sync();
        swprintf(suffix, 16, L"after%u", i + 2);
        snapshot_changes(token, suffix, g_after);
    }
    if (g_time_runs != 0 && timed_relaunch != NULL) {
        float best = -1;
        for (unsigned int i = 0; i < g_time_runs; ++i) {
            float ms;
            if (!restore_images(g_before) || timed_relaunch(context, &ms) != 0) break;
            if (best < 0 || ms < best) best = ms;
        }
        restore_images(g_after);
        g_sync();
        if (best >= 0) {
            wchar_t path[1200];
            FILE *meta;
            swprintf(path, 1200, L"%ls\\capture_%06u.txt", g_directory, token);
            meta = _wfopen(path, L"ab");
            if (meta != NULL) {
                fprintf(meta, "native_gpu_ms %.4f\n", best);
                fclose(meta);
            }
        }
    }
    free_images(&g_before);
    free_images(&g_after);
    LeaveCriticalSection(&g_capture_lock);
}
