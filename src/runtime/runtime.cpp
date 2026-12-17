// pxvk nvcuda.dll: CUDA driver API for GPU PhysX on Vulkan, for 32-bit and
// 64-bit applications.
//
// Architecture (see docs/architecture.md):
//   * Modules arrive as classic fatbins (through CUDART's private export
//     table) or PTX text. Their PTX is parsed once; module globals are
//     allocated immediately; each kernel is compiled to SPIR-V on first use.
//   * CUDA device memory is a single device-local Vulkan buffer. Device
//     pointers are byte offsets into it (the first 64 KiB are never used, so
//     null and small values stay invalid). They fit in 32 bits in 64-bit
//     applications too, whose pointers have a zero upper half.
//   * Pinned host memory (cuMemHostAlloc) is host-visible Vulkan memory, so
//     async copies to/from it are plain recorded GPU copies.
//   * All work is recorded into one ordered batch and submitted only when the
//     host must observe results (synchronous copies, synchronize calls). All
//     streams share that order, which CUDA permits.
#include "cuda_abi.h"
#include "runtime.h"

#include <d3d10.h>
#include <d3d11.h>
#include <d3d11_4.h>

#include "compiler.h"
#include "device.h"
#include "fatbin.h"
#include "settings.h"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace pxvk;

constexpr std::uint32_t kHeapReserve = 0x10000;
constexpr std::uint32_t kAllocationAlignment = 256;
constexpr std::uint32_t kWrapperMagic = 0x466243b1u;
constexpr std::uint32_t kFatbinMagic = 0xBA55ED50u;
constexpr int kPointerBits = static_cast<int>(sizeof(void *) * 8);

HMODULE g_module = nullptr;

// ---- settings -------------------------------------------------------------
// Environment variables and pxvk.ini files (src/settings/settings.h); all are
// described in docs/environment.md.
std::string env(const char *name) { return settings::get(name); }

// A switch is on when set to anything but empty, 0, off, false or no.
bool env_flag(const char *name) { return settings::flag(name); }

// Creates a directory and any missing parents; existing ones are fine.
void make_directories(const std::string &path)
{
    for (std::size_t i = 0; i <= path.size(); ++i) {
        if (i == path.size() || path[i] == '\\' || path[i] == '/') {
            const std::string prefix = path.substr(0, i);
            if (!prefix.empty() && prefix.back() != ':') CreateDirectoryA(prefix.c_str(), nullptr);
        }
    }
}

// ---- logging ------------------------------------------------------------
class Log {
public:
    void write(const char *format, ...)
    {
        if (!opened_) open();
        if (!file_) return;
        va_list args;
        va_start(args, format);
        std::vfprintf(file_, format, args);
        va_end(args);
        std::fputc('\n', file_);
        std::fflush(file_);
    }

private:
    // PXVK_LOG: a new log per run; missing folders are created.
    void open()
    {
        opened_ = true;
        const std::string path = env("PXVK_LOG");
        if (path.empty()) return;
        const std::size_t slash = path.find_last_of("\\/");
        if (slash != std::string::npos) make_directories(path.substr(0, slash));
        file_ = std::fopen(path.c_str(), "w");
        // Where the settings came from, before anything else.
        if (file_)
            for (const std::string &line : settings::report()) std::fprintf(file_, "%s\n", line.c_str());
    }
    bool opened_ = false;
    FILE *file_ = nullptr;
};

// ---- runtime objects --------------------------------------------------------
struct Module;

struct GraphicsResource;

// A CUDA array: rows in the heap, as kernels expect them (ptx::array_object).
struct Array {
    std::uint32_t address = 0;
    PxvkArray3DDesc desc{}; // as given: height is 0 for 1D, depth for 1D and 2D
    // The registered Direct3D resource this array stands for, and the rows
    // copies wrote since it was mapped, counted across slices: [first, end)
    // ranges, which may overlap. Rows between them must keep what Direct3D
    // has, as natively.
    GraphicsResource *graphics = nullptr;
    std::vector<std::pair<std::size_t, std::size_t>> written;

    std::size_t height() const { return std::max<std::size_t>(desc.height, 1); }
    std::size_t depth() const { return std::max<std::size_t>(desc.depth, 1); }
    std::size_t row_bytes() const { return desc.width * desc.channels * (desc.format == PXVK_FORMAT_HALF ? 2 : 4); }
    std::size_t bytes() const { return row_bytes() * height() * depth(); }
    std::uint64_t object() const
    {
        return ptx::array_object(address, static_cast<std::uint32_t>(desc.width), static_cast<std::uint32_t>(height()),
                                 static_cast<std::uint32_t>(depth()), desc.format == PXVK_FORMAT_HALF, desc.channels);
    }
};

struct TexRef {
    Module *module = nullptr;
    std::string name;
    std::uint32_t address = 0, bytes = 0;
    Array *array = nullptr; // bound instead of address and bytes
    int format = PXVK_FORMAT_FLOAT;
    int components = 1;
    int address_mode[3] = {PXVK_ADDRESS_MODE_BORDER, PXVK_ADDRESS_MODE_BORDER, PXVK_ADDRESS_MODE_BORDER};
    int filter_mode = PXVK_FILTER_MODE_POINT;
    unsigned flags = 0;
    bool warned = false; // about modes kernels do not follow
};

// A .surfref only needs a handle: APEX 1.3 looks some up after loading a
// module, but its kernels reach surfaces only through objects, and binding a
// reference (cuSurfRefSetArray) is unsupported.
struct SurfRef {
    Module *module = nullptr;
    std::string name;
};

// A compiled kernel variant. Entries live in State::kernels, keyed by PTX
// content, so modules that are unloaded and registered again (PhysX does
// this on every scene change) reuse kernels, shaders and pipelines.
struct CompiledVariant {
    ptx::CompiledKernel kernel;
    vk::Shader *shader = nullptr;
    std::string error;
};

struct Function {
    Module *module = nullptr;
    std::string name;
    CompiledVariant *variants[2] = {nullptr, nullptr}; // [0] Workgroup shared, [1] storage-backed
    std::uint64_t launches = 0;
};

struct Module {
    ptx::Module ast; // freed on unload; the shell stays so stale handles stay invalid
    CUcontext context = nullptr; // destroying it unloads the module, as in CUDA
    std::uint64_t ptx_hash = 0;
    std::map<std::string, std::pair<std::uint32_t, std::uint32_t>> globals; // address, size
    std::map<std::string, std::unique_ptr<TexRef>> texrefs;
    std::map<std::string, std::unique_ptr<SurfRef>> surfrefs;
    std::map<std::string, std::unique_ptr<Function>> functions;
};

// cuTexObjectCreate and cuSurfObjectCreate. The handle itself says what
// kernels need (ptx::texture_object, ptx::array_object); this is only for the
// handle's validity and captures. Two objects on the same memory are the same
// handle.
struct TexObject {
    std::uint32_t address = 0, bytes = 0;
    int format = 0, components = 0;
    unsigned references = 0;
};

struct HostRegion {
    vk::HostBuffer *buffer = nullptr;
    char *pointer = nullptr;
    std::size_t size = 0;
    unsigned flags = 0;
};

using ContextDestructor = void(PXVK_CUDAAPI *)(CUcontext, void *, void *);
struct ClsValue {
    void *value = nullptr;
    ContextDestructor destructor = nullptr;
};
struct Context {
    unsigned flags = 0;
    std::map<std::uintptr_t, ClsValue> cls;
};
struct Event {
    bool recorded = false;
    LARGE_INTEGER time{};
};
struct Stream {
    unsigned flags = 0;
};

struct State {
    std::recursive_mutex mutex;
    Log log;
    vk::Device device;
    bool initialized = false;
    CUresult init_result = CUDA_SUCCESS;
    ptx::CompileOptions options;
    std::string dump_directory;
    bool sync_everything = false; // PXVK_SYNC=1: wait after every operation (debugging)
    bool profile = false;         // PXVK_PROFILE=1: per-kernel GPU timing in the stats log
    std::uint64_t syncs = 0;
    std::uint64_t last_stats_launches = 0;
    std::string pipeline_cache_path;      // empty: no persistent cache
    std::uint64_t saved_pipelines = 0;    // pipeline count at the last save
    DWORD pipelines_changed_at = 0;
    bool pending_host_copies = false; // async DtoH into pinned memory recorded since the last sync

    // Device-memory allocator: first fit over freed blocks, else bump.
    std::map<std::uint32_t, std::uint32_t> free_blocks; // address -> size
    std::map<std::uint32_t, std::uint32_t> used;        // address -> size
    std::uint32_t heap_end = kHeapReserve;
    std::uint64_t heap_limit = 0;

    std::vector<std::unique_ptr<Module>> modules;
    std::map<std::string, std::unique_ptr<CompiledVariant>> kernels; // ptx hash + entry + variant
    std::set<Module *> live_modules;
    std::set<Function *> functions;
    std::set<TexRef *> texrefs;
    CUcontext primary_context = nullptr; // see dark_cudart_context
    std::map<CUtexObject, TexObject> texobjects, surfobjects;
    std::set<Array *> arrays;
    std::set<GraphicsResource *> graphics;
    std::uint64_t d3d_uploads = 0, d3d_upload_bytes = 0; // to Direct3D 11 textures on unmap
    std::map<char *, HostRegion> host;
    std::set<Context *> contexts;
    std::set<Event *> events;
    std::set<Stream *> streams;

    // Periodic statistics.
    std::uint64_t launches = 0;
    DWORD last_stats = 0;
};

State &state()
{
    static State *s = new State; // never destroyed: CUDA calls may outlive DLL detach
    return *s;
}

thread_local std::vector<CUcontext> t_context_stack;

CUcontext current_context()
{
    return t_context_stack.empty() ? nullptr : t_context_stack.back();
}

void set_current_context(CUcontext context)
{
    if (t_context_stack.empty()) t_context_stack.push_back(context);
    else t_context_stack.back() = context;
}

// ---- helpers ------------------------------------------------------------------
std::uint64_t fnv1a(const std::string &text)
{
    std::uint64_t h = 1469598103934665603ull;
    for (unsigned char c : text) h = (h ^ c) * 1099511628211ull;
    return h;
}

// PXVK_API_LOG: one line per memory/sync/launch call, tagged with the
// harness frame number, in the same format as tools/nvcuda-trace.
bool api_log_enabled()
{
    static const bool enabled = env_flag("PXVK_API_LOG");
    return enabled;
}
// CUdeviceptr as a printf argument for %08llx.
unsigned long long log_address(CUdeviceptr address) { return address; }
#define API_LOG(...)                                                                     do {                                                                                     if (api_log_enabled()) {                                                                 char api_buffer_[256];                                                               std::snprintf(api_buffer_, sizeof(api_buffer_), __VA_ARGS__);                        state().log.write("api f=%s t=%lu %s", env("PXVK_FRAME").c_str(), GetCurrentThreadId(), api_buffer_);         }                                                                                } while (0)

CUresult failure(State &s, const char *what, const std::string &error, CUresult code = CUDA_ERROR_UNKNOWN)
{
    s.log.write("error %s: %s", what, error.c_str());
    return code;
}

// Total memory as CUDA reports it: the size of the memory the heap comes
// from (device-local, or the system heap on integrated GPUs that call only
// a small carve-out device-local), up to the 3840 MiB the heap may ever
// use, not the largest heap the device can address. On Intel
// maxStorageBufferRange is 4 bytes short of 1 GiB, a system-memory heap may
// be capped below it by the address space, and PhysX 3 GPU (APEX 1.3 in
// Batman: Arkham Origins) refuses devices under 1 GiB. Free memory
// (cuMemGetInfo) still follows the heap limit.
std::uint64_t total_memory(const State &s)
{
    const vk::Capabilities &caps = s.device.caps();
    const std::uint64_t pool = caps.heap_system_bytes ? caps.heap_system_bytes : caps.device_local_bytes;
    return std::max<std::uint64_t>(s.heap_limit, std::min<std::uint64_t>(pool, 0xF0000000u));
}

CUresult initialize(State &s)
{
    if (s.initialized) return s.init_result;
    s.initialized = true;
    std::string error;
    // PXVK_VALIDATION: Vulkan validation messages go into the log.
    s.device.set_message_sink([&s](const std::string &message) { s.log.write("vulkan %s", message.c_str()); });
    if (!s.device.initialize(env("PXVK_DEVICE"), error)) {
        s.log.write("init failed: %s", error.c_str());
        s.init_result = CUDA_ERROR_NO_DEVICE;
        return s.init_result;
    }
    const auto &caps = s.device.caps();
    s.options.native_ftz = caps.native_ftz;
    s.options.no_ftz_emulation = env_flag("PXVK_NO_FTZ_EMULATION");
    s.options.preserve_denorm = caps.preserve_denorm;
    s.options.preserve_nan = caps.preserve_nan;
    s.options.emulate_warps = caps.narrow_subgroups();
    s.options.int64 = caps.int64;
    s.options.float_atomic_add = caps.float_atomic_add;
    s.options.shader_clock = caps.shader_clock;
    s.options.subgroup_shuffle = caps.subgroup_shuffle;
    s.options.subgroup_ballot = caps.subgroup_ballot;
    if (caps.maximal_reconvergence) s.options.warp_sync = ptx::CompileOptions::WarpSync::maximal;
    s.options.heap_window_shift = caps.heap_window_shift;
    s.options.heap_windows = caps.heap_windows;
    s.heap_limit = caps.max_heap_bytes;
    s.dump_directory = env("PXVK_DUMP_SPIRV");
    if (!s.dump_directory.empty()) make_directories(s.dump_directory);
    s.sync_everything = env_flag("PXVK_SYNC");
    s.profile = env_flag("PXVK_PROFILE");
    // Persistent pipeline cache: %LOCALAPPDATA%\pxvk (PXVK_CACHE_DIR
    // overrides, "off" disables), one file per driver cache identity.
    std::string cache_dir = env("PXVK_CACHE_DIR");
    if (cache_dir.empty() && !env("LOCALAPPDATA").empty()) cache_dir = env("LOCALAPPDATA") + "\\pxvk";
    if (!cache_dir.empty() && _stricmp(cache_dir.c_str(), "off") != 0) {
        make_directories(cache_dir);
        s.pipeline_cache_path = cache_dir + "\\pipelines-" + caps.pipeline_cache_uuid + ".bin";
        s.device.load_pipeline_cache(s.pipeline_cache_path);
    }
    s.device.set_timing(s.profile);
    s.log.write("init device=\"%s\" vendor=%04x subgroup=%u native_ftz=%d preserve_denorm=%d subgroup_control=%d warp_subgroup=%u preserve_nan=%d shared=%u heap_limit=%lluMiB total_memory=%lluMiB heap_memory=%s heap_windows=%u warp_emulation=%d maximal_reconvergence=%d float_atomics=%d shader_int64=%d ftz_emulation=%d sms=%u nvapi=%s",
                caps.name.c_str(), caps.vendor_id, caps.subgroup_size, caps.native_ftz, caps.preserve_denorm,
                caps.subgroup_control, caps.warp_subgroup_size, caps.preserve_nan, caps.max_shared_bytes,
                static_cast<unsigned long long>(s.heap_limit >> 20),
                static_cast<unsigned long long>(total_memory(s) >> 20), caps.heap_system_bytes ? "system" : "device",
                caps.heap_windows, s.options.emulate_warps, caps.maximal_reconvergence, s.options.float_atomic_add,
                caps.int64,
                !caps.native_ftz && !s.options.no_ftz_emulation, caps.multiprocessor_count, pxvk::runtime::nvapi_mode());
    if (caps.validation != "off") s.log.write("validation %s", caps.validation.c_str());
    if (caps.free_address_space)
        s.log.write("heap address space: largest free %lluMiB, heap limit capped to fit",
                    static_cast<unsigned long long>(caps.free_address_space >> 20));
    return CUDA_SUCCESS;
}

CUresult require(State &s)
{
    if (!s.initialized) return CUDA_ERROR_NOT_INITIALIZED;
    return s.init_result;
}

// ---- device memory ---------------------------------------------------------------
// Returns [start, start + size) to the free list, merging it with adjacent
// free blocks; space that reaches the top of the heap lowers heap_end
// instead, so later bump allocations can use it.
void add_free(State &s, std::uint32_t start, std::uint32_t size)
{
    auto next = s.free_blocks.find(start + size);
    if (next != s.free_blocks.end()) {
        size += next->second;
        s.free_blocks.erase(next);
    }
    auto prev = s.free_blocks.lower_bound(start);
    if (prev != s.free_blocks.begin()) {
        --prev;
        if (prev->first + prev->second == start) {
            start = prev->first;
            size += prev->second;
            s.free_blocks.erase(prev);
        }
    }
    if (std::uint64_t(start) + size == s.heap_end) s.heap_end = start;
    else s.free_blocks[start] = size;
}

CUresult allocate(State &s, std::size_t requested, std::uint32_t alignment, std::uint32_t &address)
{
    const std::uint64_t size = (std::uint64_t(requested) + kAllocationAlignment - 1) & ~std::uint64_t(kAllocationAlignment - 1);
    if (size == 0 || size > 0xFFFFFFFFu) return CUDA_ERROR_INVALID_VALUE;
    alignment = std::max(alignment, kAllocationAlignment);
    for (auto it = s.free_blocks.begin(); it != s.free_blocks.end(); ++it) {
        const std::uint64_t start = (std::uint64_t(it->first) + alignment - 1) & ~std::uint64_t(alignment - 1);
        const std::uint64_t end = std::uint64_t(it->first) + it->second;
        if (start + size > end) continue;
        const std::uint32_t block = it->first, block_size = it->second;
        s.free_blocks.erase(it);
        if (start > block) s.free_blocks[block] = static_cast<std::uint32_t>(start - block);
        if (start + size < end) s.free_blocks[static_cast<std::uint32_t>(start + size)] = static_cast<std::uint32_t>(end - start - size);
        (void)block_size;
        address = static_cast<std::uint32_t>(start);
        s.used[address] = static_cast<std::uint32_t>(size);
        return CUDA_SUCCESS;
    }
    const std::uint64_t start = (std::uint64_t(s.heap_end) + alignment - 1) & ~std::uint64_t(alignment - 1);
    if (start + size > s.heap_limit) return CUDA_ERROR_OUT_OF_MEMORY;
    std::string error;
    const std::uint64_t heap_before = s.device.heap_size();
    if (!s.device.ensure_heap(start + size, error)) {
        // A system-memory heap competes with the application for address
        // space (see Device::initialize): once a growth fails, the limit
        // stays below it, so cuMemGetInfo no longer offers that memory.
        if (s.device.caps().heap_system_bytes && start + size - 1 < s.heap_limit) {
            s.heap_limit = start + size - 1;
            s.log.write("heap limit lowered to %lluKiB (largest free address space %lluMiB)",
                        static_cast<unsigned long long>(s.heap_limit >> 10),
                        static_cast<unsigned long long>(vk::largest_free_address_space() >> 20));
        }
        return failure(s, "heap", error, CUDA_ERROR_OUT_OF_MEMORY);
    }
    if (s.device.heap_size() != heap_before)
        s.log.write("heap grow %lluKiB -> %lluKiB type=%u largest_free=%lluMiB",
                    static_cast<unsigned long long>(heap_before >> 10),
                    static_cast<unsigned long long>(s.device.heap_size() >> 10), s.device.heap_memory_type(),
                    static_cast<unsigned long long>(vk::largest_free_address_space() >> 20));
    const std::uint32_t gap_start = s.heap_end;
    s.heap_end = static_cast<std::uint32_t>(start + size);
    if (start > gap_start) add_free(s, gap_start, static_cast<std::uint32_t>(start - gap_start));
    address = static_cast<std::uint32_t>(start);
    s.used[address] = static_cast<std::uint32_t>(size);
    return CUDA_SUCCESS;
}

bool release(State &s, std::uint64_t address)
{
    if (address > 0xFFFFFFFFu) return false;
    const auto found = s.used.find(static_cast<std::uint32_t>(address));
    if (found == s.used.end()) return false;
    const std::uint32_t start = found->first, size = found->second;
    s.used.erase(found);
    add_free(s, start, size);
    return true;
}

// The allocation containing [address, address + bytes), if any.
bool valid_range(const State &s, std::uint64_t address, std::size_t bytes)
{
    if (address > 0xFFFFFFFFu) return false;
    auto it = s.used.upper_bound(static_cast<std::uint32_t>(address));
    if (it == s.used.begin()) return false;
    --it;
    const std::uint64_t end = std::uint64_t(it->first) + it->second;
    return address <= end && bytes <= end - address;
}

const HostRegion *pinned(const State &s, const void *pointer, std::size_t bytes)
{
    char *p = static_cast<char *>(const_cast<void *>(pointer));
    auto it = s.host.upper_bound(p);
    if (it == s.host.begin()) return nullptr;
    --it;
    const HostRegion &region = it->second;
    if (p >= region.pointer && p + bytes <= region.pointer + region.size) return &region;
    return nullptr;
}

// ---- modules --------------------------------------------------------------
CUresult load_ptx(State &s, const std::string &text, CUmodule *output)
{
    auto module = std::make_unique<Module>();
    try {
        module->ast = ptx::parse(text);
    } catch (const std::exception &e) {
        s.log.write("module parse failed: %s", e.what());
        return CUDA_ERROR_INVALID_IMAGE;
    }
    if (module->ast.address_size != kPointerBits) {
        s.log.write("module rejected: .address_size %d", module->ast.address_size);
        return CUDA_ERROR_INVALID_IMAGE;
    }
    module->ptx_hash = fnv1a(text);
    std::string error;
    // A load that fails partway gives back what it already took.
    auto abandon = [&](CUresult r) {
        for (auto &g : module->globals) release(s, g.second.first);
        for (auto &t : module->texrefs) s.texrefs.erase(t.second.get());
        return r;
    };
    for (const auto &v : module->ast.vars) {
        if (v.space == ptx::Space::tex) {
            auto ref = std::make_unique<TexRef>();
            ref->module = module.get();
            ref->name = v.name;
            s.texrefs.insert(ref.get());
            module->texrefs[v.name] = std::move(ref);
            continue;
        }
        if (v.space == ptx::Space::surf) {
            auto ref = std::make_unique<SurfRef>();
            ref->module = module.get();
            ref->name = v.name;
            module->surfrefs[v.name] = std::move(ref);
            continue;
        }
        if (v.space != ptx::Space::global && v.space != ptx::Space::constant) continue;
        if (v.external) continue;
        const std::uint64_t size = v.size_bytes();
        if (size == 0) continue;
        std::uint32_t address = 0;
        const CUresult r = allocate(s, static_cast<std::size_t>(size), std::max<std::uint32_t>(v.align, 16), address);
        if (r != CUDA_SUCCESS) return abandon(r);
        module->globals[v.name] = {address, static_cast<std::uint32_t>(size)};
        std::vector<std::uint8_t> init(static_cast<std::size_t>(size), 0);
        std::memcpy(init.data(), v.init.data(), std::min(init.size(), v.init.size()));
        if (!s.device.upload(address, init.data(), init.size(), error))
            return abandon(failure(s, "module global", error));
    }
    std::size_t entries = 0;
    for (const auto &f : module->ast.functions) entries += f.is_entry;
    s.log.write("module load hash=%016llx bytes=%u entries=%u globals=%u texrefs=%u",
                static_cast<unsigned long long>(module->ptx_hash), static_cast<unsigned>(text.size()),
                static_cast<unsigned>(entries), static_cast<unsigned>(module->globals.size()),
                static_cast<unsigned>(module->texrefs.size()));
    module->context = current_context();
    *output = reinterpret_cast<CUmodule>(module.get());
    s.live_modules.insert(module.get());
    s.modules.push_back(std::move(module));
    return CUDA_SUCCESS;
}

// Releases a module's globals and its parsed PTX. The Module, Function and
// TexRef objects stay allocated (small) because the application may still
// hold their handles, which must remain safely invalid. Compiled kernels
// live on in State::kernels, keyed by PTX content, for re-registration.
void unload_module(State &s, Module *m)
{
    for (auto &g : m->globals) release(s, g.second.first);
    m->globals.clear();
    for (auto &f : m->functions) s.functions.erase(f.second.get());
    for (auto &t : m->texrefs) s.texrefs.erase(t.second.get());
    s.live_modules.erase(m);
    m->ast = ptx::Module{};
    s.log.write("module unload hash=%016llx", static_cast<unsigned long long>(m->ptx_hash));
}

CUresult load_fatbin(State &s, const void *container, CUmodule *output)
{
    try {
        const std::size_t size = fatbin::container_size(container);
        if (size == 0) return CUDA_ERROR_INVALID_IMAGE;
        const auto payloads = fatbin::extract_ptx(container, size);
        if (payloads.empty()) {
            s.log.write("fatbin has no PTX (cubin-only modules are unsupported)");
            return CUDA_ERROR_NO_BINARY_FOR_GPU;
        }
        // Prefer the PTX built for the highest virtual architecture.
        const auto best = std::max_element(payloads.begin(), payloads.end(),
            [](const fatbin::PtxPayload &a, const fatbin::PtxPayload &b) { return a.sm_version < b.sm_version; });
        return load_ptx(s, best->text, output);
    } catch (const std::exception &e) {
        // Name the binary that registered it and dump its header, so new
        // container formats can be identified from a user's log.
        char owner[MAX_PATH] = "?";
        HMODULE module = nullptr;
        if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               static_cast<const char *>(container), &module))
            GetModuleFileNameA(module, owner, MAX_PATH);
        char header[3 * 32 + 1] = "";
        const auto *bytes = static_cast<const unsigned char *>(container);
        for (int i = 0; i < 32; ++i) std::snprintf(header + 3 * i, 4, "%02x ", bytes[i]);
        s.log.write("fatbin decode failed: %s (from %s, header %s)", e.what(), owner, header);
        return CUDA_ERROR_INVALID_IMAGE;
    }
}

CUresult load_image(State &s, const void *image, CUmodule *output)
{
    std::uint32_t magic = 0;
    std::memcpy(&magic, image, 4);
    if (magic == kWrapperMagic) {
        const auto *wrapper = static_cast<const PxvkFatbinWrapper *>(image);
        return load_fatbin(s, wrapper->data, output);
    }
    if (magic == kFatbinMagic) return load_fatbin(s, image, output);
    if (magic == 0x464c457fu) return CUDA_ERROR_NO_BINARY_FOR_GPU; // ELF cubin
    return load_ptx(s, static_cast<const char *>(image), output);
}

Module *module_of(State &s, CUmodule handle)
{
    Module *m = reinterpret_cast<Module *>(handle);
    return s.live_modules.count(m) ? m : nullptr;
}

Function *function_of(State &s, CUfunction handle)
{
    Function *f = reinterpret_cast<Function *>(handle);
    return s.functions.count(f) && s.live_modules.count(f->module) ? f : nullptr;
}

TexRef *texref_of(State &s, CUtexref handle)
{
    TexRef *t = reinterpret_cast<TexRef *>(handle);
    return s.texrefs.count(t) ? t : nullptr;
}

void dump_spirv(State &s, const Function &f, int variant, const std::vector<std::uint32_t> &words)
{
    if (s.dump_directory.empty()) return;
    char name[64];
    std::snprintf(name, sizeof(name), "%016llx_%08llx_%d.spv", static_cast<unsigned long long>(f.module->ptx_hash),
                  static_cast<unsigned long long>(fnv1a(f.name) & 0xffffffffu), variant);
    if (FILE *out = std::fopen((s.dump_directory + "\\" + name).c_str(), "wb")) {
        std::fwrite(words.data(), 4, words.size(), out);
        std::fclose(out);
    }
}

CompiledVariant *variant(State &s, Function &f, int which)
{
    CompiledVariant *&slot = f.variants[which];
    if (!slot) {
        char key_prefix[32];
        std::snprintf(key_prefix, sizeof(key_prefix), "%016llx:%d:", static_cast<unsigned long long>(f.module->ptx_hash),
                      which);
        auto &entry = s.kernels[key_prefix + f.name];
        if (!entry) {
            entry = std::make_unique<CompiledVariant>();
            const DWORD start = GetTickCount();
            try {
                ptx::CompileOptions options = s.options;
                options.shared_in_storage = which == 1;
                entry->kernel = ptx::compile_kernel(f.module->ast, f.name, options);
                dump_spirv(s, f, which, entry->kernel.spirv);
                entry->shader = s.device.create_shader(entry->kernel.spirv, entry->kernel.info.launch_block_bytes,
                                                       entry->kernel.info.warp_synchronous, which == 1, entry->error);
            } catch (const std::exception &e) {
                entry->error = e.what();
            }
            s.log.write("compile %s variant=%d words=%u time=%lums%s%s%s", f.name.c_str(), which,
                        static_cast<unsigned>(entry->kernel.spirv.size()), GetTickCount() - start,
                        entry->kernel.info.warp_emulated ? " warp_emulated" : "",
                        entry->error.empty() ? "" : " error=", entry->error.c_str());
        }
        slot = entry.get();
    }
    return slot->shader ? slot : nullptr;
}

void log_stats(State &s)
{
    const DWORD now = GetTickCount();
    if (s.last_stats == 0) s.last_stats = now;
    if (now - s.last_stats < 5000 && !(s.profile && s.launches - s.last_stats_launches >= 500)) return;
    s.last_stats_launches = s.launches;
    const auto &st = s.device.stats();
    s.log.write("stats launches=%llu syncs=%llu submits=%llu pipelines=%llu up=%lluKiB down=%lluKiB "
                "wait=%.1fms pipeline_create=%.1fms d3d11=%llu/%lluKiB",
                static_cast<unsigned long long>(s.launches), static_cast<unsigned long long>(s.syncs),
                static_cast<unsigned long long>(st.submits), static_cast<unsigned long long>(st.pipelines),
                static_cast<unsigned long long>(st.upload_bytes >> 10),
                static_cast<unsigned long long>(st.download_bytes >> 10), st.wait_ms, st.pipeline_ms,
                static_cast<unsigned long long>(s.d3d_uploads), static_cast<unsigned long long>(s.d3d_upload_bytes >> 10));
    if (s.profile) {
        for (const auto &k : s.device.take_profile())
            s.log.write("profile %-60.60s count=%llu total=%.2fms avg=%.4fms", k.first.c_str(),
                        static_cast<unsigned long long>(k.second.count), k.second.total_ms,
                        k.second.total_ms / double(k.second.count));
    }
    s.last_stats = now;
}

// ---- launch capture ---------------------------------------------------------------
// Same format as tools/nvcuda-trace/src/capture.c, so pxvk and native runs of
// the same frames can be compared. Launches are selected as the tracer does:
// PXVK_CAPTURE_KERNEL (name substrings separated by '|') takes the first
// PXVK_CAPTURE_COUNT (default 4) launches of each matching kernel, only
// inside the PXVK_CAPTURE_LAUNCHES ordinal ranges when those are also set;
// PXVK_CAPTURE_LAUNCHES alone selects by ordinal. Otherwise
// PXVK_CAPTURE_FRAMES selects frames as published by the harness
// (PXVK_FRAME). All need PXVK_CAPTURE_DIR.

// Whether `ordinal` is in a list of ranges such as "100-120,500".
bool in_ranges(const std::string &spec, unsigned ordinal)
{
    std::size_t start = 0;
    while (start < spec.size()) {
        std::size_t end = spec.find(',', start);
        if (end == std::string::npos) end = spec.size();
        const std::string item = spec.substr(start, end - start);
        const std::size_t dash = item.find('-');
        char *rest = nullptr;
        const unsigned long first = std::strtoul(item.c_str(), &rest, 10);
        const unsigned long last =
            dash == std::string::npos ? first : std::strtoul(item.c_str() + dash + 1, &rest, 10);
        if (!item.empty() && ordinal >= first && ordinal <= last) return true;
        start = end + 1;
    }
    return false;
}

// Whether `name` contains one of the '|'-separated substrings of `filter`.
bool name_matches(const std::string &filter, const std::string &name)
{
    std::size_t start = 0;
    while (start <= filter.size()) {
        std::size_t end = filter.find('|', start);
        if (end == std::string::npos) end = filter.size();
        if (end > start && name.find(filter.substr(start, end - start)) != std::string::npos) return true;
        start = end + 1;
    }
    return false;
}

bool capture_selected(State &s, const std::string &kernel, unsigned ordinal)
{
    (void)s;
    static const std::string directory = env("PXVK_CAPTURE_DIR");
    if (directory.empty()) return false;
    static const std::string kernels = env("PXVK_CAPTURE_KERNEL");
    static const std::string launches = env("PXVK_CAPTURE_LAUNCHES");
    static const std::string frames = env("PXVK_CAPTURE_FRAMES");
    bool selected = false;
    if (!kernels.empty()) {
        static const unsigned limit = [] {
            const std::string count = env("PXVK_CAPTURE_COUNT");
            return count.empty() ? 4u : static_cast<unsigned>(std::strtoul(count.c_str(), nullptr, 10));
        }();
        static std::map<std::string, unsigned> taken;
        if ((launches.empty() || in_ranges(launches, ordinal)) && name_matches(kernels, kernel) &&
            taken[kernel] < limit) {
            ++taken[kernel];
            selected = true;
        }
    } else if (!launches.empty()) {
        selected = in_ranges(launches, ordinal);
    } else if (!frames.empty()) {
        const std::string frame = env("PXVK_FRAME");
        selected = !frame.empty() && in_ranges(frames, static_cast<unsigned>(std::strtoul(frame.c_str(), nullptr, 10)));
    }
    if (selected) {
        static const bool directory_ready = (make_directories(directory), true);
        (void)directory_ready;
    }
    return selected;
}

void capture_snapshot(State &s, unsigned ordinal, const char *suffix)
{
    char path[1200];
    std::snprintf(path, sizeof(path), "%s\\capture_%06u.%s", env("PXVK_CAPTURE_DIR").c_str(), ordinal, suffix);
    FILE *file = std::fopen(path, "wb");
    if (!file) return;
    std::string error;
    std::vector<std::uint8_t> buffer;
    for (const auto &u : s.used) {
        buffer.resize(u.second);
        if (!s.device.download(buffer.data(), u.first, u.second, error)) break;
        for (std::uint32_t page = 0; page < u.second; page += 4096) {
            const std::uint32_t length = std::min<std::uint32_t>(4096, u.second - page);
            bool nonzero = false;
            for (std::uint32_t i = 0; i < length && !nonzero; ++i) nonzero = buffer[page + i] != 0;
            if (!nonzero) continue;
            const std::uintptr_t header[2] = {u.first + page, length};
            std::fwrite(header, sizeof(header), 1, file);
            std::fwrite(buffer.data() + page, 1, length, file);
        }
    }
    std::fclose(file);
}

unsigned capture_begin(State &s, const Function &f, const std::uint32_t grid[3], const std::uint32_t block[3],
                       unsigned shared, const std::uint8_t *params, std::size_t param_bytes)
{
    static unsigned ordinal = 0;
    ++ordinal;
    if (!capture_selected(s, f.name, ordinal)) return 0;
    char path[1200];
    std::snprintf(path, sizeof(path), "%s\\capture_%06u.txt", env("PXVK_CAPTURE_DIR").c_str(), ordinal);
    if (FILE *meta = std::fopen(path, "w")) {
        // Addresses have as many digits as the tracer gives them.
        const int digits = kPointerBits / 4;
        if (kPointerBits == 64) std::fprintf(meta, "pointer_bits 64\n");
        std::fprintf(meta, "kernel %s\nframe %s\nlaunch %u\nfatbin 0\n", f.name.c_str(), env("PXVK_FRAME").c_str(),
                     ordinal);
        std::fprintf(meta, "grid %u %u %u\nblock %u %u %u\nshared %u\nparams ", grid[0], grid[1], grid[2], block[0],
                     block[1], block[2], shared);
        for (std::size_t i = 0; i < param_bytes; ++i) std::fprintf(meta, "%02x", params[i]);
        std::fprintf(meta, "\n");
        for (const auto &g : f.module->globals)
            std::fprintf(meta, "global %s %0*x %u\n", g.first.c_str(), digits, g.second.first, g.second.second);
        for (const Array *a : s.arrays)
            std::fprintf(meta, "array %0*x %u %u %u %d %u\n", digits, a->address, static_cast<unsigned>(a->desc.width),
                         static_cast<unsigned>(a->desc.height), static_cast<unsigned>(a->desc.depth), a->desc.format,
                         a->desc.channels);
        for (const auto &t : f.module->texrefs) {
            const TexRef &ref = *t.second;
            const Array *a = ref.array;
            std::fprintf(meta, "texref %s %0*x %u %d %d\n", t.first.c_str(), digits, a ? a->address : ref.address,
                         a ? static_cast<unsigned>(a->bytes()) : ref.bytes, a ? a->desc.format : ref.format,
                         a ? static_cast<int>(a->desc.channels) : ref.components);
        }
        for (const auto &t : s.texobjects)
            std::fprintf(meta, "texobj %016llx %0*x %u %d %d\n", static_cast<unsigned long long>(t.first), digits,
                         t.second.address, t.second.bytes, t.second.format, t.second.components);
        for (const auto &t : s.surfobjects)
            std::fprintf(meta, "surfobj %016llx %0*x\n", static_cast<unsigned long long>(t.first), digits, t.second.address);
        for (const auto &u : s.used) std::fprintf(meta, "allocation %0*x %u\n", digits, u.first, u.second);
        std::fclose(meta);
    }
    capture_snapshot(s, ordinal, "before");
    return ordinal;
}

// ---- copies ---------------------------------------------------------------------
CUresult copy_htod(State &s, CUdeviceptr dst, const void *src, std::size_t bytes, bool async)
{
    if (bytes == 0) return CUDA_SUCCESS;
    if (src == nullptr || !valid_range(s, dst, bytes)) return CUDA_ERROR_INVALID_VALUE;
    API_LOG("%s dst=%08llx bytes=%u", async ? "htod_async" : "htod", log_address(dst), static_cast<unsigned>(bytes));
    // The source is captured now even for async copies from pinned memory.
    // Real hardware starts such DMA almost immediately, and PhysX reuses its
    // pinned staging ring relying on that; deferring the read to the next
    // batch submission would copy data written after the call.
    (void)async;
    std::string error;
    // Stream order: an earlier async DtoH into this pinned memory must land
    // before its bytes are read here.
    if (s.pending_host_copies && pinned(s, src, bytes)) {
        if (!s.device.synchronize(error)) return failure(s, "sync", error);
        s.pending_host_copies = false;
    }
    if (!s.device.upload(dst, src, bytes, error)) return failure(s, "memcpy HtoD", error);
    return s.sync_everything && !s.device.synchronize(error) ? failure(s, "sync", error) : CUDA_SUCCESS;
}

CUresult copy_dtoh(State &s, void *dst, CUdeviceptr src, std::size_t bytes, bool async)
{
    if (bytes == 0) return CUDA_SUCCESS;
    if (dst == nullptr || !valid_range(s, src, bytes)) return CUDA_ERROR_INVALID_VALUE;
    API_LOG("%s src=%08llx bytes=%u", async ? "dtoh_async" : "dtoh", log_address(src), static_cast<unsigned>(bytes));
    std::string error;
    const HostRegion *region = async ? pinned(s, dst, bytes) : nullptr;
    const bool ok = region
        ? s.device.copy_to_host(region->buffer, static_cast<char *>(dst) - region->pointer, src, bytes, error)
        : s.device.download(dst, src, bytes, error);
    if (!ok) return failure(s, "memcpy DtoH", error);
    if (region) s.pending_host_copies = true;
    return s.sync_everything && !s.device.synchronize(error) ? failure(s, "sync", error) : CUDA_SUCCESS;
}

CUresult copy_dtod(State &s, CUdeviceptr dst, CUdeviceptr src, std::size_t bytes)
{
    if (bytes == 0) return CUDA_SUCCESS;
    if (!valid_range(s, dst, bytes) || !valid_range(s, src, bytes)) return CUDA_ERROR_INVALID_VALUE;
    std::string error;
    if (!s.device.copy(dst, src, bytes, error)) return failure(s, "memcpy DtoD", error);
    return s.sync_everything && !s.device.synchronize(error) ? failure(s, "sync", error) : CUDA_SUCCESS;
}

void save_pipeline_cache(State &s)
{
    // Save shortly after new pipelines appear, not on every one: PhysX
    // creates several in a burst at scene start.
    const std::uint64_t pipelines = s.device.stats().pipelines;
    if (s.pipeline_cache_path.empty() || pipelines == s.saved_pipelines) return;
    const DWORD now = GetTickCount();
    if (s.pipelines_changed_at == 0) s.pipelines_changed_at = now;
    if (now - s.pipelines_changed_at < 1000) return;
    // A failed save (read-only directory, file held open) is retried only
    // once more pipelines appear, not every second.
    if (!s.device.save_pipeline_cache(s.pipeline_cache_path))
        s.log.write("pipeline cache save failed: %s", s.pipeline_cache_path.c_str());
    s.saved_pipelines = pipelines;
    s.pipelines_changed_at = 0;
}

CUresult synchronize(State &s)
{
    API_LOG("sync");
    ++s.syncs;
    save_pipeline_cache(s);
    std::string error;
    log_stats(s);
    if (!s.device.synchronize(error)) return failure(s, "synchronize", error);
    s.pending_host_copies = false;
    return CUDA_SUCCESS;
}

// ---- private export tables ----------------------------------------------------------
bool guid_equal(const CUuuid *id, const unsigned char (&bytes)[16])
{
    return id != nullptr && std::memcmp(id->bytes, bytes, 16) == 0;
}

constexpr unsigned char kCudartGuid[16] = {0x6b, 0xd5, 0xfb, 0x6c, 0x5b, 0xf4, 0xe7, 0x4a,
                                           0x89, 0x87, 0xd9, 0x39, 0x12, 0xfd, 0x9d, 0xf9};
constexpr unsigned char kToolsRuntimeGuid[16] = {0xa0, 0x94, 0x79, 0x8c, 0x2e, 0x74, 0x2e, 0x74,
                                                 0x93, 0xf2, 0x08, 0x00, 0x20, 0x0c, 0x0a, 0x66};
constexpr unsigned char kToolsTlsGuid[16] = {0x42, 0xd8, 0x5a, 0x81, 0x23, 0xf6, 0xcb, 0x47,
                                             0x82, 0x98, 0xf6, 0xe7, 0x8a, 0x3a, 0xec, 0xdc};
constexpr unsigned char kClsGuid[16] = {0xc6, 0x93, 0x33, 0x6e, 0x11, 0x21, 0xdf, 0x11,
                                        0xa8, 0xc3, 0x68, 0xf3, 0x55, 0xd8, 0x95, 0x93};
constexpr unsigned char kContextBypassGuid[16] = {0x0c, 0xa5, 0x0b, 0x8c, 0x10, 0x04, 0x92, 0x9a,
                                                  0x89, 0xa7, 0xd0, 0xdf, 0x10, 0xe7, 0x72, 0x86};
constexpr unsigned char kHeapGuid[16] = {0x19, 0x5b, 0xcb, 0xf4, 0xd6, 0x7d, 0x02, 0x4a,
                                         0xac, 0xc5, 0x1d, 0x29, 0xce, 0xa6, 0x31, 0xae};

CUresult PXVK_CUDAAPI dark_get_module(CUmodule *module, const PxvkFatbinWrapper *wrapper);
CUresult PXVK_CUDAAPI dark_cudart_context(CUcontext *context, CUdevice device);
CUresult PXVK_CUDAAPI dark_primary_parameters(CUdevice device, const size_t *parameters);
CUresult PXVK_CUDAAPI dark_primary_flags(CUdevice device, unsigned int flags);
CUresult PXVK_CUDAAPI dark_primary_reset(CUdevice device);
void PXVK_CUDAAPI dark_unknown_buffer1(void **pointer, size_t *size);
void PXVK_CUDAAPI dark_unknown_buffer2(void **pointer, size_t *size);
CUresult PXVK_CUDAAPI dark_cls_put(CUcontext context, void *key, void *value, ContextDestructor destructor);
CUresult PXVK_CUDAAPI dark_cls_delete(CUcontext context, void *key);
CUresult PXVK_CUDAAPI dark_cls_get(void **output, CUcontext context, void *key);
CUresult PXVK_CUDAAPI dark_context_create(CUcontext *context, unsigned int flags, CUdevice device);
CUresult PXVK_CUDAAPI dark_heap_alloc(const void **output, size_t first, size_t second);
CUresult PXVK_CUDAAPI dark_heap_free(const void *opaque, size_t *second);

const void *const *cudart_table()
{
    static void *table[13] = {reinterpret_cast<void *>(13 * sizeof(void *)),
                              reinterpret_cast<void *>(&dark_get_module),
                              reinterpret_cast<void *>(&dark_cudart_context),
                              reinterpret_cast<void *>(&dark_primary_parameters),
                              reinterpret_cast<void *>(&dark_primary_flags),
                              reinterpret_cast<void *>(&dark_primary_reset)};
    return table;
}
const void *const *tools_runtime_table()
{
    static void *table[7] = {reinterpret_cast<void *>(7 * sizeof(void *)), nullptr,
                             reinterpret_cast<void *>(&dark_unknown_buffer1), nullptr, nullptr, nullptr,
                             reinterpret_cast<void *>(&dark_unknown_buffer2)};
    return table;
}
const void *const *tools_tls_table()
{
    static void *table[4] = {reinterpret_cast<void *>(4 * sizeof(void *))};
    return table;
}
const void *const *cls_table()
{
    static void *table[4] = {reinterpret_cast<void *>(&dark_cls_put), reinterpret_cast<void *>(&dark_cls_delete),
                             reinterpret_cast<void *>(&dark_cls_get), nullptr};
    return table;
}
const void *const *context_bypass_table()
{
    static void *table[2] = {reinterpret_cast<void *>(2 * sizeof(void *)),
                             reinterpret_cast<void *>(&dark_context_create)};
    return table;
}
const void *const *heap_table()
{
    static void *table[3] = {reinterpret_cast<void *>(3 * sizeof(void *)),
                             reinterpret_cast<void *>(&dark_heap_alloc), reinterpret_cast<void *>(&dark_heap_free)};
    return table;
}

CUcontext new_context(State &s, unsigned flags, const char *kind)
{
    Context *context = new Context;
    context->flags = flags;
    s.contexts.insert(context);
    s.log.write("context create %p flags=%u%s", static_cast<void *>(context), flags, kind);
    return reinterpret_cast<CUcontext>(context);
}

CUresult create_context(State &s, CUcontext *output, unsigned flags, CUdevice device)
{
    if (output == nullptr || device != 0) return CUDA_ERROR_INVALID_VALUE;
    *output = new_context(s, flags, "");
    set_current_context(*output);
    return CUDA_SUCCESS;
}

Context *context_of(State &s, CUcontext handle)
{
    Context *c = reinterpret_cast<Context *>(handle);
    return s.contexts.count(c) ? c : nullptr;
}

#define LOCK State &s = state(); std::lock_guard<std::recursive_mutex> lock(s.mutex)
#define REQUIRE do { const CUresult r_ = require(s); if (r_ != CUDA_SUCCESS) return r_; } while (0)

} // namespace

// ============================================================================
// Initialization and device queries
// ============================================================================

PXVK_EXPORT CUresult PXVK_CUDAAPI cuInit(unsigned int flags)
{
    if (flags != 0) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    return initialize(s);
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuDriverGetVersion(int *version)
{
    if (!version) return CUDA_ERROR_INVALID_VALUE;
    *version = 6050; // the driver API level of the classic CUDART that PhysX ships
    return CUDA_SUCCESS;
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuDeviceGetCount(int *count)
{
    if (!count) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    REQUIRE;
    *count = 1;
    return CUDA_SUCCESS;
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuDeviceGet(CUdevice *device, int ordinal)
{
    if (!device || ordinal != 0) return CUDA_ERROR_INVALID_DEVICE;
    LOCK;
    REQUIRE;
    *device = 0;
    return CUDA_SUCCESS;
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuDeviceGetName(char *name, int length, CUdevice device)
{
    if (!name || length <= 0 || device != 0) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    REQUIRE;
    const std::string text = "pxvk (" + s.device.caps().name + ")";
    std::strncpy(name, text.c_str(), static_cast<std::size_t>(length));
    name[length - 1] = '\0';
    return CUDA_SUCCESS;
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuDeviceTotalMem_v2(size_t *bytes, CUdevice device)
{
    if (!bytes || device != 0) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    REQUIRE;
    *bytes = static_cast<size_t>(total_memory(s));
    return CUDA_SUCCESS;
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuDeviceTotalMem(size_t *bytes, CUdevice device) { return cuDeviceTotalMem_v2(bytes, device); }

PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemGetInfo_v2(size_t *free_bytes, size_t *total_bytes)
{
    LOCK;
    REQUIRE;
    std::uint64_t in_use = 0;
    for (const auto &u : s.used) in_use += u.second;
    if (total_bytes) *total_bytes = static_cast<size_t>(total_memory(s));
    if (free_bytes) *free_bytes = static_cast<size_t>(std::min<std::uint64_t>(s.heap_limit - in_use, 0xFFFFFFFFu));
    return CUDA_SUCCESS;
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemGetInfo(size_t *f, size_t *t) { return cuMemGetInfo_v2(f, t); }

PXVK_EXPORT CUresult PXVK_CUDAAPI cuDeviceComputeCapability(int *major, int *minor, CUdevice device)
{
    if (!major || !minor || device != 0) return CUDA_ERROR_INVALID_VALUE;
    *major = 5;
    *minor = 2;
    return CUDA_SUCCESS;
}

// The virtual device is an sm_52 GPU. Attribute values mirror what a real
// NVIDIA driver reports (CUDART validates e.g. texture bindings against the
// texture limits, so unmodelled attributes must not read as zero), adjusted
// to an sm_52 persona and clamped to what the Vulkan device can run.
const int kPersona[91] = {0, 1024, 1024, 1024, 64, 2147483647, 65535, 65535, 49152, 65536, 32, 2147483647, 65536, 1500000, 512, 1, 16, 1, 0, 1, 0, 131072, 131072, 65536, 16384, 16384, 16384, 32768, 32768, 2048, 512, 1, 0, 1, 0, 0, 3500000, 256, 2097152, 2048, 1, 0, 32768, 2048, 1, 32768, 32768, 8192, 8192, 32768, 0, 32, 32768, 32768, 2046, 32768, 131072, 65536, 16384, 16384, 16384, 32768, 2048, 32768, 32768, 2048, 32768, 32768, 2046, 268435456, 131072, 65000, 2097120, 32768, 32768, 5, 2, 32768, 1, 1, 1, 98304, 65536, 0, 0, 0, 0, 64, 0, 0, 1};

PXVK_EXPORT CUresult PXVK_CUDAAPI cuDeviceGetAttribute(int *output, CUdevice_attribute attribute, CUdevice device)
{
    if (!output || device != 0) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    REQUIRE;
    const auto &caps = s.device.caps();
    if (attribute == CU_DEVICE_ATTRIBUTE_NVAPI_GPU_ID) {
        *output = 1; // the id pxvk-nvapi.dll gives its GPU
        return CUDA_SUCCESS;
    }
    if (attribute <= 0 || attribute > 90) {
        *output = 0;
        return CUDA_ERROR_INVALID_VALUE;
    }
    int value = kPersona[attribute];
    switch (attribute) {
    case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK:
        value = static_cast<int>(std::min<std::uint32_t>(1024, caps.max_workgroup_invocations));
        break;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X:
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y:
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z:
        value = static_cast<int>(std::min<std::uint32_t>(
            static_cast<std::uint32_t>(value), caps.max_workgroup_size[attribute - CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X]));
        break;
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X:
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y:
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z:
        value = static_cast<int>(std::min<std::uint32_t>(
            static_cast<std::uint32_t>(value), caps.max_workgroup_count[attribute - CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X]));
        break;
    case CU_DEVICE_ATTRIBUTE_INTEGRATED: value = caps.discrete ? 0 : 1; break;
    // The real SM count where Vulkan reports it (NVIDIA): APEX 1.3 sizes the
    // grids of its grid-stride kernels by it, as native CUDA does.
    case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT:
        if (caps.multiprocessor_count != 0) value = static_cast<int>(caps.multiprocessor_count);
        break;
    // pxvk cannot map host memory into the heap. PhysX 3 GPU (APEX 1.3 in
    // Batman: Arkham Origins) then copies with cuMemcpy*Async instead of its
    // MemCopyBatchedAsync kernel writing mapped pinned memory.
    case CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY: value = 0; break;
    default: break;
    }
    *output = value;
    return CUDA_SUCCESS;
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuDeviceGetProperties(CUdevprop *p, CUdevice device)
{
    if (!p || device != 0) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    REQUIRE;
    std::memset(p, 0, sizeof(*p));
    cuDeviceGetAttribute(&p->maxThreadsPerBlock, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, 0);
    cuDeviceGetAttribute(&p->maxThreadsDim[0], CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X, 0);
    cuDeviceGetAttribute(&p->maxThreadsDim[1], CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y, 0);
    cuDeviceGetAttribute(&p->maxThreadsDim[2], CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z, 0);
    cuDeviceGetAttribute(&p->maxGridSize[0], CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, 0);
    cuDeviceGetAttribute(&p->maxGridSize[1], CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y, 0);
    cuDeviceGetAttribute(&p->maxGridSize[2], CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z, 0);
    p->sharedMemPerBlock = 49152;
    p->totalConstantMemory = 65536;
    p->SIMDWidth = 32;
    p->memPitch = 0x7fffffff;
    p->regsPerBlock = 65536;
    p->clockRate = 1500000;
    p->textureAlign = 512;
    return CUDA_SUCCESS;
}

// The CUDA device that can share resources with a Direct3D 11 adapter. PhysX 3
// creates its context on it when the game asks for Direct3D 11 interop, and
// gives up on GPU PhysX without one. pxvk's only device is the answer for any
// adapter, whichever GPU it runs on.
PXVK_EXPORT CUresult PXVK_CUDAAPI cuD3D11GetDevice(CUdevice *device, void *adapter)
{
    if (!device || !adapter) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    REQUIRE;
    *device = 0;
    return CUDA_SUCCESS;
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuDeviceCanAccessPeer(int *can, CUdevice, CUdevice)
{
    if (!can) return CUDA_ERROR_INVALID_VALUE;
    *can = 0;
    return CUDA_SUCCESS;
}

// ============================================================================
// Contexts
// ============================================================================

PXVK_EXPORT CUresult PXVK_CUDAAPI cuCtxCreate_v2(CUcontext *context, unsigned int flags, CUdevice device)
{
    LOCK;
    REQUIRE;
    return create_context(s, context, flags, device);
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuCtxCreate(CUcontext *c, unsigned int f, CUdevice d) { return cuCtxCreate_v2(c, f, d); }

PXVK_EXPORT CUresult PXVK_CUDAAPI cuCtxSetCurrent(CUcontext context)
{
    LOCK;
    if (context && !context_of(s, context)) return CUDA_ERROR_INVALID_CONTEXT;
    set_current_context(context);
    return CUDA_SUCCESS;
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuCtxGetCurrent(CUcontext *context)
{
    if (!context) return CUDA_ERROR_INVALID_VALUE;
    *context = current_context();
    return CUDA_SUCCESS;
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuCtxPushCurrent_v2(CUcontext context)
{
    LOCK;
    if (!context_of(s, context)) return CUDA_ERROR_INVALID_CONTEXT;
    t_context_stack.push_back(context);
    return CUDA_SUCCESS;
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuCtxPushCurrent(CUcontext c) { return cuCtxPushCurrent_v2(c); }

PXVK_EXPORT CUresult PXVK_CUDAAPI cuCtxPopCurrent_v2(CUcontext *context)
{
    if (t_context_stack.empty()) return CUDA_ERROR_INVALID_CONTEXT;
    if (context) *context = t_context_stack.back();
    t_context_stack.pop_back();
    return CUDA_SUCCESS;
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuCtxPopCurrent(CUcontext *c) { return cuCtxPopCurrent_v2(c); }

PXVK_EXPORT CUresult PXVK_CUDAAPI cuCtxGetApiVersion(CUcontext context, unsigned int *version)
{
    if (!version) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    if (!context) context = current_context();
    if (!context_of(s, context)) return CUDA_ERROR_INVALID_CONTEXT;
    *version = 3020;
    return CUDA_SUCCESS;
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuCtxGetDevice(CUdevice *device)
{
    if (!device) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    if (!context_of(s, current_context())) return CUDA_ERROR_INVALID_CONTEXT;
    *device = 0;
    return CUDA_SUCCESS;
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuCtxSynchronize(void)
{
    LOCK;
    REQUIRE;
    return synchronize(s);
}

namespace {

// Unloads a context's modules and takes its context-local storage, whose
// destructors the caller must run (run_destructors) once it has released the
// lock. PhysX relies on the unloading: it never calls cuModuleUnload, it
// destroys the context on every scene change and registers its modules again.
std::map<std::uintptr_t, ClsValue> empty_context(State &s, Context *c)
{
    synchronize(s);
    std::vector<Module *> owned;
    for (Module *m : s.live_modules)
        if (m->context == reinterpret_cast<CUcontext>(c)) owned.push_back(m);
    for (Module *m : owned) unload_module(s, m);
    std::map<std::uintptr_t, ClsValue> storage;
    storage.swap(c->cls);
    return storage;
}

void run_destructors(CUcontext context, const std::map<std::uintptr_t, ClsValue> &storage)
{
    for (const auto &item : storage)
        if (item.second.destructor)
            item.second.destructor(context, reinterpret_cast<void *>(item.first), item.second.value);
}

} // namespace

PXVK_EXPORT CUresult PXVK_CUDAAPI cuCtxDetach(CUcontext context)
{
    State &s = state();
    std::map<std::uintptr_t, ClsValue> storage;
    {
        std::lock_guard<std::recursive_mutex> lock(s.mutex);
        if (!context) context = current_context();
        Context *c = context_of(s, context);
        if (!c) return CUDA_ERROR_INVALID_CONTEXT;
        storage = empty_context(s, c);
        s.contexts.erase(c);
        if (context == s.primary_context) s.primary_context = nullptr;
        delete c;
        for (auto &entry : t_context_stack)
            if (entry == context) entry = nullptr;
        s.log.write("context destroy %p", static_cast<void *>(context));
    }
    run_destructors(context, storage);
    return CUDA_SUCCESS;
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuCtxDestroy_v2(CUcontext c) { return cuCtxDetach(c); }
PXVK_EXPORT CUresult PXVK_CUDAAPI cuCtxDestroy(CUcontext c) { return cuCtxDetach(c); }

PXVK_EXPORT CUresult PXVK_CUDAAPI cuCtxSetCacheConfig(CUfunc_cache) { return CUDA_SUCCESS; }
PXVK_EXPORT CUresult PXVK_CUDAAPI cuCtxGetCacheConfig(CUfunc_cache *config)
{
    if (config) *config = 0;
    return CUDA_SUCCESS;
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuCtxSetSharedMemConfig(CUsharedconfig) { return CUDA_SUCCESS; }
PXVK_EXPORT CUresult PXVK_CUDAAPI cuCtxGetSharedMemConfig(CUsharedconfig *config)
{
    if (config) *config = 1; // 4-byte banks
    return CUDA_SUCCESS;
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuCtxGetLimit(size_t *value, int limit)
{
    if (!value) return CUDA_ERROR_INVALID_VALUE;
    switch (limit) {
    case 0: *value = 1024; return CUDA_SUCCESS;             // stack size
    case 1: *value = 1048576; return CUDA_SUCCESS;          // printf FIFO
    case 2: *value = 8 * 1024 * 1024; return CUDA_SUCCESS;  // malloc heap
    default: return CUDA_ERROR_INVALID_VALUE;
    }
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuCtxSetLimit(int, size_t) { return CUDA_SUCCESS; }
PXVK_EXPORT CUresult PXVK_CUDAAPI cuCtxGetStreamPriorityRange(int *least, int *greatest)
{
    if (least) *least = 0;
    if (greatest) *greatest = 0;
    return CUDA_SUCCESS;
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuGetExportTable(const void **output, const CUuuid *id)
{
    if (!output || !id) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    REQUIRE;
    if (guid_equal(id, kCudartGuid)) *output = cudart_table();
    else if (guid_equal(id, kToolsRuntimeGuid)) *output = tools_runtime_table();
    else if (guid_equal(id, kToolsTlsGuid)) *output = tools_tls_table();
    else if (guid_equal(id, kClsGuid)) *output = cls_table();
    else if (guid_equal(id, kContextBypassGuid)) *output = context_bypass_table();
    else if (guid_equal(id, kHeapGuid)) *output = heap_table();
    else {
        s.log.write("unknown export table %02x%02x%02x%02x...", id->bytes[0], id->bytes[1], id->bytes[2], id->bytes[3]);
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    return CUDA_SUCCESS;
}

// ============================================================================
// Modules
// ============================================================================

PXVK_EXPORT CUresult PXVK_CUDAAPI cuModuleLoadData(CUmodule *module, const void *image)
{
    if (!module || !image) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    REQUIRE;
    return load_image(s, image, module);
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuModuleLoadDataEx(CUmodule *module, const void *image, unsigned int, void *, void **)
{
    return cuModuleLoadData(module, image);
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuModuleLoadFatBinary(CUmodule *module, const void *image)
{
    return cuModuleLoadData(module, image);
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuModuleUnload(CUmodule handle)
{
    LOCK;
    Module *m = module_of(s, handle);
    if (!m) return CUDA_ERROR_INVALID_HANDLE;
    synchronize(s);
    unload_module(s, m);
    return CUDA_SUCCESS;
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuModuleGetFunction(CUfunction *output, CUmodule handle, const char *name)
{
    if (!output || !name) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    Module *m = module_of(s, handle);
    if (!m) return CUDA_ERROR_INVALID_HANDLE;
    auto found = m->functions.find(name);
    if (found == m->functions.end()) {
        const ptx::Function *decl = m->ast.find(name);
        if (!decl || !decl->is_entry || !decl->has_body) return CUDA_ERROR_NOT_FOUND;
        auto f = std::make_unique<Function>();
        f->module = m;
        f->name = name;
        s.functions.insert(f.get());
        found = m->functions.emplace(name, std::move(f)).first;
    }
    *output = reinterpret_cast<CUfunction>(found->second.get());
    return CUDA_SUCCESS;
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuModuleGetGlobal_v2(CUdeviceptr *pointer, size_t *bytes, CUmodule handle, const char *name)
{
    if (!name) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    Module *m = module_of(s, handle);
    if (!m) return CUDA_ERROR_INVALID_HANDLE;
    const auto found = m->globals.find(name);
    if (found == m->globals.end()) return CUDA_ERROR_NOT_FOUND;
    if (pointer) *pointer = found->second.first;
    if (bytes) *bytes = found->second.second;
    return CUDA_SUCCESS;
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuModuleGetGlobal(CUdeviceptr *p, size_t *b, CUmodule m, const char *n)
{
    return cuModuleGetGlobal_v2(p, b, m, n);
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuModuleGetTexRef(CUtexref *output, CUmodule handle, const char *name)
{
    if (!output || !name) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    Module *m = module_of(s, handle);
    if (!m) return CUDA_ERROR_INVALID_HANDLE;
    const auto found = m->texrefs.find(name);
    if (found == m->texrefs.end()) return CUDA_ERROR_NOT_FOUND;
    *output = reinterpret_cast<CUtexref>(found->second.get());
    return CUDA_SUCCESS;
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuModuleGetSurfRef(CUsurfref *output, CUmodule handle, const char *name)
{
    if (!output || !name) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    Module *m = module_of(s, handle);
    if (!m) return CUDA_ERROR_INVALID_HANDLE;
    const auto found = m->surfrefs.find(name);
    if (found == m->surfrefs.end()) return CUDA_ERROR_NOT_FOUND;
    *output = reinterpret_cast<CUsurfref>(found->second.get());
    return CUDA_SUCCESS;
}

// ============================================================================
// Memory
// ============================================================================

PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemAlloc_v2(CUdeviceptr *pointer, size_t bytes)
{
    if (!pointer || bytes == 0) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    REQUIRE;
    std::uint32_t address = 0;
    // Match the NVIDIA driver's alignment: applications sub-allocate inside
    // large blocks and rely on the result meeting the 512-byte texture
    // alignment (CUDART's cudaBindTexture rejects misaligned pointers before
    // calling the driver). Large blocks get 2 MiB alignment like the native
    // large-page allocator.
    const std::uint32_t alignment = bytes >= (2u << 20) ? (2u << 20) : 4096u;
    const CUresult r = allocate(s, bytes, alignment, address);
    if (r != CUDA_SUCCESS) {
        s.log.write("cuMemAlloc failed bytes=%u result=%d", static_cast<unsigned>(bytes), r);
        return r;
    }
    // The NVIDIA driver hands out zeroed memory in practice and PhysX relies
    // on it: SampleParticleFluid frees and reallocates its pool on a scene
    // change and diverged from native while the reused block still held the
    // previous scene's data.
    std::string error;
    if (!s.device.fill(address, 0, bytes, error)) {
        release(s, address);
        return failure(s, "cuMemAlloc clear", error);
    }
    *pointer = address;
    s.log.write("cuMemAlloc address=%08x bytes=%u", address, static_cast<unsigned>(bytes));
    return CUDA_SUCCESS;
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemAlloc(CUdeviceptr *p, size_t b) { return cuMemAlloc_v2(p, b); }

PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemFree_v2(CUdeviceptr pointer)
{
    if (pointer == 0) return CUDA_SUCCESS;
    LOCK;
    // Pending work may still use the memory; the batch keeps executing in
    // order, and reuse is ordered after it, so no synchronization is needed.
    return release(s, pointer) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemFree(CUdeviceptr p) { return cuMemFree_v2(p); }

PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemGetAddressRange_v2(CUdeviceptr *base, size_t *bytes, CUdeviceptr pointer)
{
    LOCK;
    if (!valid_range(s, pointer, 1)) return CUDA_ERROR_NOT_FOUND;
    const auto it = std::prev(s.used.upper_bound(static_cast<std::uint32_t>(pointer)));
    if (base) *base = it->first;
    if (bytes) *bytes = it->second;
    return CUDA_SUCCESS;
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemGetAddressRange(CUdeviceptr *b, size_t *n, CUdeviceptr p)
{
    return cuMemGetAddressRange_v2(b, n, p);
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemHostAlloc(void **pointer, size_t bytes, unsigned int flags)
{
    if (!pointer || bytes == 0) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    REQUIRE;
    void *mapped = nullptr;
    std::string error;
    vk::HostBuffer *buffer = s.device.allocate_host(bytes, &mapped, error);
    if (!buffer) return failure(s, "cuMemHostAlloc", error, CUDA_ERROR_OUT_OF_MEMORY);
    HostRegion region;
    region.buffer = buffer;
    region.pointer = static_cast<char *>(mapped);
    region.size = bytes;
    region.flags = flags;
    s.host[region.pointer] = region;
    *pointer = mapped;
    s.log.write("cuMemHostAlloc pointer=%p bytes=%u flags=%u", mapped, static_cast<unsigned>(bytes), flags);
    return CUDA_SUCCESS;
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemAllocHost_v2(void **p, size_t b) { return cuMemHostAlloc(p, b, 0); }
PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemAllocHost(void **p, size_t b) { return cuMemHostAlloc(p, b, 0); }

PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemFreeHost(void *pointer)
{
    if (!pointer) return CUDA_SUCCESS;
    LOCK;
    const auto found = s.host.find(static_cast<char *>(pointer));
    if (found == s.host.end()) return CUDA_ERROR_INVALID_VALUE;
    s.device.free_host(found->second.buffer);
    s.host.erase(found);
    return CUDA_SUCCESS;
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemHostGetFlags(unsigned int *flags, void *pointer)
{
    if (!flags) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    const HostRegion *region = pinned(s, pointer, 1);
    if (!region) return CUDA_ERROR_INVALID_VALUE;
    *flags = region->flags;
    return CUDA_SUCCESS;
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemcpyHtoD_v2(CUdeviceptr d, const void *src, size_t n) { LOCK; return copy_htod(s, d, src, n, false); }
PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemcpyHtoD(CUdeviceptr d, const void *src, size_t n) { return cuMemcpyHtoD_v2(d, src, n); }
PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemcpyHtoDAsync_v2(CUdeviceptr d, const void *src, size_t n, CUstream) { LOCK; return copy_htod(s, d, src, n, true); }
PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemcpyHtoDAsync(CUdeviceptr d, const void *src, size_t n, CUstream st) { return cuMemcpyHtoDAsync_v2(d, src, n, st); }
PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemcpyDtoH_v2(void *dst, CUdeviceptr src, size_t n) { LOCK; return copy_dtoh(s, dst, src, n, false); }
PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemcpyDtoH(void *dst, CUdeviceptr src, size_t n) { return cuMemcpyDtoH_v2(dst, src, n); }
PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemcpyDtoHAsync_v2(void *dst, CUdeviceptr src, size_t n, CUstream) { LOCK; return copy_dtoh(s, dst, src, n, true); }
PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemcpyDtoHAsync(void *dst, CUdeviceptr src, size_t n, CUstream st) { return cuMemcpyDtoHAsync_v2(dst, src, n, st); }
PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemcpyDtoD_v2(CUdeviceptr d, CUdeviceptr src, size_t n) { LOCK; return copy_dtod(s, d, src, n); }
PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemcpyDtoD(CUdeviceptr d, CUdeviceptr src, size_t n) { return cuMemcpyDtoD_v2(d, src, n); }
PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemcpyDtoDAsync_v2(CUdeviceptr d, CUdeviceptr src, size_t n, CUstream) { LOCK; return copy_dtod(s, d, src, n); }
PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemcpyDtoDAsync(CUdeviceptr d, CUdeviceptr src, size_t n, CUstream st) { return cuMemcpyDtoDAsync_v2(d, src, n, st); }

PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemsetD8_v2(CUdeviceptr destination, unsigned char value, size_t bytes)
{
    LOCK;
    API_LOG("memset dst=%08llx value=%u bytes=%u", log_address(destination), value, static_cast<unsigned>(bytes));
    if (bytes == 0) return CUDA_SUCCESS;
    if (!valid_range(s, destination, bytes)) return CUDA_ERROR_INVALID_VALUE;
    std::string error;
    if (!s.device.fill(destination, value, bytes, error)) return failure(s, "memset", error);
    return s.sync_everything && !s.device.synchronize(error) ? failure(s, "sync", error) : CUDA_SUCCESS;
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemsetD8(CUdeviceptr d, unsigned char v, size_t n) { return cuMemsetD8_v2(d, v, n); }
PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemsetD8Async(CUdeviceptr d, unsigned char v, size_t n, CUstream) { return cuMemsetD8_v2(d, v, n); }

// PhysX 3 GPU and APEX 1.3 bind these (Batman: Arkham Origins).
PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemsetD32_v2(CUdeviceptr destination, unsigned int value, size_t count)
{
    LOCK;
    API_LOG("memset32 dst=%08llx value=%08x count=%u", log_address(destination), value, static_cast<unsigned>(count));
    if (count == 0) return CUDA_SUCCESS;
    if ((destination & 3) != 0 || count > 0x3fffffffu || !valid_range(s, destination, count * 4))
        return CUDA_ERROR_INVALID_VALUE;
    std::string error;
    if (!s.device.fill32(destination, value, count, error)) return failure(s, "memset", error);
    return s.sync_everything && !s.device.synchronize(error) ? failure(s, "sync", error) : CUDA_SUCCESS;
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemsetD32Async(CUdeviceptr d, unsigned int v, size_t n, CUstream) { return cuMemsetD32_v2(d, v, n); }

// ============================================================================
// Arrays
// ============================================================================

Array *array_of(State &s, CUarray handle)
{
    const auto found = s.arrays.find(reinterpret_cast<Array *>(handle));
    return found == s.arrays.end() ? nullptr : *found;
}

bool supported_format(CUarray_format format)
{
    return format == PXVK_FORMAT_UINT32 || format == PXVK_FORMAT_SINT32 || format == PXVK_FORMAT_FLOAT ||
           format == PXVK_FORMAT_HALF;
}

// The handle of a texture or surface object on an array, counted in `objects`.
CUtexObject note_array_object(std::map<CUtexObject, TexObject> &objects, const Array &a)
{
    const CUtexObject handle = a.object();
    TexObject &t = objects[handle];
    t.address = a.address;
    t.bytes = static_cast<std::uint32_t>(a.bytes());
    t.format = a.desc.format;
    t.components = static_cast<int>(a.desc.channels);
    ++t.references;
    return handle;
}

// The contents of a new array are undefined, as natively.
PXVK_EXPORT CUresult PXVK_CUDAAPI cuArray3DCreate_v2(CUarray *array, const PxvkArray3DDesc *desc)
{
    if (!array || !desc || desc->width == 0 || (desc->depth != 0 && desc->height == 0)) return CUDA_ERROR_INVALID_VALUE;
    if (desc->channels != 1 && desc->channels != 2 && desc->channels != 4) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    REQUIRE;
    if (!supported_format(desc->format) || (desc->flags & ~unsigned{PXVK_ARRAY_SURFACE_LDST}) != 0 ||
        desc->width > ptx::kArrayMaxWidth || desc->height > ptx::kArrayMaxHeight || desc->depth > ptx::kArrayMaxDepth) {
        s.log.write("cuArray3DCreate: unsupported %ux%ux%u format 0x%x channels %u flags 0x%x",
                    static_cast<unsigned>(desc->width), static_cast<unsigned>(desc->height),
                    static_cast<unsigned>(desc->depth), desc->format, desc->channels, desc->flags);
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    auto a = std::make_unique<Array>();
    a->desc = *desc;
    const CUresult r = allocate(s, a->bytes(), ptx::kArrayAlignment, a->address);
    if (r != CUDA_SUCCESS) return r;
    s.log.write("cuArray3DCreate address=%08x size=%ux%ux%u format=0x%x channels=%u", a->address,
                static_cast<unsigned>(desc->width), static_cast<unsigned>(desc->height),
                static_cast<unsigned>(desc->depth), desc->format, desc->channels);
    *array = reinterpret_cast<CUarray>(a.get());
    s.arrays.insert(a.release());
    return CUDA_SUCCESS;
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuArrayCreate_v2(CUarray *array, const PxvkArrayDesc *desc)
{
    if (!desc) return CUDA_ERROR_INVALID_VALUE;
    const PxvkArray3DDesc full = {desc->width, desc->height, 0, desc->format, desc->channels, 0};
    return cuArray3DCreate_v2(array, &full);
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuArray3DGetDescriptor_v2(PxvkArray3DDesc *desc, CUarray array)
{
    if (!desc) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    const Array *a = array_of(s, array);
    if (!a) return CUDA_ERROR_INVALID_HANDLE;
    *desc = a->desc;
    return CUDA_SUCCESS;
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuArrayGetDescriptor_v2(PxvkArrayDesc *desc, CUarray array)
{
    if (!desc) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    const Array *a = array_of(s, array);
    if (!a) return CUDA_ERROR_INVALID_HANDLE;
    *desc = {a->desc.width, a->desc.height, a->desc.format, a->desc.channels};
    return CUDA_SUCCESS;
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuArrayDestroy(CUarray array)
{
    LOCK;
    Array *a = array_of(s, array);
    if (!a || a->graphics) return CUDA_ERROR_INVALID_HANDLE; // a registered resource's goes with it
    for (TexRef *t : s.texrefs)
        if (t->array == a) t->array = nullptr;
    release(s, a->address); // pending work may still use it: see cuMemFree_v2
    s.arrays.erase(a);
    delete a;
    return CUDA_SUCCESS;
}

// One side of a 2D or 3D copy: where its first byte is, and the steps to the
// next row and slice.
struct CopySide {
    char *host = nullptr; // or device
    CUdeviceptr device = 0;
    std::size_t row = 0, slice = 0;
};

CUresult resolve_side(State &s, const PxvkCopy3DSide &side, const PxvkCopy3D &copy, CopySide &out)
{
    if (side.lod != 0) return CUDA_ERROR_NOT_SUPPORTED;
    std::size_t offset;
    if (side.memory_type == PXVK_MEMORY_TYPE_ARRAY) {
        const Array *a = array_of(s, side.array);
        if (!a) return CUDA_ERROR_INVALID_HANDLE;
        if (side.x_bytes + copy.width_bytes > a->row_bytes() || side.y + copy.height > a->height() ||
            side.z + copy.depth > a->depth())
            return CUDA_ERROR_INVALID_VALUE;
        out.device = a->address;
        out.row = a->row_bytes();
        out.slice = out.row * a->height();
    } else if (side.memory_type == PXVK_MEMORY_TYPE_HOST || side.memory_type == PXVK_MEMORY_TYPE_DEVICE) {
        out.row = side.pitch ? side.pitch : side.x_bytes + copy.width_bytes;
        out.slice = out.row * (side.height ? side.height : side.y + copy.height);
        if (side.x_bytes + copy.width_bytes > out.row) return CUDA_ERROR_INVALID_VALUE;
        if (side.memory_type == PXVK_MEMORY_TYPE_HOST) out.host = static_cast<char *>(side.host);
        else out.device = side.device;
        if (!out.host && !out.device) return CUDA_ERROR_INVALID_VALUE;
    } else {
        return CUDA_ERROR_INVALID_VALUE;
    }
    offset = side.z * out.slice + side.y * out.row + side.x_bytes;
    if (out.host) out.host += offset;
    else out.device += static_cast<CUdeviceptr>(offset);
    return CUDA_SUCCESS;
}

CUresult copy_3d(State &s, const PxvkCopy3D &copy, bool async)
{
    if (copy.width_bytes == 0 || copy.height == 0 || copy.depth == 0) return CUDA_SUCCESS;
    CopySide from, to;
    CUresult r = resolve_side(s, copy.source, copy, from);
    if (r == CUDA_SUCCESS) r = resolve_side(s, copy.destination, copy, to);
    if (r != CUDA_SUCCESS) return r;
    if (from.host && to.host) return CUDA_ERROR_NOT_SUPPORTED;
    // Rows that follow each other without gaps on both sides are one copy,
    // and so are such slices.
    std::size_t bytes = copy.width_bytes, rows = copy.height, slices = copy.depth;
    if (from.row == bytes && to.row == bytes) {
        bytes *= rows;
        rows = 1;
        if (from.slice == bytes && to.slice == bytes) {
            bytes *= slices;
            slices = 1;
        }
    }
    for (std::size_t z = 0; z < slices && r == CUDA_SUCCESS; ++z) {
        for (std::size_t y = 0; y < rows && r == CUDA_SUCCESS; ++y) {
            const std::size_t f = z * from.slice + y * from.row, t = z * to.slice + y * to.row;
            const auto source = static_cast<CUdeviceptr>(from.device + f), target = static_cast<CUdeviceptr>(to.device + t);
            r = from.host ? copy_htod(s, target, from.host + f, bytes, async)
                : to.host ? copy_dtoh(s, to.host + t, source, bytes, async)
                          : copy_dtod(s, target, source, bytes);
        }
    }
    if (r == CUDA_SUCCESS && copy.destination.memory_type == PXVK_MEMORY_TYPE_ARRAY) {
        Array *a = array_of(s, copy.destination.array);
        if (a->graphics)
            for (std::size_t z = copy.destination.z; z < copy.destination.z + copy.depth; ++z)
                a->written.emplace_back(z * a->height() + copy.destination.y,
                                        z * a->height() + copy.destination.y + copy.height);
    }
    return r;
}

CUresult copy_2d(State &s, const PxvkCopy2D &copy, bool async)
{
    auto side = [](const PxvkCopy2DSide &a) {
        return PxvkCopy3DSide{a.x_bytes, a.y, 0, 0, a.memory_type, a.host, a.device, a.array, nullptr, a.pitch, 0};
    };
    return copy_3d(s, {side(copy.source), side(copy.destination), copy.width_bytes, copy.height, 1}, async);
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemcpy3D_v2(const PxvkCopy3D *copy)
{
    if (!copy) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    return copy_3d(s, *copy, false);
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemcpy3DAsync_v2(const PxvkCopy3D *copy, CUstream)
{
    if (!copy) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    return copy_3d(s, *copy, true);
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemcpy2DUnaligned_v2(const PxvkCopy2D *copy)
{
    if (!copy) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    return copy_2d(s, *copy, false);
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuMemcpy2DAsync_v2(const PxvkCopy2D *copy, CUstream)
{
    if (!copy) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    return copy_2d(s, *copy, true);
}

// ============================================================================
// Texture references
// ============================================================================

PXVK_EXPORT CUresult PXVK_CUDAAPI cuTexRefSetAddress_v2(size_t *offset, CUtexref handle, CUdeviceptr pointer, size_t bytes)
{
    LOCK;
    API_LOG("texbind ref=%p ptr=%08llx bytes=%u", static_cast<void *>(handle), log_address(pointer), static_cast<unsigned>(bytes));
    TexRef *t = texref_of(s, handle);
    if (!t) return CUDA_ERROR_INVALID_HANDLE;
    if (bytes != 0 && !valid_range(s, pointer, bytes)) return CUDA_ERROR_INVALID_VALUE;
    t->address = static_cast<std::uint32_t>(pointer);
    t->bytes = static_cast<std::uint32_t>(bytes);
    t->array = nullptr;
    // No hardware alignment requirement: fetches use the exact address.
    if (offset) *offset = 0;
    return CUDA_SUCCESS;
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuTexRefSetAddress(size_t *o, CUtexref t, CUdeviceptr p, size_t n) { return cuTexRefSetAddress_v2(o, t, p, n); }

PXVK_EXPORT CUresult PXVK_CUDAAPI cuTexRefSetFormat(CUtexref handle, CUarray_format format, int components)
{
    if (components < 1 || components > 4) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    TexRef *t = texref_of(s, handle);
    if (!t) return CUDA_ERROR_INVALID_HANDLE;
    // Only 32-bit element formats are lowered (u32, s32, f32), and half floats
    // in arrays, which have their own format.
    if (!supported_format(format)) {
        s.log.write("texture %s: unsupported format 0x%x", t->name.c_str(), format);
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    t->format = format;
    t->components = components;
    return CUDA_SUCCESS;
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuTexRefSetFlags(CUtexref handle, unsigned int flags)
{
    LOCK;
    TexRef *t = texref_of(s, handle);
    if (!t) return CUDA_ERROR_INVALID_HANDLE;
    // tex1Dfetch on linear memory uses integer coordinates and returns raw
    // elements; normalized coordinates/reads are not lowered.
    if (flags & ~1u) s.log.write("texture %s: ignoring flags 0x%x", t->name.c_str(), flags);
    t->flags = flags;
    return CUDA_SUCCESS;
}

// These modes have no effect on linear memory. Arrays are always read with
// point sampling and a zero border; cuLaunchKernel logs a binding that asks
// for anything else.
PXVK_EXPORT CUresult PXVK_CUDAAPI cuTexRefSetFilterMode(CUtexref handle, CUfilter_mode mode)
{
    LOCK;
    TexRef *t = texref_of(s, handle);
    if (!t) return CUDA_ERROR_INVALID_HANDLE;
    t->filter_mode = mode;
    return CUDA_SUCCESS;
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuTexRefSetAddressMode(CUtexref handle, int dimension, CUaddress_mode mode)
{
    LOCK;
    TexRef *t = texref_of(s, handle);
    if (!t) return CUDA_ERROR_INVALID_HANDLE;
    if (dimension < 0 || dimension > 2) return CUDA_ERROR_INVALID_VALUE;
    t->address_mode[dimension] = mode;
    return CUDA_SUCCESS;
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuTexRefSetArray(CUtexref handle, CUarray array, unsigned int flags)
{
    LOCK;
    TexRef *t = texref_of(s, handle);
    Array *a = array_of(s, array);
    if (!t || !a) return CUDA_ERROR_INVALID_HANDLE;
    if (flags != 1) return CUDA_ERROR_INVALID_VALUE; // CU_TRSA_OVERRIDE_FORMAT
    t->array = a;
    t->address = t->bytes = 0;
    return CUDA_SUCCESS;
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuTexRefSetMipmapFilterMode(CUtexref, CUfilter_mode) { return CUDA_SUCCESS; }
PXVK_EXPORT CUresult PXVK_CUDAAPI cuTexRefSetMipmapLevelBias(CUtexref, float) { return CUDA_SUCCESS; }
PXVK_EXPORT CUresult PXVK_CUDAAPI cuTexRefSetMipmapLevelClamp(CUtexref, float, float) { return CUDA_SUCCESS; }
PXVK_EXPORT CUresult PXVK_CUDAAPI cuTexRefSetMaxAnisotropy(CUtexref, unsigned int) { return CUDA_SUCCESS; }

// ============================================================================
// Texture objects
// ============================================================================

// Whether a view of an array is the array itself, the only kind supported.
bool whole_view(const Array &a, const PxvkResourceViewDesc &view)
{
    const int format = a.desc.format == PXVK_FORMAT_UINT32   ? 0x0d // CU_RES_VIEW_FORMAT_UINT_1X32
                       : a.desc.format == PXVK_FORMAT_SINT32 ? 0x10
                       : a.desc.format == PXVK_FORMAT_HALF   ? 0x13
                                                             : 0x16;
    return (view.format == 0 || view.format == format + (a.desc.channels == 1 ? 0 : a.desc.channels == 2 ? 1 : 2)) &&
           view.width == a.desc.width && view.height == a.desc.height && view.depth == a.desc.depth &&
           view.first_level == 0 && view.last_level == 0 && view.first_layer == 0 && view.last_layer == 0;
}

CUresult create_array_texture(State &s, CUtexObject *object, const PxvkResourceDesc &resource,
                              const PxvkTextureDesc &texture, const PxvkResourceViewDesc *view)
{
    const Array *a = array_of(s, resource.res.array.handle);
    if (!a) return CUDA_ERROR_INVALID_HANDLE;
    bool supported = texture.filter_mode == PXVK_FILTER_MODE_POINT && (texture.flags & ~1u) == 0 && // read as integer
                     (!view || whole_view(*a, *view));
    for (int d = 0; d < (a->desc.depth ? 3 : a->desc.height ? 2 : 1); ++d)
        supported &= texture.address_mode[d] == PXVK_ADDRESS_MODE_BORDER;
    for (float c : texture.border_color) supported &= c == 0;
    if (!supported) {
        s.log.write("texture object: unsupported array sampling, address modes %d %d %d filter %d flags 0x%x view 0x%x",
                    texture.address_mode[0], texture.address_mode[1], texture.address_mode[2], texture.filter_mode,
                    texture.flags, view ? view->format : 0);
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    *object = note_array_object(s.texobjects, *a);
    return CUDA_SUCCESS;
}

// FleX (Batman: Arkham Knight) makes them on linear memory, which a kernel
// reads as a bounds-checked array, APEX's TurbulenceFS on CUDA arrays with
// point sampling, a zero border and a view of the whole array. Mipmaps are
// unsupported.
PXVK_EXPORT CUresult PXVK_CUDAAPI cuTexObjectCreate(CUtexObject *object, const PxvkResourceDesc *resource,
                                                    const PxvkTextureDesc *texture, const PxvkResourceViewDesc *view)
{
    if (!object || !resource || !texture) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    REQUIRE;
    if (resource->type == PXVK_RESOURCE_TYPE_ARRAY) return create_array_texture(s, object, *resource, *texture, view);
    if (resource->type != PXVK_RESOURCE_TYPE_LINEAR || view) {
        s.log.write("texture object: unsupported resource type %d view=%d", resource->type, view != nullptr);
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    const auto &linear = resource->res.linear;
    if (linear.channels != 1 && linear.channels != 2 && linear.channels != 4) return CUDA_ERROR_INVALID_VALUE;
    if (!supported_format(linear.format) || linear.format == PXVK_FORMAT_HALF) {
        s.log.write("texture object: unsupported format 0x%x", linear.format);
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    if (linear.bytes == 0 || !valid_range(s, linear.pointer, linear.bytes)) return CUDA_ERROR_INVALID_VALUE;
    const auto address = static_cast<std::uint32_t>(linear.pointer);
    const auto bytes = static_cast<std::uint32_t>(linear.bytes);
    const CUtexObject handle = ptx::texture_object(address, bytes / (4u * linear.channels), linear.channels);
    TexObject &t = s.texobjects[handle];
    t.address = address;
    t.bytes = bytes;
    t.format = linear.format;
    t.components = static_cast<int>(linear.channels);
    ++t.references;
    *object = handle;
    API_LOG("texobj create %016llx ptr=%08x bytes=%u", static_cast<unsigned long long>(handle), address, bytes);
    return CUDA_SUCCESS;
}

CUresult destroy_object(std::map<CUtexObject, TexObject> &objects, CUtexObject object)
{
    const auto found = objects.find(object);
    if (found == objects.end()) return CUDA_ERROR_INVALID_VALUE;
    if (--found->second.references == 0) objects.erase(found);
    return CUDA_SUCCESS;
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuTexObjectDestroy(CUtexObject object) { LOCK; return destroy_object(s.texobjects, object); }

PXVK_EXPORT CUresult PXVK_CUDAAPI cuSurfObjectCreate(CUsurfObject *object, const PxvkResourceDesc *resource)
{
    if (!object || !resource || resource->type != PXVK_RESOURCE_TYPE_ARRAY) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    REQUIRE;
    const Array *a = array_of(s, resource->res.array.handle);
    if (!a) return CUDA_ERROR_INVALID_HANDLE;
    if (!(a->desc.flags & PXVK_ARRAY_SURFACE_LDST)) return CUDA_ERROR_INVALID_VALUE;
    *object = note_array_object(s.surfobjects, *a);
    return CUDA_SUCCESS;
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuSurfObjectDestroy(CUsurfObject object) { LOCK; return destroy_object(s.surfobjects, object); }

// ============================================================================
// Direct3D 11 interop
// ============================================================================
// A registered Direct3D 11 2D texture is a CUDA array of the same shape in
// the heap. Interop here is one-way, as Batman: Arkham Knight's smoke uses
// it: the resource is mapped write-discard, filled with copies, and on unmap
// the rows the copies wrote are read back through host memory and written to
// the texture with UpdateSubresource. That works whichever GPU and Direct3D
// implementation (DXVK, wined3d) the game renders with. CUDA's own map and
// unmap work in the Direct3D context too, so applications already make these
// calls where they may use it; Direct3D's multithread lock is still taken
// around the write in case the game has it on.
namespace {

struct GraphicsResource {
    ID3D11Resource *resource = nullptr; // referenced while registered
    ID3D11DeviceContext *context = nullptr;
    Array *array = nullptr;
    vk::HostBuffer *staging = nullptr; // rows read back on unmap
    char *staging_mapped = nullptr;
    unsigned register_flags = 0, map_flags = PXVK_GRAPHICS_MAP_NONE;
    bool mapped = false;
};

GraphicsResource *graphics_of(State &s, CUgraphicsResource handle)
{
    const auto found = s.graphics.find(reinterpret_cast<GraphicsResource *>(handle));
    return found == s.graphics.end() ? nullptr : *found;
}

// The CUDA array format of a DXGI format, for those arrays support.
bool array_format(DXGI_FORMAT format, CUarray_format &out, unsigned &channels)
{
    switch (format) {
    case DXGI_FORMAT_R32G32B32A32_FLOAT: out = PXVK_FORMAT_FLOAT; channels = 4; return true;
    case DXGI_FORMAT_R32G32_FLOAT: out = PXVK_FORMAT_FLOAT; channels = 2; return true;
    case DXGI_FORMAT_R32_FLOAT: out = PXVK_FORMAT_FLOAT; channels = 1; return true;
    case DXGI_FORMAT_R16G16B16A16_FLOAT: out = PXVK_FORMAT_HALF; channels = 4; return true;
    case DXGI_FORMAT_R16G16_FLOAT: out = PXVK_FORMAT_HALF; channels = 2; return true;
    case DXGI_FORMAT_R16_FLOAT: out = PXVK_FORMAT_HALF; channels = 1; return true;
    case DXGI_FORMAT_R32G32B32A32_UINT: out = PXVK_FORMAT_UINT32; channels = 4; return true;
    case DXGI_FORMAT_R32G32_UINT: out = PXVK_FORMAT_UINT32; channels = 2; return true;
    case DXGI_FORMAT_R32_UINT: out = PXVK_FORMAT_UINT32; channels = 1; return true;
    case DXGI_FORMAT_R32G32B32A32_SINT: out = PXVK_FORMAT_SINT32; channels = 4; return true;
    case DXGI_FORMAT_R32G32_SINT: out = PXVK_FORMAT_SINT32; channels = 2; return true;
    case DXGI_FORMAT_R32_SINT: out = PXVK_FORMAT_SINT32; channels = 1; return true;
    default: return false;
    }
}

void destroy_graphics(State &s, GraphicsResource *g)
{
    if (g->staging) s.device.free_host(g->staging);
    if (g->array) {
        for (TexRef *t : s.texrefs)
            if (t->array == g->array) t->array = nullptr;
        release(s, g->array->address); // pending work may still use it: see cuMemFree_v2
        s.arrays.erase(g->array);
        delete g->array;
    }
    if (g->context) g->context->Release();
    if (g->resource) g->resource->Release();
    s.graphics.erase(g);
    delete g;
}

} // namespace

PXVK_EXPORT CUresult PXVK_CUDAAPI cuGraphicsD3D11RegisterResource(CUgraphicsResource *out, ID3D11Resource *resource,
                                                                 unsigned int flags)
{
    if (!out || !resource) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    REQUIRE;
    D3D11_RESOURCE_DIMENSION dimension = D3D11_RESOURCE_DIMENSION_UNKNOWN;
    resource->GetType(&dimension);
    ID3D11Texture2D *texture = nullptr;
    D3D11_TEXTURE2D_DESC desc{};
    if (dimension == D3D11_RESOURCE_DIMENSION_TEXTURE2D &&
        SUCCEEDED(resource->QueryInterface(__uuidof(ID3D11Texture2D), reinterpret_cast<void **>(&texture)))) {
        texture->GetDesc(&desc);
        texture->Release();
    }
    CUarray_format format = 0;
    unsigned channels = 0;
    if (!texture || desc.MipLevels != 1 || desc.ArraySize != 1 || desc.SampleDesc.Count != 1 ||
        !array_format(desc.Format, format, channels) || desc.Width > ptx::kArrayMaxWidth ||
        desc.Height > ptx::kArrayMaxHeight || (flags & ~unsigned{PXVK_GRAPHICS_REGISTER_SURFACE_LDST}) != 0) {
        s.log.write("cuGraphicsD3D11RegisterResource: unsupported resource dimension=%d %ux%u mips=%u layers=%u "
                    "samples=%u dxgi_format=%d flags=0x%x",
                    static_cast<int>(dimension), desc.Width, desc.Height, desc.MipLevels, desc.ArraySize,
                    desc.SampleDesc.Count, static_cast<int>(desc.Format), flags);
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    auto g = std::make_unique<GraphicsResource>();
    g->register_flags = flags;
    auto a = std::make_unique<Array>();
    a->desc = {desc.Width, desc.Height, 0, format, channels,
               (flags & PXVK_GRAPHICS_REGISTER_SURFACE_LDST) ? unsigned{PXVK_ARRAY_SURFACE_LDST} : 0u};
    a->graphics = g.get();
    CUresult r = allocate(s, a->bytes(), ptx::kArrayAlignment, a->address);
    if (r != CUDA_SUCCESS) return r;
    std::string error;
    void *mapped = nullptr;
    g->staging = s.device.allocate_host(a->bytes(), &mapped, error);
    if (!g->staging) {
        release(s, a->address);
        return failure(s, "cuGraphicsD3D11RegisterResource", error, CUDA_ERROR_OUT_OF_MEMORY);
    }
    g->staging_mapped = static_cast<char *>(mapped);
    ID3D11Device *device = nullptr;
    resource->GetDevice(&device);
    device->GetImmediateContext(&g->context);
    device->Release();
    resource->AddRef();
    g->resource = resource;
    g->array = a.get();
    s.arrays.insert(a.release());
    s.log.write("cuGraphicsD3D11RegisterResource %ux%u dxgi_format=%d flags=0x%x array=%08x thread=%lu", desc.Width,
                desc.Height, static_cast<int>(desc.Format), flags, g->array->address, GetCurrentThreadId());
    *out = reinterpret_cast<CUgraphicsResource>(g.get());
    s.graphics.insert(g.release());
    return CUDA_SUCCESS;
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuGraphicsUnregisterResource(CUgraphicsResource handle)
{
    LOCK;
    GraphicsResource *g = graphics_of(s, handle);
    if (!g) return CUDA_ERROR_INVALID_HANDLE;
    destroy_graphics(s, g); // a mapped resource is dropped without writing it back
    return CUDA_SUCCESS;
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuGraphicsResourceSetMapFlags_v2(CUgraphicsResource handle, unsigned int flags)
{
    if (flags > PXVK_GRAPHICS_MAP_WRITE_DISCARD) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    GraphicsResource *g = graphics_of(s, handle);
    if (!g) return CUDA_ERROR_INVALID_HANDLE;
    if (g->mapped) return CUDA_ERROR_ALREADY_MAPPED;
    g->map_flags = flags;
    return CUDA_SUCCESS;
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuGraphicsResourceSetMapFlags(CUgraphicsResource handle, unsigned int flags)
{
    return cuGraphicsResourceSetMapFlags_v2(handle, flags);
}

// Only write-discard: other flags would need the texture's contents read
// from Direct3D on map, which no traced game asks for.
PXVK_EXPORT CUresult PXVK_CUDAAPI cuGraphicsMapResources(unsigned int count, CUgraphicsResource *handles, CUstream)
{
    if (count != 0 && !handles) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    for (unsigned i = 0; i < count; ++i) {
        GraphicsResource *g = graphics_of(s, handles[i]);
        if (!g) return CUDA_ERROR_INVALID_HANDLE;
        if (g->mapped) return CUDA_ERROR_ALREADY_MAPPED;
        if (g->map_flags != PXVK_GRAPHICS_MAP_WRITE_DISCARD) {
            static bool logged = false;
            if (!logged) s.log.write("cuGraphicsMapResources: map flags %u unsupported (only write-discard)", g->map_flags);
            logged = true;
            return CUDA_ERROR_NOT_SUPPORTED;
        }
    }
    for (unsigned i = 0; i < count; ++i) {
        GraphicsResource *g = graphics_of(s, handles[i]);
        g->mapped = true;
        g->array->written.clear();
    }
    return CUDA_SUCCESS;
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuGraphicsSubResourceGetMappedArray(CUarray *out, CUgraphicsResource handle,
                                                                     unsigned int index, unsigned int level)
{
    if (!out) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    GraphicsResource *g = graphics_of(s, handle);
    if (!g) return CUDA_ERROR_INVALID_HANDLE;
    if (!g->mapped) return CUDA_ERROR_NOT_MAPPED;
    if (index != 0 || level != 0) return CUDA_ERROR_INVALID_VALUE;
    *out = reinterpret_cast<CUarray>(g->array);
    return CUDA_SUCCESS;
}

// Takes Direct3D's multithread lock, if the device has one, for as long as it
// lives. Native Direct3D 11 offers it on the context (ID3D11Multithread),
// older code and DXVK also on the device (ID3D10Multithread).
namespace {
class D3DLock {
public:
    explicit D3DLock(ID3D11DeviceContext *context)
    {
        if (SUCCEEDED(context->QueryInterface(__uuidof(ID3D11Multithread), reinterpret_cast<void **>(&lock11_)))) {
            lock11_->Enter();
            return;
        }
        ID3D11Device *device = nullptr;
        context->GetDevice(&device);
        if (device && SUCCEEDED(device->QueryInterface(__uuidof(ID3D10Multithread), reinterpret_cast<void **>(&lock10_))))
            lock10_->Enter();
        if (device) device->Release();
    }
    ~D3DLock()
    {
        if (lock11_) {
            lock11_->Leave();
            lock11_->Release();
        }
        if (lock10_) {
            lock10_->Leave();
            lock10_->Release();
        }
    }
    D3DLock(const D3DLock &) = delete;
    D3DLock &operator=(const D3DLock &) = delete;

private:
    ID3D11Multithread *lock11_ = nullptr;
    ID3D10Multithread *lock10_ = nullptr;
};
} // namespace

PXVK_EXPORT CUresult PXVK_CUDAAPI cuGraphicsUnmapResources(unsigned int count, CUgraphicsResource *handles, CUstream)
{
    if (count != 0 && !handles) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    for (unsigned i = 0; i < count; ++i) {
        GraphicsResource *g = graphics_of(s, handles[i]);
        if (!g) return CUDA_ERROR_INVALID_HANDLE;
        if (!g->mapped) return CUDA_ERROR_NOT_MAPPED;
    }
    // Read back what the copies wrote, all resources in one wait. A texture
    // registered for surface writes may have been written anywhere.
    std::string error;
    bool any = false;
    for (unsigned i = 0; i < count; ++i) {
        GraphicsResource *g = graphics_of(s, handles[i]);
        auto &written = g->array->written;
        if (g->register_flags & PXVK_GRAPHICS_REGISTER_SURFACE_LDST)
            written.assign(1, {0, g->array->height() * g->array->depth()});
        // Sorted, and overlapping or touching ranges joined.
        std::sort(written.begin(), written.end());
        std::size_t kept = 0;
        for (const auto &range : written) {
            if (kept != 0 && range.first <= written[kept - 1].second)
                written[kept - 1].second = std::max(written[kept - 1].second, range.second);
            else
                written[kept++] = range;
        }
        written.resize(kept);
        const std::size_t row = g->array->row_bytes();
        for (const auto &range : written) {
            const std::size_t offset = range.first * row;
            if (!s.device.copy_to_host(g->staging, offset, g->array->address + offset, (range.second - range.first) * row, error))
                return failure(s, "cuGraphicsUnmapResources", error);
            any = true;
        }
    }
    if (any) {
        const CUresult r = synchronize(s);
        if (r != CUDA_SUCCESS) return r;
    }
    for (unsigned i = 0; i < count; ++i) {
        GraphicsResource *g = graphics_of(s, handles[i]);
        const Array &a = *g->array;
        g->mapped = false;
        if (a.written.empty()) continue;
        const D3DLock lock(g->context);
        for (const auto &range : a.written) {
            const D3D11_BOX box = {0, static_cast<UINT>(range.first), 0, static_cast<UINT>(a.desc.width),
                                   static_cast<UINT>(range.second), 1};
            g->context->UpdateSubresource(g->resource, 0, &box, g->staging_mapped + range.first * a.row_bytes(),
                                          static_cast<UINT>(a.row_bytes()), 0);
            s.d3d_upload_bytes += (range.second - range.first) * a.row_bytes();
        }
        ++s.d3d_uploads;
    }
    return CUDA_SUCCESS;
}

// ============================================================================
// Functions and launches
// ============================================================================

PXVK_EXPORT CUresult PXVK_CUDAAPI cuFuncGetAttribute(int *output, CUfunction_attribute attribute, CUfunction handle)
{
    if (!output) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    Function *f = function_of(s, handle);
    if (!f) return CUDA_ERROR_INVALID_HANDLE;
    CompiledVariant *v = variant(s, *f, 0);
    if (!v) return CUDA_ERROR_INVALID_PTX;
    const ptx::KernelInfo &info = v->kernel.info;
    switch (attribute) {
    case 0: { // MAX_THREADS_PER_BLOCK
        std::uint32_t limit = std::min<std::uint32_t>(1024, s.device.caps().max_workgroup_invocations);
        const std::uint32_t declared = info.maxntid[0] ? info.maxntid[0] * std::max(1u, info.maxntid[1]) * std::max(1u, info.maxntid[2]) : 0;
        if (declared) limit = std::min(limit, declared);
        *output = static_cast<int>(limit);
        break;
    }
    case 1: *output = static_cast<int>(info.static_shared_bytes); break;
    case 2: {
        std::uint32_t bytes = 0;
        for (const auto &name : info.symbols)
            for (const auto &v2 : f->module->ast.vars)
                if (v2.name == name && v2.space == ptx::Space::constant) bytes += static_cast<std::uint32_t>(v2.size_bytes());
        *output = static_cast<int>(bytes);
        break;
    }
    case 3: *output = static_cast<int>(info.local_bytes); break;
    case 4: *output = 32; break;  // registers (not modelled)
    case 5: *output = 52; break;  // PTX virtual architecture
    case 6: *output = 52; break;  // binary architecture
    default: *output = 0; break;
    }
    return CUDA_SUCCESS;
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuFuncSetCacheConfig(CUfunction, CUfunc_cache) { return CUDA_SUCCESS; }
PXVK_EXPORT CUresult PXVK_CUDAAPI cuFuncSetSharedMemConfig(CUfunction, CUsharedconfig) { return CUDA_SUCCESS; }

PXVK_EXPORT CUresult PXVK_CUDAAPI cuOccupancyMaxActiveBlocksPerMultiprocessor(int *blocks, CUfunction, int block_size, size_t)
{
    if (!blocks || block_size <= 0) return CUDA_ERROR_INVALID_VALUE;
    *blocks = std::max(1, 2048 / block_size);
    return CUDA_SUCCESS;
}

// Logs once if an array is bound with modes that kernels do not follow.
void check_array_binding(State &s, TexRef &ref)
{
    if (ref.warned) return;
    bool supported = ref.filter_mode == PXVK_FILTER_MODE_POINT && (ref.flags & ~1u) == 0;
    for (int d = 0; d < (ref.array->desc.depth ? 3 : 2); ++d) supported &= ref.address_mode[d] == PXVK_ADDRESS_MODE_BORDER;
    if (supported) return;
    ref.warned = true;
    s.log.write("texture %s: unsupported array sampling, address modes %d %d %d filter %d flags 0x%x", ref.name.c_str(),
                ref.address_mode[0], ref.address_mode[1], ref.address_mode[2], ref.filter_mode, ref.flags);
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuLaunchKernel(CUfunction handle, unsigned int grid_x, unsigned int grid_y,
                                                 unsigned int grid_z, unsigned int block_x, unsigned int block_y,
                                                 unsigned int block_z, unsigned int shared_bytes, CUstream,
                                                 void **kernel_params, void **extra)
{
    LOCK;
    REQUIRE;
    Function *f = function_of(s, handle);
    if (!f) return CUDA_ERROR_INVALID_HANDLE;
    CompiledVariant *normal = variant(s, *f, 0);
    if (!normal) return CUDA_ERROR_INVALID_PTX;
    const ptx::KernelInfo &info = normal->kernel.info;

    // Launch block: packed parameters followed by the texture table.
    std::vector<std::uint8_t> block(info.launch_block_bytes, 0);
    if (extra) {
        const void *buffer = nullptr;
        std::size_t size = 0;
        for (std::size_t i = 0; extra[i] != nullptr; i += 2) {
            const auto key = reinterpret_cast<std::uintptr_t>(extra[i]);
            if (key == PXVK_LAUNCH_PARAM_BUFFER_POINTER) buffer = extra[i + 1];
            else if (key == PXVK_LAUNCH_PARAM_BUFFER_SIZE) size = *static_cast<std::size_t *>(extra[i + 1]);
            else return CUDA_ERROR_INVALID_VALUE;
        }
        if (size < info.param_bytes || (size && !buffer)) return CUDA_ERROR_INVALID_VALUE;
        if (info.param_bytes) std::memcpy(block.data(), buffer, info.param_bytes);
    } else if (kernel_params) {
        for (std::size_t i = 0; i < info.params.size(); ++i)
            std::memcpy(block.data() + info.params[i].first, kernel_params[i], info.params[i].second);
    } else if (info.param_bytes) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    for (std::size_t t = 0; t < info.textures.size(); ++t) {
        std::uint32_t entry[4] = {0, 0, 0, 0};
        const auto found = f->module->texrefs.find(info.textures[t]);
        if (found != f->module->texrefs.end()) {
            TexRef &ref = *found->second;
            if (ref.array) {
                const std::uint64_t object = ref.array->object();
                std::memcpy(entry, &object, sizeof(object));
                check_array_binding(s, ref);
            } else {
                entry[0] = ref.address;
                entry[1] = ref.bytes / (4u * static_cast<std::uint32_t>(ref.components));
                entry[2] = static_cast<std::uint32_t>(ref.components);
            }
        }
        std::memcpy(block.data() + info.texture_table_offset + t * ptx::kTextureEntryBytes, entry, sizeof(entry));
    }
    for (std::size_t i = 0; i < info.symbols.size(); ++i) {
        const auto found = f->module->globals.find(info.symbols[i]);
        const std::uint32_t address = found != f->module->globals.end() ? found->second.first : 0;
        std::memcpy(block.data() + info.symbol_table_offset + 4 * i, &address, 4);
    }

    vk::DispatchShape shape;
    shape.grid[0] = grid_x;
    shape.grid[1] = grid_y;
    shape.grid[2] = grid_z;
    shape.block[0] = block_x;
    shape.block[1] = block_y;
    shape.block[2] = block_z;
    shape.shared_bytes = info.static_shared_bytes + shared_bytes;
    if (shape.shared_bytes > 49152) return CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES;
    CompiledVariant *v = normal;
    if (shape.shared_bytes > s.device.caps().max_shared_bytes) {
        v = variant(s, *f, 1);
        if (!v) return CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES;
    }
    const std::uint32_t grid_dims[3] = {grid_x, grid_y, grid_z}, block_dims[3] = {block_x, block_y, block_z};
    const unsigned capture = capture_begin(s, *f, grid_dims, block_dims, shared_bytes, block.data(), info.param_bytes);
    std::string error;
    if (!s.device.dispatch(v->shader, shape, block.data(), block.size(), error, f->name.c_str())) {
        s.log.write("launch %s grid=%ux%ux%u block=%ux%ux%u shared=%u failed: %s", f->name.c_str(), grid_x, grid_y,
                    grid_z, block_x, block_y, block_z, shared_bytes, error.c_str());
        return CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES;
    }
    if (capture) capture_snapshot(s, capture, "after");
    if (f->launches++ == 0)
        s.log.write("first launch %s grid=%ux%ux%u block=%ux%ux%u shared=%u%s", f->name.c_str(), grid_x, grid_y, grid_z,
                    block_x, block_y, block_z, shared_bytes, v == normal ? "" : " (storage shared)");
    ++s.launches;
    API_LOG("launch %.40s grid=%ux%ux%u block=%u shared=%u", f->name.c_str(), grid_x, grid_y, grid_z, block_x, shared_bytes);
    if (s.sync_everything && !s.device.synchronize(error)) return failure(s, "sync", error);
    return CUDA_SUCCESS;
}

// ============================================================================
// Streams and events: every stream shares the single ordered queue.
// ============================================================================

PXVK_EXPORT CUresult PXVK_CUDAAPI cuStreamCreate(CUstream *stream, unsigned int flags)
{
    if (!stream) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    Stream *st = new Stream;
    st->flags = flags;
    s.streams.insert(st);
    *stream = reinterpret_cast<CUstream>(st);
    return CUDA_SUCCESS;
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuStreamCreateWithPriority(CUstream *stream, unsigned int flags, int)
{
    return cuStreamCreate(stream, flags);
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuStreamDestroy_v2(CUstream stream)
{
    LOCK;
    Stream *st = reinterpret_cast<Stream *>(stream);
    if (!s.streams.erase(st)) return CUDA_ERROR_INVALID_HANDLE;
    delete st;
    return CUDA_SUCCESS;
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuStreamDestroy(CUstream stream) { return cuStreamDestroy_v2(stream); }
PXVK_EXPORT CUresult PXVK_CUDAAPI cuStreamSynchronize(CUstream st) { LOCK; REQUIRE; API_LOG("stream_sync %p", static_cast<void *>(st)); return synchronize(s); }
PXVK_EXPORT CUresult PXVK_CUDAAPI cuStreamQuery(CUstream st) { LOCK; REQUIRE; API_LOG("stream_query %p", static_cast<void *>(st)); return synchronize(s); }
PXVK_EXPORT CUresult PXVK_CUDAAPI cuStreamWaitEvent(CUstream, CUevent, unsigned int) { return CUDA_SUCCESS; }
PXVK_EXPORT CUresult PXVK_CUDAAPI cuStreamGetFlags(CUstream stream, unsigned int *flags)
{
    if (!flags) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    Stream *st = reinterpret_cast<Stream *>(stream);
    *flags = s.streams.count(st) ? st->flags : 0;
    return CUDA_SUCCESS;
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuStreamGetPriority(CUstream, int *priority)
{
    if (priority) *priority = 0;
    return CUDA_SUCCESS;
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuEventCreate(CUevent *event, unsigned int)
{
    if (!event) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    Event *e = new Event;
    s.events.insert(e);
    *event = reinterpret_cast<CUevent>(e);
    return CUDA_SUCCESS;
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuEventDestroy_v2(CUevent event)
{
    LOCK;
    Event *e = reinterpret_cast<Event *>(event);
    if (!s.events.erase(e)) return CUDA_ERROR_INVALID_HANDLE;
    delete e;
    return CUDA_SUCCESS;
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuEventDestroy(CUevent event) { return cuEventDestroy_v2(event); }
PXVK_EXPORT CUresult PXVK_CUDAAPI cuEventRecord(CUevent event, CUstream)
{
    LOCK;
    Event *e = reinterpret_cast<Event *>(event);
    if (!s.events.count(e)) return CUDA_ERROR_INVALID_HANDLE;
    e->recorded = true;
    API_LOG("event_record %p", static_cast<void *>(event));
    QueryPerformanceCounter(&e->time);
    return CUDA_SUCCESS;
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuEventQuery(CUevent event)
{
    LOCK;
    API_LOG("event_query %p", static_cast<void *>(event));
    if (!s.events.count(reinterpret_cast<Event *>(event))) return CUDA_ERROR_INVALID_HANDLE;
    return synchronize(s);
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuEventSynchronize(CUevent event)
{
    LOCK;
    API_LOG("event_sync %p", static_cast<void *>(event));
    if (!s.events.count(reinterpret_cast<Event *>(event))) return CUDA_ERROR_INVALID_HANDLE;
    return synchronize(s);
}
PXVK_EXPORT CUresult PXVK_CUDAAPI cuEventElapsedTime(float *ms, CUevent start, CUevent end)
{
    if (!ms) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    Event *a = reinterpret_cast<Event *>(start), *b = reinterpret_cast<Event *>(end);
    if (!s.events.count(a) || !s.events.count(b)) return CUDA_ERROR_INVALID_HANDLE;
    if (!a->recorded || !b->recorded) return CUDA_ERROR_NOT_READY;
    LARGE_INTEGER frequency;
    QueryPerformanceFrequency(&frequency);
    *ms = static_cast<float>(double(b->time.QuadPart - a->time.QuadPart) * 1000.0 / double(frequency.QuadPart));
    return CUDA_SUCCESS;
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuProfilerInitialize(const char *, const char *, int) { return CUDA_SUCCESS; }
PXVK_EXPORT CUresult PXVK_CUDAAPI cuProfilerStart(void) { return CUDA_SUCCESS; }
PXVK_EXPORT CUresult PXVK_CUDAAPI cuProfilerStop(void) { return CUDA_SUCCESS; }

PXVK_EXPORT CUresult PXVK_CUDAAPI cuGetErrorName(CUresult result, const char **text)
{
    if (!text) return CUDA_ERROR_INVALID_VALUE;
    switch (result) {
    case CUDA_SUCCESS: *text = "CUDA_SUCCESS"; break;
    case CUDA_ERROR_INVALID_VALUE: *text = "CUDA_ERROR_INVALID_VALUE"; break;
    case CUDA_ERROR_OUT_OF_MEMORY: *text = "CUDA_ERROR_OUT_OF_MEMORY"; break;
    case CUDA_ERROR_NOT_INITIALIZED: *text = "CUDA_ERROR_NOT_INITIALIZED"; break;
    case CUDA_ERROR_NO_DEVICE: *text = "CUDA_ERROR_NO_DEVICE"; break;
    case CUDA_ERROR_INVALID_IMAGE: *text = "CUDA_ERROR_INVALID_IMAGE"; break;
    case CUDA_ERROR_INVALID_HANDLE: *text = "CUDA_ERROR_INVALID_HANDLE"; break;
    case CUDA_ERROR_NOT_FOUND: *text = "CUDA_ERROR_NOT_FOUND"; break;
    case CUDA_ERROR_INVALID_PTX: *text = "CUDA_ERROR_INVALID_PTX"; break;
    case CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES: *text = "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES"; break;
    case CUDA_ERROR_NOT_SUPPORTED: *text = "CUDA_ERROR_NOT_SUPPORTED"; break;
    default: *text = "CUDA_ERROR_UNKNOWN"; break;
    }
    return CUDA_SUCCESS;
}

PXVK_EXPORT CUresult PXVK_CUDAAPI cuGetErrorString(CUresult result, const char **text)
{
    return cuGetErrorName(result, text);
}

// ============================================================================
// Private export-table entry points
// ============================================================================

namespace {

CUresult PXVK_CUDAAPI dark_get_module(CUmodule *module, const PxvkFatbinWrapper *wrapper)
{
    if (!module || !wrapper || wrapper->magic != kWrapperMagic || !wrapper->data) return CUDA_ERROR_INVALID_IMAGE;
    LOCK;
    REQUIRE;
    return load_fatbin(s, wrapper->data, module);
}

CUresult PXVK_CUDAAPI dark_cudart_context(CUcontext *context, CUdevice device)
{
    if (!context || device != 0) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    REQUIRE;
    // The device's primary context, which is not made current. CUDART asks
    // for it up front, and makes it current itself in a thread that has no
    // context when it needs one. FleX (Batman: Arkham Knight) creates none.
    // PhysX creates a context of its own, which CUDART then uses instead.
    if (!s.primary_context) s.primary_context = new_context(s, 0, " primary");
    *context = s.primary_context;
    return CUDA_SUCCESS;
}

// How to create the primary context: scheduling flags, or (attribute, value)
// pairs ending with 0 that name the Direct3D or OpenGL device it will share
// resources with. Neither makes a difference here.
CUresult PXVK_CUDAAPI dark_primary_parameters(CUdevice device, const size_t *)
{
    return device == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_DEVICE;
}
CUresult PXVK_CUDAAPI dark_primary_flags(CUdevice device, unsigned int)
{
    return device == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_DEVICE;
}

// cudaDeviceReset. The context loses its contents but stays valid, and current
// where it was: CUDART asks for its handle once and uses it ever after.
CUresult PXVK_CUDAAPI dark_primary_reset(CUdevice device)
{
    if (device != 0) return CUDA_ERROR_INVALID_DEVICE;
    CUcontext context;
    std::map<std::uintptr_t, ClsValue> storage;
    {
        LOCK;
        context = s.primary_context;
        Context *c = context_of(s, context);
        if (!c) return CUDA_SUCCESS;
        storage = empty_context(s, c);
        s.log.write("context reset %p", static_cast<void *>(context));
    }
    run_destructors(context, storage);
    return CUDA_SUCCESS;
}

unsigned char g_unknown_buffer1[1024];
unsigned char g_unknown_buffer2[14];
void PXVK_CUDAAPI dark_unknown_buffer1(void **pointer, size_t *size)
{
    if (pointer) *pointer = g_unknown_buffer1;
    if (size) *size = sizeof(g_unknown_buffer1);
}
void PXVK_CUDAAPI dark_unknown_buffer2(void **pointer, size_t *size)
{
    if (pointer) *pointer = g_unknown_buffer2;
    if (size) *size = sizeof(g_unknown_buffer2);
}

CUresult PXVK_CUDAAPI dark_cls_put(CUcontext context, void *key, void *value, ContextDestructor destructor)
{
    LOCK;
    if (!context) context = current_context();
    Context *c = context_of(s, context);
    if (!c) return CUDA_ERROR_INVALID_HANDLE;
    c->cls[reinterpret_cast<std::uintptr_t>(key)] = {value, destructor};
    return CUDA_SUCCESS;
}

CUresult PXVK_CUDAAPI dark_cls_delete(CUcontext context, void *key)
{
    LOCK;
    if (!context) context = current_context();
    Context *c = context_of(s, context);
    if (!c) return CUDA_ERROR_INVALID_HANDLE;
    c->cls.erase(reinterpret_cast<std::uintptr_t>(key));
    return CUDA_SUCCESS;
}

CUresult PXVK_CUDAAPI dark_cls_get(void **output, CUcontext context, void *key)
{
    if (!output) return CUDA_ERROR_INVALID_VALUE;
    LOCK;
    if (!context) context = current_context();
    Context *c = context_of(s, context);
    if (!c) return CUDA_ERROR_INVALID_HANDLE;
    const auto found = c->cls.find(reinterpret_cast<std::uintptr_t>(key));
    if (found == c->cls.end()) return CUDA_ERROR_INVALID_HANDLE;
    *output = found->second.value;
    return CUDA_SUCCESS;
}

CUresult PXVK_CUDAAPI dark_context_create(CUcontext *context, unsigned int flags, CUdevice device)
{
    return cuCtxCreate_v2(context, flags, device);
}

CUresult PXVK_CUDAAPI dark_heap_alloc(const void **output, size_t first, size_t second)
{
    if (!output) return CUDA_ERROR_INVALID_VALUE;
    auto *record = new (std::nothrow) size_t[2];
    if (!record) return CUDA_ERROR_OUT_OF_MEMORY;
    record[0] = first;
    record[1] = second;
    *output = record;
    return CUDA_SUCCESS;
}

CUresult PXVK_CUDAAPI dark_heap_free(const void *opaque, size_t *second)
{
    if (!opaque) return CUDA_ERROR_INVALID_VALUE;
    const auto *record = static_cast<const size_t *>(opaque);
    if (second) *second = record[1];
    delete[] record;
    return CUDA_SUCCESS;
}

} // namespace

extern "C" BOOL WINAPI DllMain(HINSTANCE module, DWORD reason, LPVOID)
{
    if (reason == DLL_PROCESS_ATTACH) {
        g_module = module;
        // Settings first: the loader reads PXVK_CHILDREN and PXVK_NVAPI.
        pxvk::settings::load_files(module);
        // No DisableThreadLibraryCalls: the statically linked CRT frees
        // thread_local state (the context stack) on thread detach.
        pxvk::runtime::install_driver_redirect(module);
    } else if (reason == DLL_PROCESS_DETACH) {
        pxvk::runtime::remove_driver_redirect();
    }
    return TRUE;
}

void pxvk_log_unsupported(const char *name)
{
    State &s = state();
    std::lock_guard<std::recursive_mutex> lock(s.mutex);
    static std::set<std::string> logged;
    if (logged.insert(name).second) s.log.write("unsupported call %s", name);
}
