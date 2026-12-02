// Vulkan compute backend for pxvk.
//
// CUDA device memory is one storage buffer ("heap"), device-local except on
// integrated GPUs that call only a small carve-out device-local; a CUDA
// device pointer is heap_base + byte offset. Every operation (uploads,
// fills, copies, dispatches) is recorded into a single command batch in
// issue order with full barriers between commands, which preserves CUDA
// default-stream semantics. The batch is submitted only when the host needs
// results (download/synchronize) or a staging ring fills up.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace pxvk::vk {

struct Capabilities {
    std::string name;
    std::uint32_t vendor_id = 0;
    std::uint32_t api_version = 0;
    bool discrete = false;
    bool int64 = false;
    bool native_ftz = false;       // fp32 denormFlushToZero execution mode
    bool preserve_denorm = false;  // fp32 DenormPreserve execution mode
    bool preserve_nan = false;     // fp32 SignedZeroInfNanPreserve execution mode
    bool subgroup_control = false; // can require a subgroup size of warp_subgroup_size
    // Required for warp-synchronous kernels: 32, or the PXVK_SUBGROUP_SIZE
    // the device offers (then required for every kernel; below 32 warps are
    // emulated, see narrow_subgroups).
    std::uint32_t warp_subgroup_size = 32;
    bool forced_subgroup_size = false; // PXVK_SUBGROUP_SIZE in effect
    std::uint32_t subgroup_size = 0;
    // VK_EXT_shader_atomic_float buffer float32 atomic add (enabled; off with
    // PXVK_NO_FLOAT_ATOMICS).
    bool float_atomic_add = false;
    bool shader_clock = false; // VK_KHR_shader_clock subgroup clock (enabled)
    bool subgroup_shuffle = false; // VK_SUBGROUP_FEATURE_SHUFFLE_BIT in compute
    bool subgroup_ballot = false; // VK_SUBGROUP_FEATURE_BALLOT_BIT in compute
    // VK_KHR_shader_maximal_reconvergence (enabled; off with
    // PXVK_NO_MAXIMAL_RECONVERGENCE): warp-synchronous code gets subgroup
    // control barriers at reconvergence points instead of memory fences.
    bool maximal_reconvergence = false;
    std::uint32_t multiprocessor_count = 0; // NVIDIA SMs / AMD compute units, 0 if unknown (Intel)
    // PXVK_VALIDATION: "off", "on" (with synchronization validation), or why it could not be enabled.
    std::string validation = "off";
    std::uint32_t max_workgroup_subgroups = 0; // with subgroup_control, at warp_subgroup_size
    std::uint32_t min_subgroup_size = 0; // smallest size compute may run with (no size control)
    // Compute may run with subgroups narrower than a CUDA warp and cannot be
    // forced to 32: warp-synchronous code must be emulated (lavapipe: 8).
    // (Or PXVK_SUBGROUP_SIZE asked for fewer than 32.)
    bool narrow_subgroups() const
    {
        return warp_subgroup_size < 32 || (!subgroup_control && min_subgroup_size < 32);
    }
    std::uint32_t max_workgroup_invocations = 0;
    std::uint32_t max_workgroup_size[3] = {0, 0, 0};
    std::uint32_t max_workgroup_count[3] = {0, 0, 0};
    std::uint32_t max_shared_bytes = 0;
    // Largest CUDA heap pxvk allocates: the storage-buffer range (or the
    // split windows), at most 3/4 of device-local memory (half of
    // heap_system_bytes when set), one allocation.
    std::uint64_t max_heap_bytes = 0;
    // Size of the system-memory Vulkan heap the CUDA heap comes from
    // (integrated GPUs with under 1 GiB device-local, or
    // PXVK_HEAP_MEMORY=system); 0 when it is device-local.
    std::uint64_t heap_system_bytes = 0;
    // 32-bit processes with a system-memory heap: the largest free region of
    // address space when the device was created, which caps
    // max_heap_bytes (see initialize); 0 otherwise.
    std::uint64_t free_address_space = 0;
    // Split heap (ptx::CompileOptions::heap_window_shift): used only when
    // maxStorageBufferRange is below 512 MiB (lavapipe, most mobile drivers).
    // Shaders then see the heap as heap_windows descriptors of
    // 2^heap_window_shift bytes. 0 = one descriptor for the whole heap.
    std::uint32_t heap_window_shift = 0;
    std::uint32_t heap_windows = 0;
    std::uint64_t device_local_bytes = 0;
    std::string pipeline_cache_uuid; // hex; identifies compatible pipeline caches
};

struct Shader;
struct HostBuffer;

// Largest free region of this process's address space.
std::uint64_t largest_free_address_space();

struct DispatchShape {
    std::uint32_t grid[3] = {1, 1, 1};
    std::uint32_t block[3] = {1, 1, 1};
    std::uint32_t shared_bytes = 0; // static + dynamic
};

struct Stats {
    std::uint64_t submits = 0, dispatches = 0, uploads = 0, downloads = 0, pipelines = 0;
    std::uint64_t upload_bytes = 0, download_bytes = 0;
    double wait_ms = 0;           // host time blocked on fences
    double pipeline_ms = 0;       // host time creating pipelines
};

// GPU time per dispatch label, accumulated while timing is enabled.
struct KernelTime {
    std::uint64_t count = 0;
    double total_ms = 0;
};

class Device {
public:
    Device();
    ~Device();
    Device(const Device &) = delete;
    Device &operator=(const Device &) = delete;

    // Lists physical devices as "index: name".
    static std::vector<std::string> enumerate(std::string &error);

    // index < 0 picks the first discrete GPU, else the first GPU.
    bool initialize(int index, std::string &error);
    // Selects by case-insensitive device-name substring, or by index when the
    // text is a number; empty text means the default choice. Device order is
    // not stable across processes (the loader applies OS GPU preferences), so
    // names are the reliable way to pick a GPU.
    bool initialize(const std::string &selector, std::string &error);
    void shutdown();
    const Capabilities &caps() const;

    // Where Vulkan validation messages go (PXVK_VALIDATION); stderr without a
    // sink. Set before initialize.
    void set_message_sink(std::function<void(const std::string &)> sink);

    // Heap management. Growing preserves contents.
    bool ensure_heap(std::uint64_t bytes, std::string &error);
    std::uint64_t heap_size() const;
    std::uint32_t heap_memory_type() const; // Vulkan memory type index of the heap
    void set_heap_base(std::uint32_t base);
    std::uint32_t heap_base() const;

    // Recorded transfers on device addresses (heap_base relative handled
    // by the caller: offsets here are heap byte offsets).
    bool upload(std::uint64_t offset, const void *data, std::size_t bytes, std::string &error);
    bool fill(std::uint64_t offset, std::uint8_t value, std::size_t bytes, std::string &error);
    // count 32-bit words of value at a 4-byte aligned offset.
    bool fill32(std::uint64_t offset, std::uint32_t value, std::size_t count, std::string &error);
    bool copy(std::uint64_t dst, std::uint64_t src, std::size_t bytes, std::string &error);
    // Submits outstanding work, waits, and reads memory back.
    bool download(void *data, std::uint64_t offset, std::size_t bytes, std::string &error);

    // Host-visible, cached memory used for CUDA pinned allocations. Copies
    // between it and the heap are recorded like any other command, which
    // gives cuMemcpy*Async semantics without an intermediate memcpy.
    HostBuffer *allocate_host(std::size_t bytes, void **mapped, std::string &error);
    void free_host(HostBuffer *buffer); // synchronizes first
    bool copy_from_host(HostBuffer *buffer, std::uint64_t source, std::uint64_t heap_offset, std::size_t bytes,
                        std::string &error);
    bool copy_to_host(HostBuffer *buffer, std::uint64_t destination, std::uint64_t heap_offset, std::size_t bytes,
                      std::string &error);
    // True while recorded commands have not been submitted and completed.
    bool busy() const;

    Shader *create_shader(const std::vector<std::uint32_t> &spirv, std::uint32_t launch_block_bytes,
                          bool warp_synchronous, bool shared_in_storage, std::string &error);
    // `label` (kept by pointer, must outlive the device) names the dispatch
    // in GPU timing profiles.
    bool dispatch(Shader *shader, const DispatchShape &shape, const void *launch_block,
                  std::size_t launch_block_bytes, std::string &error, const char *label = nullptr);

    bool synchronize(std::string &error);

    // Persistent VkPipelineCache. load() must run before the first pipeline
    // is created; incompatible or corrupt data is ignored by the driver.
    void load_pipeline_cache(const std::string &path);
    bool save_pipeline_cache(const std::string &path);
    const Stats &stats() const;

    // Optional GPU timing of each dispatch (for profiling tools).
    void set_timing(bool enabled);
    // Durations in milliseconds of the dispatches of the last completed
    // batch, in issue order.
    const std::vector<double> &last_dispatch_times() const;
    // Accumulated GPU time per label since the last call (timing mode).
    std::vector<std::pair<std::string, KernelTime>> take_profile();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace pxvk::vk
