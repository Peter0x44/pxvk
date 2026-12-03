#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "device.h"

#include <volk.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <map>

namespace pxvk::vk {

namespace {

constexpr VkDeviceSize kLaunchRange = 4096;        // bound UBO range per dispatch
constexpr VkDeviceSize kLaunchRingBytes = 1u << 20;
constexpr VkDeviceSize kStagingInitialBytes = 16u << 20;
constexpr std::uint32_t kMaxTimedDispatches = 4096;
constexpr std::uint32_t kSpecHeapBase = 4;
// Usage of the CUDA heap buffer (Device::ensure_heap).
constexpr VkBufferUsageFlags kHeapUsage =
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void *mapped = nullptr;
    bool coherent = true; // false: invalidate before the host reads (see invalidate())
    std::uint32_t memory_type = 0;
};

// All variables are described in docs/environment.md.
std::string env(const char *name)
{
    const char *value = std::getenv(name);
    return value ? std::string(value) : std::string();
}

// A switch is on when set to anything but empty, 0, off, false or no.
bool env_switch(const char *name)
{
    const std::string value = env(name);
    for (const char *off : {"", "0", "off", "false", "no"})
        if (_stricmp(value.c_str(), off) == 0) return false;
    return true;
}

std::string vk_error(const char *what, VkResult result)
{
    return std::string(what) + " failed (VkResult " + std::to_string(static_cast<int>(result)) + ")";
}

} // namespace

struct HostBuffer {
    Buffer buffer;
};

struct Shader {
    VkShaderModule module = VK_NULL_HANDLE;
    std::uint32_t launch_block_bytes = 0;
    bool warp_synchronous = false;
    bool shared_in_storage = false;
    std::map<std::vector<std::uint32_t>, VkPipeline> pipelines;
};

struct Device::Impl {
    Capabilities caps;
    VkInstance instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE; // PXVK_VALIDATION
    std::function<void(const std::string &)> message_sink;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    std::uint32_t family = 0;
    VkPhysicalDeviceMemoryProperties memory_properties{};
    // CUDA heap in system memory (see initialize): the memory types of that
    // Vulkan heap, and those of them the host does not cache. 0: the heap is
    // device-local.
    std::uint32_t heap_types = 0, heap_uncached_types = 0;
    VkPhysicalDeviceLimits limits{};
    std::uint32_t timestamp_valid_bits = 0;
    float timestamp_period = 1.0f;

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    bool recording = false;
    std::uint32_t commands = 0;

    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkPipelineCache pipeline_cache = VK_NULL_HANDLE;

    Buffer heap, staging, readback, launch, scratch;
    Buffer dummy; // split heap: target of windows past the heap end (see update_descriptors)
    VkDeviceSize staging_head = 0, launch_head = 0;
    std::uint32_t heap_base = 0;

    std::vector<std::unique_ptr<Shader>> shaders;
    Stats stats;

    bool timing = false;
    bool pipeline_stats = false; // PXVK_PIPELINE_STATS: print driver statistics per pipeline
    VkQueryPool queries = VK_NULL_HANDLE;
    std::uint32_t timed = 0;
    std::vector<double> times;
    std::vector<const char *> timed_labels;
    std::vector<bool> timed_dispatches; // which timed operations are dispatches (for `times`)
    // Ranges of non-coherent host memory that GPU copies in the current batch
    // write; invalidated once its fence signals (submit_and_wait).
    std::vector<VkMappedMemoryRange> pending_invalidates;
    std::map<std::string, KernelTime> profile;

    // ---- buffers ------------------------------------------------------------
    // The first type with `required` and `preferred | best`, else the first
    // with `required` and `preferred`, else the first with `required`.
    int find_memory(std::uint32_t bits, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred,
                    VkMemoryPropertyFlags best = 0) const
    {
        int fallback = -1, good = -1;
        for (std::uint32_t i = 0; i < memory_properties.memoryTypeCount; ++i) {
            if (!(bits & (1u << i))) continue;
            const VkMemoryPropertyFlags flags = memory_properties.memoryTypes[i].propertyFlags;
            if ((flags & required) != required) continue;
            if ((flags & (preferred | best)) == (preferred | best)) return static_cast<int>(i);
            if (good < 0 && (flags & preferred) == preferred) good = static_cast<int>(i);
            if (fallback < 0) fallback = static_cast<int>(i);
        }
        return good >= 0 ? good : fallback;
    }

    // Only memory types in `types` (a bit per type index) are considered.
    bool create_buffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags required,
                       VkMemoryPropertyFlags preferred, Buffer &out, std::string &error,
                       VkMemoryPropertyFlags best = 0, std::uint32_t types = ~0u)
    {
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = size;
        info.usage = usage;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkResult r = vkCreateBuffer(device, &info, nullptr, &out.buffer);
        if (r != VK_SUCCESS) {
            error = vk_error("vkCreateBuffer", r);
            return false;
        }
        VkMemoryRequirements requirements;
        vkGetBufferMemoryRequirements(device, out.buffer, &requirements);
        const int type = find_memory(requirements.memoryTypeBits & types, required, preferred, best);
        if (type < 0) {
            error = "no suitable Vulkan memory type";
            destroy(out);
            return false;
        }
        VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        alloc.allocationSize = requirements.size;
        alloc.memoryTypeIndex = static_cast<std::uint32_t>(type);
        r = vkAllocateMemory(device, &alloc, nullptr, &out.memory);
        if (r != VK_SUCCESS) {
            error = vk_error("vkAllocateMemory", r);
            destroy(out);
            return false;
        }
        vkBindBufferMemory(device, out.buffer, out.memory, 0);
        out.coherent = (memory_properties.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
        out.memory_type = static_cast<std::uint32_t>(type);
        if (required & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
            r = vkMapMemory(device, out.memory, 0, VK_WHOLE_SIZE, 0, &out.mapped);
            if (r != VK_SUCCESS) {
                error = vk_error("vkMapMemory", r);
                destroy(out);
                return false;
            }
        }
        out.size = size;
        return true;
    }

    // [offset, offset + bytes) of a mapped buffer, widened to whole
    // nonCoherentAtomSize units and kept inside the allocation. Flushes and
    // invalidates cover only such ranges: on non-coherent iGPUs they write
    // back and drop CPU cache lines one by one, and buffers keep their
    // largest size.
    VkMappedMemoryRange mapped_range(const Buffer &b, VkDeviceSize offset, VkDeviceSize bytes) const
    {
        const VkDeviceSize atom = std::max<VkDeviceSize>(limits.nonCoherentAtomSize, 1);
        const VkDeviceSize first = offset / atom * atom;
        const VkDeviceSize end = (offset + bytes + atom - 1) / atom * atom;
        VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        range.memory = b.memory;
        range.offset = first;
        range.size = end >= b.size ? VK_WHOLE_SIZE : end - first;
        return range;
    }

    // Makes device writes to part of a non-coherent buffer visible to the host.
    void invalidate(const Buffer &b, VkDeviceSize offset, VkDeviceSize bytes)
    {
        if (b.coherent || !b.mapped || bytes == 0) return;
        const VkMappedMemoryRange range = mapped_range(b, offset, bytes);
        vkInvalidateMappedMemoryRanges(device, 1, &range);
    }

    // Makes host writes to part of a non-coherent buffer visible to the device,
    // and leaves no dirty CPU cache lines that could later be written back over
    // what the device writes there.
    void flush(const Buffer &b, VkDeviceSize offset, VkDeviceSize bytes)
    {
        if (b.coherent || !b.mapped || bytes == 0) return;
        const VkMappedMemoryRange range = mapped_range(b, offset, bytes);
        vkFlushMappedMemoryRanges(device, 1, &range);
    }

    void destroy(Buffer &b)
    {
        if (b.buffer) vkDestroyBuffer(device, b.buffer, nullptr);
        if (b.memory) vkFreeMemory(device, b.memory, nullptr);
        b = {};
    }

    void update_descriptors()
    {
        VkDescriptorBufferInfo infos[5]{};
        VkWriteDescriptorSet writes[5]{};
        // Split heap: binding 0 holds one window per 2^shift bytes, plus one
        // more that shaders clamp out-of-range indices to. That one and the
        // windows past the end of the current heap see a small dummy buffer,
        // so stray accesses never touch live data (robustBufferAccess keeps
        // them inside it). Bindings 1-2, unused, see the first window.
        const VkDeviceSize window = caps.heap_windows ? VkDeviceSize{1} << caps.heap_window_shift : 0;
        std::vector<VkDescriptorBufferInfo> windows(caps.heap_windows ? caps.heap_windows + 1 : 0);
        for (std::uint32_t w = 0; w < windows.size(); ++w) {
            const VkDeviceSize offset = VkDeviceSize{w} * window;
            windows[w] = w < caps.heap_windows && offset < heap.size
                             ? VkDescriptorBufferInfo{heap.buffer, offset, std::min(window, heap.size - offset)}
                             : VkDescriptorBufferInfo{dummy.buffer, 0, VK_WHOLE_SIZE};
        }
        for (std::uint32_t i = 0; i < 5; ++i) {
            infos[i].buffer = i < 3 ? heap.buffer : i == 3 ? launch.buffer : scratch.buffer;
            infos[i].offset = 0;
            infos[i].range = i == 3 ? kLaunchRange : i < 3 && window ? std::min(window, heap.size) : VK_WHOLE_SIZE;
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType =
                i == 3 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        if (caps.heap_windows) {
            writes[0].descriptorCount = caps.heap_windows + 1;
            writes[0].pBufferInfo = windows.data();
        }
        if (heap.buffer) vkUpdateDescriptorSets(device, 5, writes, 0, nullptr);
    }

    // ---- command batching ---------------------------------------------------
    void begin()
    {
        if (recording) return;
        VkCommandBufferBeginInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &info);
        if (timing && queries) vkCmdResetQueryPool(cmd, queries, 0, kMaxTimedDispatches * 2);
        recording = true;
        commands = 0;
        timed = 0;
        timed_labels.clear();
        timed_dispatches.clear();
    }

    // Serializes every command against all previous ones (CUDA stream order).
    void barrier()
    {
        begin();
        if (commands++ == 0) return;
        VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                          VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                          VK_ACCESS_UNIFORM_READ_BIT;
        const VkPipelineStageFlags stages =
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
        vkCmdPipelineBarrier(cmd, stages, stages, 0, 1, &b, 0, nullptr, 0, nullptr);
    }

    // After a failed submission the batch is lost: start the next one from
    // empty rings (otherwise the next staging allocation can run past the
    // end of the mapped staging buffer). The command pool is reset when the
    // batch never reached the GPU, so begin() can record into it again.
    void abandon_batch(bool reset_pool)
    {
        if (reset_pool) vkResetCommandPool(device, pool, 0);
        staging_head = 0;
        launch_head = 0;
        pending_invalidates.clear();
        timed = 0;
        timed_labels.clear();
        timed_dispatches.clear();
    }

    bool submit_and_wait(std::string &error)
    {
        if (!recording) return true;
        // Make every write of the batch visible to the host.
        VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        host.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0, nullptr, 0, nullptr);
        vkEndCommandBuffer(cmd);
        recording = false;
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        VkResult r = vkQueueSubmit(queue, 1, &submit, fence);
        if (r != VK_SUCCESS) {
            error = vk_error("vkQueueSubmit", r);
            abandon_batch(true);
            return false;
        }
        ++stats.submits;
        LARGE_INTEGER wait_start, wait_end, frequency;
        QueryPerformanceCounter(&wait_start);
        r = vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
        QueryPerformanceCounter(&wait_end);
        QueryPerformanceFrequency(&frequency);
        stats.wait_ms += double(wait_end.QuadPart - wait_start.QuadPart) * 1000.0 / double(frequency.QuadPart);
        if (r != VK_SUCCESS) {
            // The device is lost; the work may still be pending, so the pool
            // is not reset, but nothing will write the rings any more.
            error = vk_error("vkWaitForFences", r);
            abandon_batch(false);
            return false;
        }
        vkResetFences(device, 1, &fence);
        vkResetCommandPool(device, pool, 0);
        staging_head = 0;
        launch_head = 0;
        if (!pending_invalidates.empty()) {
            vkInvalidateMappedMemoryRanges(device, static_cast<std::uint32_t>(pending_invalidates.size()),
                                           pending_invalidates.data());
            pending_invalidates.clear();
        }
        if (timing && queries && timed) {
            std::vector<std::uint64_t> values(timed * 2);
            vkGetQueryPoolResults(device, queries, 0, timed * 2, values.size() * 8, values.data(), 8,
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            times.clear();
            for (std::uint32_t i = 0; i < timed; ++i) {
                const double ms = static_cast<double>(values[2 * i + 1] - values[2 * i]) * timestamp_period * 1e-6;
                if (timed_dispatches[i]) times.push_back(ms);
                KernelTime &k = profile[timed_labels[i] ? timed_labels[i] : "?"];
                ++k.count;
                k.total_ms += ms;
            }
        }
        return true;
    }

    // GPU timing (PXVK_PROFILE, pxvk-warptest) of one recorded operation:
    // time_begin() before its commands, time_end() after them. Both
    // timestamps wait for everything recorded before them. Without that a
    // TOP_OF_PIPE start timestamp is written while earlier work still runs
    // (the barrier between operations covers only compute and transfer), and
    // the operation is charged for its predecessor's tail. NVIDIA's driver
    // (620.73.04 on Linux, 621.01 on Windows) also writes a BOTTOM_OF_PIPE
    // timestamp after a dispatch once its last workgroup has started, not
    // finished; execution-only and compute-to-compute barriers do not stop
    // that, a memory barrier to the host stage does. Only recorded when
    // timing, so normal runs are unaffected.
    bool time_begin()
    {
        if (!timing || !timestamp_valid_bits) return false;
        if (!queries) {
            VkQueryPoolCreateInfo q{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            q.queryType = VK_QUERY_TYPE_TIMESTAMP;
            q.queryCount = kMaxTimedDispatches * 2;
            if (vkCreateQueryPool(device, &q, nullptr, &queries) != VK_SUCCESS) {
                queries = VK_NULL_HANDLE;
                return false;
            }
            vkCmdResetQueryPool(cmd, queries, 0, kMaxTimedDispatches * 2);
        }
        if (timed >= kMaxTimedDispatches) return false;
        wait_before_timestamp();
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, timed * 2);
        return true;
    }

    // `label` is kept by pointer and must outlive the device.
    void time_end(const char *label, bool is_dispatch)
    {
        wait_before_timestamp();
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, timed * 2 + 1);
        timed_labels.push_back(label);
        timed_dispatches.push_back(is_dispatch);
        ++timed;
    }

    void wait_before_timestamp()
    {
        VkMemoryBarrier done{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        done.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        done.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &done, 0, nullptr, 0, nullptr);
    }

    // Reserves host-visible staging space, flushing the batch if it is full.
    bool staging_alloc(VkDeviceSize bytes, VkDeviceSize &offset, std::string &error)
    {
        bytes = (bytes + 15) & ~VkDeviceSize(15);
        if (staging_head + bytes > staging.size) {
            if (!submit_and_wait(error)) return false;
            if (bytes > staging.size) {
                destroy(staging);
                VkDeviceSize size = kStagingInitialBytes;
                while (size < bytes) size *= 2;
                if (!create_buffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                   0, staging, error))
                    return false;
            }
        }
        offset = staging_head;
        staging_head += bytes;
        return true;
    }

    // Shared memory is a specialization constant, so every distinct size is
    // a separate pipeline. Applications such as PhysX cloth vary the dynamic
    // size from frame to frame; rounding up to power-of-two buckets bounds
    // the number of pipelines per kernel (extra shared memory is harmless).
    std::uint32_t shared_words(const Shader &shader, std::uint32_t bytes) const
    {
        bytes = std::max<std::uint32_t>(bytes, 4);
        std::uint32_t bucket = 1024;
        while (bucket < bytes) bucket *= 2;
        if (!shader.shared_in_storage && bucket > caps.max_shared_bytes)
            bucket = std::max<std::uint32_t>(bytes, std::min<std::uint32_t>(caps.max_shared_bytes, (bytes + 4095) & ~4095u));
        return bucket / 4;
    }

    void print_pipeline_stats(VkPipeline pipeline, const DispatchShape &shape)
    {
        VkPipelineInfoKHR pipeline_info{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};
        pipeline_info.pipeline = pipeline;
        std::uint32_t count = 0;
        vkGetPipelineExecutablePropertiesKHR(device, &pipeline_info, &count, nullptr);
        std::vector<VkPipelineExecutablePropertiesKHR> executables(count, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
        vkGetPipelineExecutablePropertiesKHR(device, &pipeline_info, &count, executables.data());
        for (std::uint32_t i = 0; i < count; ++i) {
            std::fprintf(stderr, "pipeline stats (block %ux%ux%u) %s:", shape.block[0], shape.block[1], shape.block[2],
                         executables[i].name);
            VkPipelineExecutableInfoKHR executable{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
            executable.pipeline = pipeline;
            executable.executableIndex = i;
            std::uint32_t n = 0;
            vkGetPipelineExecutableStatisticsKHR(device, &executable, &n, nullptr);
            std::vector<VkPipelineExecutableStatisticKHR> list(n, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
            vkGetPipelineExecutableStatisticsKHR(device, &executable, &n, list.data());
            for (const auto &stat : list) {
                switch (stat.format) {
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR: std::fprintf(stderr, " %s=%u", stat.name, stat.value.b32); break;
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR: std::fprintf(stderr, " %s=%lld", stat.name, static_cast<long long>(stat.value.i64)); break;
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR: std::fprintf(stderr, " %s=%llu", stat.name, static_cast<unsigned long long>(stat.value.u64)); break;
                default: std::fprintf(stderr, " %s=%g", stat.name, stat.value.f64); break;
                }
            }
            std::fprintf(stderr, "\n");
        }
    }

    VkPipeline pipeline(Shader &shader, const DispatchShape &shape, std::string &error)
    {
        const std::uint32_t words = shared_words(shader, shape.shared_bytes);
        std::vector<std::uint32_t> key{shape.block[0], shape.block[1], shape.block[2], words, heap_base};
        auto found = shader.pipelines.find(key);
        if (found != shader.pipelines.end()) return found->second;

        std::vector<VkSpecializationMapEntry> entries;
        std::vector<std::uint32_t> data;
        auto add = [&](std::uint32_t id, std::uint32_t value) {
            entries.push_back({id, static_cast<std::uint32_t>(data.size() * 4), 4});
            data.push_back(value);
        };
        add(0, shape.block[0]);
        add(1, shape.block[1]);
        add(2, shape.block[2]);
        add(3, words);
        add(kSpecHeapBase, heap_base);
        VkSpecializationInfo spec{};
        spec.mapEntryCount = static_cast<std::uint32_t>(entries.size());
        spec.pMapEntries = entries.data();
        spec.dataSize = data.size() * 4;
        spec.pData = data.data();

        VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        info.stage.module = shader.module;
        info.stage.pName = "main";
        info.stage.pSpecializationInfo = &spec;
        info.layout = pipeline_layout;
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT subgroup{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT};
        if ((shader.warp_synchronous || caps.forced_subgroup_size) && caps.subgroup_control) {
            // Warp-synchronous PTX needs 32-lane subgroups that are fully
            // populated, exactly like a CUDA warp (or wider ones holding
            // whole warps). PXVK_SUBGROUP_SIZE applies to every kernel.
            const std::uint32_t size = caps.warp_subgroup_size;
            const std::uint64_t threads = std::uint64_t{shape.block[0]} * shape.block[1] * shape.block[2];
            if (threads > std::uint64_t{size} * caps.max_workgroup_subgroups) {
                error = "block of " + std::to_string(threads) + " threads exceeds the device's " +
                        std::to_string(caps.max_workgroup_subgroups) + " subgroups per workgroup";
                return VK_NULL_HANDLE;
            }
            subgroup.requiredSubgroupSize = size;
            info.stage.pNext = &subgroup;
            if (shape.block[0] % size == 0)
                info.stage.flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT;
        }
        if (pipeline_stats) info.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
        VkPipeline result = VK_NULL_HANDLE;
        LARGE_INTEGER create_start, create_end, frequency;
        QueryPerformanceCounter(&create_start);
        const VkResult r = vkCreateComputePipelines(device, pipeline_cache, 1, &info, nullptr, &result);
        QueryPerformanceCounter(&create_end);
        QueryPerformanceFrequency(&frequency);
        stats.pipeline_ms += double(create_end.QuadPart - create_start.QuadPart) * 1000.0 / double(frequency.QuadPart);
        if (r != VK_SUCCESS) {
            error = vk_error("vkCreateComputePipelines", r);
            return VK_NULL_HANDLE;
        }
        ++stats.pipelines;
        if (pipeline_stats) print_pipeline_stats(result, shape);
        shader.pipelines.emplace(std::move(key), result);
        return result;
    }
};

Device::Device() : impl_(new Impl) {}
Device::~Device() { shutdown(); }

void Device::set_message_sink(std::function<void(const std::string &)> sink) { impl_->message_sink = std::move(sink); }

namespace {

constexpr const char *kValidationLayer = "VK_LAYER_KHRONOS_validation";

VKAPI_ATTR VkBool32 VKAPI_CALL validation_message(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                                  VkDebugUtilsMessageTypeFlagsEXT,
                                                  const VkDebugUtilsMessengerCallbackDataEXT *data, void *user)
{
    const auto *sink = static_cast<const std::function<void(const std::string &)> *>(user);
    std::string text = severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT ? "error" : "warning";
    if (data->pMessageIdName) text += std::string(" ") + data->pMessageIdName;
    text += std::string(": ") + (data->pMessage ? data->pMessage : "");
    for (char &c : text)
        if (c == '\n' || c == '\r') c = ' ';
    if (*sink) (*sink)(text);
    else std::fprintf(stderr, "vulkan validation %s\n", text.c_str());
    return VK_FALSE;
}

// PXVK_VALIDATION also finds a validation layer placed next to this module
// (nvcuda.dll, or a tool's executable): its folder is appended to
// VK_ADD_LAYER_PATH, which the loader reads when it scans for layers.
void add_own_folder_to_layer_path()
{
    HMODULE self = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(&add_own_folder_to_layer_path), &self))
        return;
    wchar_t path[MAX_PATH];
    const DWORD length = GetModuleFileNameW(self, path, MAX_PATH);
    if (length == 0 || length >= MAX_PATH) return;
    std::wstring folder(path, length);
    folder.erase(folder.find_last_of(L"\\/"));
    std::wstring value = folder;
    wchar_t existing[4096];
    const DWORD n = GetEnvironmentVariableW(L"VK_ADD_LAYER_PATH", existing, 4096);
    if (n != 0 && n < 4096) value = std::wstring(existing, n) + L";" + folder;
    SetEnvironmentVariableW(L"VK_ADD_LAYER_PATH", value.c_str());
}

} // namespace

std::vector<std::string> Device::enumerate(std::string &error)
{
    std::vector<std::string> out;
    if (volkInitialize() != VK_SUCCESS) {
        error = "Vulkan loader is unavailable";
        return out;
    }
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    info.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    if (vkCreateInstance(&info, nullptr, &instance) != VK_SUCCESS) {
        error = "vkCreateInstance failed";
        return out;
    }
    volkLoadInstanceOnly(instance);
    std::uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance, &count, nullptr);
    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(instance, &count, devices.data());
    for (std::uint32_t i = 0; i < count; ++i) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(devices[i], &p);
        out.push_back(std::to_string(i) + ": " + p.deviceName);
    }
    vkDestroyInstance(instance, nullptr);
    return out;
}

bool Device::initialize(const std::string &selector, std::string &error)
{
    if (selector.empty()) return initialize(-1, error);
    std::string enumerate_error;
    const std::vector<std::string> names = enumerate(enumerate_error);
    // A selector that matches nothing is reported with the devices that exist.
    auto fail = [&](const std::string &message) {
        error = message + "; available devices:";
        for (const std::string &name : names) error += " \"" + name + "\""; // "index: name"
        if (names.empty()) error += " none";
        return false;
    };
    bool numeric = true;
    for (char c : selector) numeric = numeric && c >= '0' && c <= '9';
    if (numeric) {
        if (std::strtoul(selector.c_str(), nullptr, 10) >= names.size())
            return fail("PXVK_DEVICE index " + selector + " is out of range");
        return initialize(std::atoi(selector.c_str()), error);
    }
    auto lower = [](std::string text) {
        for (char &c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return text;
    };
    for (std::size_t i = 0; i < names.size(); ++i)
        if (lower(names[i]).find(lower(selector)) != std::string::npos) return initialize(static_cast<int>(i), error);
    return fail("no Vulkan device matches PXVK_DEVICE=\"" + selector + "\"");
}

bool Device::initialize(int index, std::string &error)
{
    Impl &d = *impl_;
    if (d.device) return true;
    if (volkInitialize() != VK_SUCCESS) {
        error = "Vulkan loader is unavailable";
        return false;
    }
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "pxvk";
    app.pEngineName = "pxvk";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo instance_info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instance_info.pApplicationInfo = &app;

    // PXVK_VALIDATION: the Khronos validation layer with synchronization
    // validation, its messages through VK_EXT_debug_utils to the sink.
    std::vector<const char *> layers, instance_extensions;
    const VkBool32 vk_true = VK_TRUE;
    VkLayerSettingEXT sync_setting{kValidationLayer, "validate_sync", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &vk_true};
    VkLayerSettingsCreateInfoEXT layer_settings{VK_STRUCTURE_TYPE_LAYER_SETTINGS_CREATE_INFO_EXT};
    bool debug_utils = false;
    if (env_switch("PXVK_VALIDATION")) {
        add_own_folder_to_layer_path();
        std::uint32_t n = 0;
        vkEnumerateInstanceLayerProperties(&n, nullptr);
        std::vector<VkLayerProperties> available(n);
        vkEnumerateInstanceLayerProperties(&n, available.data());
        const bool found = std::any_of(available.begin(), available.end(), [](const VkLayerProperties &l) {
            return std::strcmp(l.layerName, kValidationLayer) == 0;
        });
        if (!found) {
            d.caps.validation = "requested, but VK_LAYER_KHRONOS_validation was not found (place a 32-bit layer "
                                "next to nvcuda.dll or set VK_ADD_LAYER_PATH)";
        } else {
            layers.push_back(kValidationLayer);
            n = 0;
            vkEnumerateInstanceExtensionProperties(kValidationLayer, &n, nullptr);
            std::vector<VkExtensionProperties> extensions(n);
            vkEnumerateInstanceExtensionProperties(kValidationLayer, &n, extensions.data());
            auto provides = [&](const char *name) {
                return std::any_of(extensions.begin(), extensions.end(),
                                   [&](const VkExtensionProperties &e) { return std::strcmp(e.extensionName, name) == 0; });
            };
            debug_utils = provides(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
            if (debug_utils) instance_extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
            const bool settings = provides(VK_EXT_LAYER_SETTINGS_EXTENSION_NAME);
            if (settings) {
                instance_extensions.push_back(VK_EXT_LAYER_SETTINGS_EXTENSION_NAME);
                layer_settings.settingCount = 1;
                layer_settings.pSettings = &sync_setting;
                instance_info.pNext = &layer_settings;
            }
            d.caps.validation = settings ? "on" : "on (without synchronization validation: no VK_EXT_layer_settings)";
        }
        instance_info.enabledLayerCount = static_cast<std::uint32_t>(layers.size());
        instance_info.ppEnabledLayerNames = layers.data();
        instance_info.enabledExtensionCount = static_cast<std::uint32_t>(instance_extensions.size());
        instance_info.ppEnabledExtensionNames = instance_extensions.data();
    }
    VkResult r = vkCreateInstance(&instance_info, nullptr, &d.instance);
    if (r != VK_SUCCESS) {
        error = vk_error("vkCreateInstance", r);
        return false;
    }
    volkLoadInstance(d.instance);
    if (debug_utils) {
        VkDebugUtilsMessengerCreateInfoEXT messenger_info{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
        messenger_info.messageSeverity =
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        messenger_info.messageType =
            VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT;
        messenger_info.pfnUserCallback = validation_message;
        messenger_info.pUserData = &d.message_sink;
        vkCreateDebugUtilsMessengerEXT(d.instance, &messenger_info, nullptr, &d.messenger);
    }

    std::uint32_t count = 0;
    vkEnumeratePhysicalDevices(d.instance, &count, nullptr);
    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(d.instance, &count, devices.data());
    if (count == 0) {
        error = "no Vulkan devices";
        return false;
    }
    if (index >= static_cast<int>(count)) {
        error = "Vulkan device index out of range";
        return false;
    }
    if (index < 0) {
        index = 0;
        for (std::uint32_t i = 0; i < count; ++i) {
            VkPhysicalDeviceProperties p;
            vkGetPhysicalDeviceProperties(devices[i], &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                index = static_cast<int>(i);
                break;
            }
        }
    }
    d.physical = devices[static_cast<std::size_t>(index)];

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(d.physical, &props);
    if (props.apiVersion < VK_API_VERSION_1_1) {
        error = "pxvk requires Vulkan 1.1";
        return false;
    }
    d.limits = props.limits;
    d.timestamp_period = props.limits.timestampPeriod;
    Capabilities &c = d.caps;
    c.name = props.deviceName;
    c.vendor_id = props.vendorID;
    c.api_version = props.apiVersion;
    c.discrete = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    c.max_workgroup_invocations = props.limits.maxComputeWorkGroupInvocations;
    for (int i = 0; i < 3; ++i) {
        c.max_workgroup_size[i] = props.limits.maxComputeWorkGroupSize[i];
        c.max_workgroup_count[i] = props.limits.maxComputeWorkGroupCount[i];
    }
    c.max_shared_bytes = props.limits.maxComputeSharedMemorySize;
    // PXVK_MAX_SHARED lowers it, to test the storage-backed shared memory
    // variant on devices with more (e.g. 32768 on NVIDIA behaves like Intel).
    if (const std::string limit = env("PXVK_MAX_SHARED"); !limit.empty())
        c.max_shared_bytes = std::min<std::uint32_t>(
            c.max_shared_bytes, static_cast<std::uint32_t>(std::strtoul(limit.c_str(), nullptr, 10)));
    c.max_heap_bytes = props.limits.maxStorageBufferRange;
    {
        static const char digits[] = "0123456789abcdef";
        for (unsigned char byte : props.pipelineCacheUUID) {
            c.pipeline_cache_uuid.push_back(digits[byte >> 4]);
            c.pipeline_cache_uuid.push_back(digits[byte & 15]);
        }
    }

    std::uint32_t extension_count = 0;
    vkEnumerateDeviceExtensionProperties(d.physical, nullptr, &extension_count, nullptr);
    std::vector<VkExtensionProperties> extensions(extension_count);
    vkEnumerateDeviceExtensionProperties(d.physical, nullptr, &extension_count, extensions.data());
    auto has_extension = [&](const char *name) {
        for (const auto &e : extensions)
            if (std::strcmp(e.extensionName, name) == 0) return true;
        return false;
    };
    const bool api12 = props.apiVersion >= VK_API_VERSION_1_2;
    const bool api13 = props.apiVersion >= VK_API_VERSION_1_3;
    const bool float_controls = api12 || has_extension(VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME);
    const bool subgroup_ext = api13 || has_extension(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);

    VkPhysicalDeviceFloatControlsProperties float_props{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES};
    VkPhysicalDeviceSubgroupSizeControlProperties subgroup_props{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
    VkPhysicalDeviceSubgroupProperties subgroup_basic{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceMaintenance3Properties maintenance3{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES};
    VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props2.pNext = &subgroup_basic;
    subgroup_basic.pNext = &maintenance3;
    void **tail = &maintenance3.pNext;
    if (float_controls) {
        *tail = &float_props;
        tail = &float_props.pNext;
    }
    if (subgroup_ext) {
        *tail = &subgroup_props;
        tail = &subgroup_props.pNext;
    }
    VkPhysicalDeviceShaderSMBuiltinsPropertiesNV sm_props{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV};
    const bool sm_ext = has_extension(VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME);
    if (sm_ext) {
        *tail = &sm_props;
        tail = &sm_props.pNext;
    }
    // AMD's counterpart of the SM count is the compute-unit count: the active
    // ones (shader_core_properties2), else engines x arrays x CUs per array.
    VkPhysicalDeviceShaderCorePropertiesAMD amd_core{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_AMD};
    VkPhysicalDeviceShaderCoreProperties2AMD amd_core2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_2_AMD};
    const bool amd_core_ext = has_extension(VK_AMD_SHADER_CORE_PROPERTIES_EXTENSION_NAME);
    const bool amd_core2_ext = has_extension(VK_AMD_SHADER_CORE_PROPERTIES_2_EXTENSION_NAME);
    if (amd_core_ext) {
        *tail = &amd_core;
        tail = &amd_core.pNext;
    }
    if (amd_core2_ext) {
        *tail = &amd_core2;
        tail = &amd_core2.pNext;
    }
    vkGetPhysicalDeviceProperties2(d.physical, &props2);
    c.multiprocessor_count = sm_ext ? sm_props.shaderSMCount : 0;
    if (c.multiprocessor_count == 0 && amd_core2_ext) c.multiprocessor_count = amd_core2.activeComputeUnitCount;
    if (c.multiprocessor_count == 0 && amd_core_ext)
        c.multiprocessor_count = amd_core.shaderEngineCount * amd_core.shaderArraysPerEngineCount *
                                 amd_core.computeUnitsPerShaderArray;
    // PXVK_SM_COUNT overrides it, for comparing launch sizes (0: the persona's 16).
    if (const std::string sms = env("PXVK_SM_COUNT"); !sms.empty())
        c.multiprocessor_count = static_cast<std::uint32_t>(std::strtoul(sms.c_str(), nullptr, 10));
    c.subgroup_size = subgroup_basic.subgroupSize;
    c.min_subgroup_size = subgroup_ext ? subgroup_props.minSubgroupSize : subgroup_basic.subgroupSize;
    c.native_ftz = float_controls && float_props.shaderDenormFlushToZeroFloat32;
    c.preserve_denorm = float_controls && float_props.shaderDenormPreserveFloat32;
    c.preserve_nan = float_controls && float_props.shaderSignedZeroInfNanPreserveFloat32;

    VkPhysicalDeviceSubgroupSizeControlFeatures subgroup_features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES};
    VkPhysicalDeviceDescriptorIndexingFeatures indexing_features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES};
    const bool indexing_ext = api12 || has_extension(VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME);
    VkPhysicalDeviceFeatures2 features2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    void **feature_tail = &features2.pNext;
    if (subgroup_ext) {
        *feature_tail = &subgroup_features;
        feature_tail = &subgroup_features.pNext;
    }
    if (indexing_ext) {
        *feature_tail = &indexing_features;
        feature_tail = &indexing_features.pNext;
    }
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT atomic_float_features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
    const bool atomic_float_ext = has_extension(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
    if (atomic_float_ext) {
        *feature_tail = &atomic_float_features;
        feature_tail = &atomic_float_features.pNext;
    }
    VkPhysicalDeviceShaderClockFeaturesKHR clock_features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR};
    const bool clock_ext = has_extension(VK_KHR_SHADER_CLOCK_EXTENSION_NAME);
    if (clock_ext) {
        *feature_tail = &clock_features;
        feature_tail = &clock_features.pNext;
    }
    VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR reconvergence_features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR};
    const bool reconvergence_ext = has_extension(VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME);
    if (reconvergence_ext) *feature_tail = &reconvergence_features;
    vkGetPhysicalDeviceFeatures2(d.physical, &features2);
    c.maximal_reconvergence = reconvergence_ext && reconvergence_features.shaderMaximalReconvergence &&
                              !env_switch("PXVK_NO_MAXIMAL_RECONVERGENCE");
    c.float_atomic_add = atomic_float_ext && atomic_float_features.shaderBufferFloat32AtomicAdd &&
                         !env_switch("PXVK_NO_FLOAT_ATOMICS");
    c.shader_clock = clock_ext && clock_features.shaderSubgroupClock;
    c.subgroup_shuffle = (subgroup_basic.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                         (subgroup_basic.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT);
    c.subgroup_ballot = (subgroup_basic.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                        (subgroup_basic.supportedOperations & VK_SUBGROUP_FEATURE_BALLOT_BIT);
    c.int64 = features2.features.shaderInt64;
    c.max_workgroup_subgroups = subgroup_ext ? subgroup_props.maxComputeWorkgroupSubgroups : 0;
    const bool size_control = subgroup_ext && subgroup_features.subgroupSizeControl &&
                              subgroup_features.computeFullSubgroups &&
                              (subgroup_props.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT);
    auto can_require = [&](std::uint32_t size) {
        return size_control && subgroup_props.minSubgroupSize <= size && subgroup_props.maxSubgroupSize >= size;
    };
    // PXVK_SUBGROUP_SIZE=N runs every kernel in N-lane subgroups, for any
    // power of two the device can require: 64 puts two warps in each
    // subgroup (as on AMD GCN), below 32 warps are emulated (Intel offers 8
    // and 16). Unset, warp-synchronous kernels require 32 and the rest run
    // at the driver's choice.
    const std::string wanted = env("PXVK_SUBGROUP_SIZE");
    const unsigned long wanted_size = wanted.empty() ? 0 : std::strtoul(wanted.c_str(), nullptr, 10);
    const bool power_of_two = wanted_size != 0 && (wanted_size & (wanted_size - 1)) == 0;
    c.forced_subgroup_size = power_of_two && wanted_size <= 128 && can_require(static_cast<std::uint32_t>(wanted_size));
    c.warp_subgroup_size = c.forced_subgroup_size ? static_cast<std::uint32_t>(wanted_size) : 32;
    c.subgroup_control = can_require(c.warp_subgroup_size);

    vkGetPhysicalDeviceMemoryProperties(d.physical, &d.memory_properties);
    for (std::uint32_t i = 0; i < d.memory_properties.memoryHeapCount; ++i)
        if (d.memory_properties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
            c.device_local_bytes = std::max<std::uint64_t>(c.device_local_bytes, d.memory_properties.memoryHeaps[i].size);

    // The CUDA heap comes from device-local memory, up to three quarters of
    // it. Some drivers for integrated GPUs call only the BIOS carve-out
    // device-local and the rest of RAM a separate heap, which the GPU reaches
    // just as well (a Ryzen 7 4800H with AMD's 2020 driver: 256 MiB
    // device-local, 3518 MiB of system memory). There, or on any integrated
    // GPU with PXVK_HEAP_MEMORY=system, the CUDA heap comes from the largest
    // heap that is not device-local, up to half of it.
    std::uint64_t heap_budget = c.device_local_bytes * 3 / 4;
    if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
        const VkPhysicalDeviceMemoryProperties &m = d.memory_properties;
        int system = -1;
        for (std::uint32_t i = 0; i < m.memoryHeapCount; ++i)
            if (!(m.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) &&
                (system < 0 || m.memoryHeaps[i].size > m.memoryHeaps[system].size))
                system = static_cast<int>(i);
        const std::uint64_t system_bytes = system >= 0 ? m.memoryHeaps[system].size : 0;
        const bool forced = _stricmp(env("PXVK_HEAP_MEMORY").c_str(), "system") == 0;
        if (system >= 0 && (forced || (c.device_local_bytes < (1ull << 30) && system_bytes / 2 > heap_budget))) {
            for (std::uint32_t i = 0; i < m.memoryTypeCount; ++i) {
                if (m.memoryTypes[i].heapIndex != static_cast<std::uint32_t>(system)) continue;
                d.heap_types |= 1u << i;
                if (!(m.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT))
                    d.heap_uncached_types |= 1u << i;
            }
            if (d.heap_types) {
                c.heap_system_bytes = system_bytes;
                heap_budget = system_bytes / 2;
            }
        }
    }

    // Split heap only where a single storage-buffer descriptor cannot cover
    // what PhysX applications allocate (FluidMark alone asks for a 256 MB
    // GPU heap): a window per 2^shift bytes, selected per access.
    constexpr std::uint64_t kSplitBelow = 512ull << 20;
    const bool can_split = indexing_ext && indexing_features.shaderStorageBufferArrayNonUniformIndexing;
    if (props.limits.maxStorageBufferRange < kSplitBelow && props.limits.maxStorageBufferRange >= (1u << 20) &&
        can_split) {
        std::uint32_t shift = 20; // windows of at least 1 MiB
        while (shift < 30 && (2ull << shift) <= props.limits.maxStorageBufferRange) ++shift;
        std::uint64_t wanted = std::min<std::uint64_t>(heap_budget, 0xF0000000u);
        wanted = std::min<std::uint64_t>(wanted, maintenance3.maxMemoryAllocationSize);
        // Bindings 1, 2 and 4, plus the out-of-range window, also count.
        const std::uint64_t storage_slots = props.limits.maxPerStageDescriptorStorageBuffers > 4
                                                ? props.limits.maxPerStageDescriptorStorageBuffers - 4
                                                : 1;
        const std::uint64_t windows =
            std::min<std::uint64_t>({(wanted + (1ull << shift) - 1) >> shift, storage_slots, std::uint64_t{32}});
        if (windows >= 2) {
            c.heap_window_shift = shift;
            c.heap_windows = static_cast<std::uint32_t>(windows);
            c.max_heap_bytes = windows << shift;
        }
    }
    // One allocation, leaving headroom for the application's own rendering;
    // 32-bit device pointers end at 4 GiB, minus space for the guard region.
    const std::uint64_t range_limit = c.max_heap_bytes;
    const auto heap_limit = [&](std::uint64_t budget) {
        std::uint64_t limit = std::min<std::uint64_t>({range_limit, budget, 0xF0000000u});
        if (maintenance3.maxMemoryAllocationSize)
            limit = std::min<std::uint64_t>(limit, maintenance3.maxMemoryAllocationSize);
        return limit & ~std::uint64_t{3}; // vkCmdFillBuffer sizes are multiples of 4
    };
    c.max_heap_bytes = heap_limit(heap_budget);

    std::uint32_t family_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(d.physical, &family_count, nullptr);
    std::vector<VkQueueFamilyProperties> families(family_count);
    vkGetPhysicalDeviceQueueFamilyProperties(d.physical, &family_count, families.data());
    bool found_family = false;
    for (std::uint32_t i = 0; i < family_count && !found_family; ++i) {
        if (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            d.family = i;
            d.timestamp_valid_bits = families[i].timestampValidBits;
            found_family = true;
        }
    }
    if (!found_family) {
        error = "no compute queue";
        return false;
    }

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queue_info.queueFamilyIndex = d.family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;
    VkPhysicalDeviceFeatures2 enable{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    enable.features.robustBufferAccess = VK_TRUE;
    enable.features.shaderInt64 = c.int64 ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceSubgroupSizeControlFeatures enable_subgroup{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES};
    std::vector<const char *> enabled_extensions;
    if (c.subgroup_control) {
        enable_subgroup.subgroupSizeControl = VK_TRUE;
        enable_subgroup.computeFullSubgroups = VK_TRUE;
        enable.pNext = &enable_subgroup;
        if (!api13) enabled_extensions.push_back(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
    }
    if (float_controls && !api12) enabled_extensions.push_back(VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME);
    VkPhysicalDeviceDescriptorIndexingFeatures enable_indexing{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES};
    if (c.heap_windows != 0) {
        enable_indexing.shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
        enable_indexing.pNext = enable.pNext;
        enable.pNext = &enable_indexing;
        if (!api12) enabled_extensions.push_back(VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME);
    }
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT enable_atomic_float{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
    if (c.float_atomic_add) {
        enable_atomic_float.shaderBufferFloat32AtomicAdd = VK_TRUE;
        enable_atomic_float.pNext = enable.pNext;
        enable.pNext = &enable_atomic_float;
        enabled_extensions.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
    }
    VkPhysicalDeviceShaderClockFeaturesKHR enable_clock{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR};
    if (c.shader_clock) {
        enable_clock.shaderSubgroupClock = VK_TRUE;
        enable_clock.pNext = enable.pNext;
        enable.pNext = &enable_clock;
        enabled_extensions.push_back(VK_KHR_SHADER_CLOCK_EXTENSION_NAME);
    }
    VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR enable_reconvergence{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR};
    if (c.maximal_reconvergence) {
        enable_reconvergence.shaderMaximalReconvergence = VK_TRUE;
        enable_reconvergence.pNext = enable.pNext;
        enable.pNext = &enable_reconvergence;
        enabled_extensions.push_back(VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME);
    }
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR enable_executable_info{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
    const bool want_stats = env_switch("PXVK_PIPELINE_STATS");
    if (want_stats && has_extension(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME)) {
        d.pipeline_stats = true;
        enable_executable_info.pipelineExecutableInfo = VK_TRUE;
        enable_executable_info.pNext = enable.pNext;
        enable.pNext = &enable_executable_info;
        enabled_extensions.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
    }
    VkDeviceCreateInfo device_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    device_info.pNext = &enable;
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    device_info.enabledExtensionCount = static_cast<std::uint32_t>(enabled_extensions.size());
    device_info.ppEnabledExtensionNames = enabled_extensions.data();
    r = vkCreateDevice(d.physical, &device_info, nullptr, &d.device);
    if (r != VK_SUCCESS) {
        error = vk_error("vkCreateDevice", r);
        return false;
    }
    volkLoadDevice(d.device);
    vkGetDeviceQueue(d.device, d.family, 0, &d.queue);

    // A system-memory heap needs a type of that heap that the driver allows
    // for the heap buffer; buffers with the same usage allow the same types
    // whatever their size. Without one the heap stays device-local, with
    // device-local limits, rather than promising memory it cannot allocate.
    if (d.heap_types) {
        VkBufferCreateInfo probe_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        probe_info.size = 4;
        probe_info.usage = kHeapUsage;
        probe_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkBuffer probe = VK_NULL_HANDLE;
        std::uint32_t allowed = 0;
        if (vkCreateBuffer(d.device, &probe_info, nullptr, &probe) == VK_SUCCESS) {
            VkMemoryRequirements requirements;
            vkGetBufferMemoryRequirements(d.device, probe, &requirements);
            allowed = requirements.memoryTypeBits;
            vkDestroyBuffer(d.device, probe, nullptr);
        }
        d.heap_types &= allowed;
        d.heap_uncached_types &= allowed;
        if (!d.heap_types) {
            d.heap_uncached_types = 0;
            c.heap_system_bytes = 0;
            c.max_heap_bytes = heap_limit(c.device_local_bytes * 3 / 4);
        }
    }

    VkCommandPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    pool_info.queueFamilyIndex = d.family;
    vkCreateCommandPool(d.device, &pool_info, nullptr, &d.pool);
    VkCommandBufferAllocateInfo cmd_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cmd_info.commandPool = d.pool;
    cmd_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmd_info.commandBufferCount = 1;
    vkAllocateCommandBuffers(d.device, &cmd_info, &d.cmd);
    VkFenceCreateInfo fence_info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    vkCreateFence(d.device, &fence_info, nullptr, &d.fence);

    VkDescriptorSetLayoutBinding bindings[5]{};
    for (std::uint32_t i = 0; i < 5; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType =
            i == 3 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = i == 0 && c.heap_windows != 0 ? c.heap_windows + 1 : 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout_info.bindingCount = 5;
    layout_info.pBindings = bindings;
    vkCreateDescriptorSetLayout(d.device, &layout_info, nullptr, &d.set_layout);
    VkPipelineLayoutCreateInfo pipeline_layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pipeline_layout_info.setLayoutCount = 1;
    pipeline_layout_info.pSetLayouts = &d.set_layout;
    vkCreatePipelineLayout(d.device, &pipeline_layout_info, nullptr, &d.pipeline_layout);
    VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4 + c.heap_windows},
                                     {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1}};
    VkDescriptorPoolCreateInfo descriptor_pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    descriptor_pool_info.maxSets = 1;
    descriptor_pool_info.poolSizeCount = 2;
    descriptor_pool_info.pPoolSizes = sizes;
    vkCreateDescriptorPool(d.device, &descriptor_pool_info, nullptr, &d.descriptor_pool);
    VkDescriptorSetAllocateInfo set_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    set_info.descriptorPool = d.descriptor_pool;
    set_info.descriptorSetCount = 1;
    set_info.pSetLayouts = &d.set_layout;
    vkAllocateDescriptorSets(d.device, &set_info, &d.set);
    VkPipelineCacheCreateInfo cache_info{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    vkCreatePipelineCache(d.device, &cache_info, nullptr, &d.pipeline_cache);

    if (!d.create_buffer(kStagingInitialBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0,
                         d.staging, error))
        return false;
    // Launch blocks prefer device-local host-visible (BAR) memory.
    if (!d.create_buffer(kLaunchRingBytes + kLaunchRange, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, d.launch, error))
        return false;
    if (!d.create_buffer(64u << 10, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0,
                         d.scratch, error))
        return false;
    if (c.heap_windows != 0 &&
        !d.create_buffer(256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, d.dummy, error))
        return false;

    // On Windows, AMD's driver backs host-visible memory with pages in the
    // process, mapped or not, so a system-memory heap takes address space.
    // A 32-bit process has little: cap the heap at half the largest free
    // region left now, as growth needs the old and the new heap at once,
    // after 128 MiB for pinned memory and staging (Arkham Origins pins about
    // 60 MiB).
    if (sizeof(void *) == 4 && d.heap_types) {
        constexpr std::uint64_t kReserve = 128ull << 20;
        c.free_address_space = largest_free_address_space();
        const std::uint64_t cap = c.free_address_space > kReserve ? (c.free_address_space - kReserve) / 2 : 0;
        c.max_heap_bytes = std::min(c.max_heap_bytes, cap) & ~std::uint64_t{3};
    }
    return true;
}

std::uint64_t largest_free_address_space()
{
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    auto *p = static_cast<char *>(si.lpMinimumApplicationAddress);
    auto *end = static_cast<char *>(si.lpMaximumApplicationAddress);
    std::uint64_t largest = 0;
    MEMORY_BASIC_INFORMATION m;
    while (p < end && VirtualQuery(p, &m, sizeof m)) {
        if (m.State == MEM_FREE) largest = std::max<std::uint64_t>(largest, m.RegionSize);
        p = static_cast<char *>(m.BaseAddress) + m.RegionSize;
    }
    return largest;
}

void Device::shutdown()
{
    Impl &d = *impl_;
    if (!d.device) {
        if (d.messenger) vkDestroyDebugUtilsMessengerEXT(d.instance, d.messenger, nullptr);
        d.messenger = VK_NULL_HANDLE;
        if (d.instance) vkDestroyInstance(d.instance, nullptr);
        d.instance = VK_NULL_HANDLE;
        return;
    }
    std::string ignored;
    d.submit_and_wait(ignored);
    vkDeviceWaitIdle(d.device);
    for (auto &shader : d.shaders) {
        for (auto &p : shader->pipelines) vkDestroyPipeline(d.device, p.second, nullptr);
        vkDestroyShaderModule(d.device, shader->module, nullptr);
    }
    d.shaders.clear();
    d.destroy(d.heap);
    d.destroy(d.staging);
    d.destroy(d.readback);
    d.destroy(d.launch);
    d.destroy(d.scratch);
    d.destroy(d.dummy);
    if (d.queries) vkDestroyQueryPool(d.device, d.queries, nullptr);
    vkDestroyPipelineCache(d.device, d.pipeline_cache, nullptr);
    vkDestroyDescriptorPool(d.device, d.descriptor_pool, nullptr);
    vkDestroyPipelineLayout(d.device, d.pipeline_layout, nullptr);
    vkDestroyDescriptorSetLayout(d.device, d.set_layout, nullptr);
    vkDestroyFence(d.device, d.fence, nullptr);
    vkDestroyCommandPool(d.device, d.pool, nullptr);
    vkDestroyDevice(d.device, nullptr);
    if (d.messenger) vkDestroyDebugUtilsMessengerEXT(d.instance, d.messenger, nullptr);
    d.messenger = VK_NULL_HANDLE;
    vkDestroyInstance(d.instance, nullptr);
    d.device = VK_NULL_HANDLE;
    d.instance = VK_NULL_HANDLE;
}

const Capabilities &Device::caps() const { return impl_->caps; }
std::uint64_t Device::heap_size() const { return impl_->heap.size; }
std::uint32_t Device::heap_memory_type() const { return impl_->heap.memory_type; }
void Device::set_heap_base(std::uint32_t base) { impl_->heap_base = base; }
std::uint32_t Device::heap_base() const { return impl_->heap_base; }
const Stats &Device::stats() const { return impl_->stats; }

bool Device::ensure_heap(std::uint64_t bytes, std::string &error)
{
    Impl &d = *impl_;
    if (bytes <= d.heap.size) return true;
    if (bytes > d.caps.max_heap_bytes) {
        error = "CUDA heap exceeds the device's heap limit";
        return false;
    }
    // A Vulkan buffer cannot be resized: growing means a new buffer and a
    // copy. PhysX allocates one pool per context, so the heap grows once at
    // startup; size it to what is needed (in 64 KiB driver pages) rather
    // than doubling, which left half of FluidMark's 512 MiB heap unused.
    // Growth by small steps still adds at least a quarter, so an
    // application allocating piecemeal does not copy on every allocation.
    constexpr VkDeviceSize kPage = 64u << 10;
    const auto round = [&](VkDeviceSize n) {
        return std::min<VkDeviceSize>((n + kPage - 1) & ~(kPage - 1), d.caps.max_heap_bytes);
    };
    const VkDeviceSize needed = round(bytes);
    VkDeviceSize size = std::max(needed, round(d.heap.size + d.heap.size / 4));
    if (!d.submit_and_wait(error)) return false;
    // Device-local memory, or in system memory (see initialize) a type the
    // host does not cache, as the heap is never mapped and the GPU then need
    // not snoop CPU caches, else any type of that heap. initialize kept only
    // the types the driver allows for the heap buffer.
    const auto allocate = [&](VkDeviceSize n, Buffer &out) {
        if (!d.heap_types) return d.create_buffer(n, kHeapUsage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, out, error);
        return (d.heap_uncached_types && d.create_buffer(n, kHeapUsage, 0, 0, out, error, 0, d.heap_uncached_types)) ||
               d.create_buffer(n, kHeapUsage, 0, 0, out, error, 0, d.heap_types);
    };
    Buffer grown;
    if (!allocate(size, grown)) {
        // The old heap stays allocated during the copy; if the extra quarter
        // does not fit beside it, try exactly what is needed.
        if (needed >= size) return false;
        size = needed;
        if (!allocate(size, grown)) return false;
    }
    d.begin();
    if (d.heap.buffer) {
        VkBufferCopy region{0, 0, d.heap.size};
        vkCmdCopyBuffer(d.cmd, d.heap.buffer, grown.buffer, 1, &region);
        vkCmdFillBuffer(d.cmd, grown.buffer, d.heap.size, VK_WHOLE_SIZE, 0);
    } else {
        vkCmdFillBuffer(d.cmd, grown.buffer, 0, VK_WHOLE_SIZE, 0);
    }
    d.commands = 1;
    if (!d.submit_and_wait(error)) {
        d.destroy(grown);
        return false;
    }
    d.destroy(d.heap);
    d.heap = grown;
    d.update_descriptors();
    return true;
}

bool Device::upload(std::uint64_t offset, const void *data, std::size_t bytes, std::string &error)
{
    Impl &d = *impl_;
    if (offset + bytes > d.heap.size) {
        error = "upload outside the heap";
        return false;
    }
    const auto *source = static_cast<const unsigned char *>(data);
    while (bytes != 0) {
        const std::size_t chunk = std::min<std::size_t>(bytes, d.staging.size / 2);
        VkDeviceSize staged = 0;
        if (!d.staging_alloc(chunk, staged, error)) return false;
        std::memcpy(static_cast<unsigned char *>(d.staging.mapped) + staged, source, chunk);
        d.barrier();
        VkBufferCopy region{staged, offset, chunk};
        const bool timed = d.time_begin();
        vkCmdCopyBuffer(d.cmd, d.staging.buffer, d.heap.buffer, 1, &region);
        if (timed) d.time_end("[upload]", false);
        ++d.stats.uploads;
        d.stats.upload_bytes += chunk;
        source += chunk;
        offset += chunk;
        bytes -= chunk;
    }
    return true;
}

bool Device::fill(std::uint64_t offset, std::uint8_t value, std::size_t bytes, std::string &error)
{
    Impl &d = *impl_;
    if (offset + bytes > d.heap.size) {
        error = "fill outside the heap";
        return false;
    }
    // vkCmdFillBuffer needs 4-byte alignment; unaligned edges go through
    // staging.
    const std::uint64_t aligned_start = (offset + 3) & ~std::uint64_t(3);
    const std::uint64_t end = offset + bytes;
    const std::uint64_t aligned_end = end & ~std::uint64_t(3);
    if (aligned_start >= aligned_end) {
        std::vector<std::uint8_t> pattern(bytes, value);
        return upload(offset, pattern.data(), bytes, error);
    }
    if (aligned_start > offset) {
        std::uint8_t head[4] = {value, value, value, value};
        if (!upload(offset, head, static_cast<std::size_t>(aligned_start - offset), error)) return false;
    }
    d.barrier();
    const std::uint32_t word = value * 0x01010101u;
    const bool timed = d.time_begin();
    vkCmdFillBuffer(d.cmd, d.heap.buffer, aligned_start, aligned_end - aligned_start, word);
    if (timed) d.time_end("[fill]", false);
    if (end > aligned_end) {
        std::uint8_t tail[4] = {value, value, value, value};
        if (!upload(aligned_end, tail, static_cast<std::size_t>(end - aligned_end), error)) return false;
    }
    return true;
}

bool Device::fill32(std::uint64_t offset, std::uint32_t word, std::size_t count, std::string &error)
{
    Impl &d = *impl_;
    const std::uint64_t bytes = static_cast<std::uint64_t>(count) * 4;
    if ((offset & 3) != 0 || offset + bytes > d.heap.size) {
        error = "fill32 outside the heap or unaligned";
        return false;
    }
    if (count == 0) return true;
    d.barrier();
    const bool timed = d.time_begin();
    vkCmdFillBuffer(d.cmd, d.heap.buffer, offset, bytes, word);
    if (timed) d.time_end("[fill]", false);
    return true;
}

bool Device::copy(std::uint64_t dst, std::uint64_t src, std::size_t bytes, std::string &error)
{
    Impl &d = *impl_;
    if (dst + bytes > d.heap.size || src + bytes > d.heap.size) {
        error = "copy outside the heap";
        return false;
    }
    if (bytes == 0) return true;
    const bool overlap = dst < src + bytes && src < dst + bytes;
    if (overlap) {
        // Overlapping copies bounce through host memory to keep memmove semantics.
        std::vector<std::uint8_t> temp(bytes);
        return download(temp.data(), src, bytes, error) && upload(dst, temp.data(), bytes, error);
    }
    d.barrier();
    VkBufferCopy region{src, dst, bytes};
    const bool timed = d.time_begin();
    vkCmdCopyBuffer(d.cmd, d.heap.buffer, d.heap.buffer, 1, &region);
    if (timed) d.time_end("[copy]", false);
    return true;
}

bool Device::download(void *data, std::uint64_t offset, std::size_t bytes, std::string &error)
{
    Impl &d = *impl_;
    if (offset + bytes > d.heap.size) {
        error = "download outside the heap";
        return false;
    }
    if (bytes == 0) return true;
    if (d.readback.size < bytes) {
        if (!d.submit_and_wait(error)) return false;
        d.destroy(d.readback);
        VkDeviceSize size = 1u << 20;
        while (size < bytes) size *= 2;
        // Cached and coherent memory if there is any, else cached memory
        // (invalidated before each read), else any host-visible memory. CPU
        // reads from uncached (write-combined) memory are slow, about 120 MB/s
        // on ANV (Arrow Lake), which offers no type that is both cached and
        // coherent.
        if (!d.create_buffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                             VK_MEMORY_PROPERTY_HOST_CACHED_BIT, d.readback, error,
                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
            return false;
    }
    d.barrier();
    VkBufferCopy region{offset, 0, bytes};
    const bool timed = d.time_begin();
    vkCmdCopyBuffer(d.cmd, d.heap.buffer, d.readback.buffer, 1, &region);
    if (timed) d.time_end("[download]", false);
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(d.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &b, 0,
                         nullptr, 0, nullptr);
    if (!d.submit_and_wait(error)) return false;
    d.invalidate(d.readback, 0, bytes);
    std::memcpy(data, d.readback.mapped, bytes);
    ++d.stats.downloads;
    d.stats.download_bytes += bytes;
    return true;
}

HostBuffer *Device::allocate_host(std::size_t bytes, void **mapped, std::string &error)
{
    Impl &d = *impl_;
    auto host = std::make_unique<HostBuffer>();
    // Cached and coherent memory if there is any, else cached memory, else
    // any host-visible memory, as for the readback buffer: the host reads
    // pinned memory (PhysX's results after async copies, and pxvk's uploads
    // from it), and reads from uncached memory are slow (ANV on Arrow Lake).
    // GPU copies into non-coherent memory are flushed before and invalidated
    // after (copy_to_host); copies out of it are flushed (copy_from_host).
    if (!d.create_buffer(std::max<std::size_t>(bytes, 16),
                         VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, host->buffer, error,
                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
        return nullptr;
    *mapped = host->buffer.mapped;
    return host.release();
}

void Device::free_host(HostBuffer *buffer)
{
    if (buffer == nullptr) return;
    std::string ignored;
    impl_->submit_and_wait(ignored);
    impl_->destroy(buffer->buffer);
    delete buffer;
}

bool Device::copy_from_host(HostBuffer *buffer, std::uint64_t source, std::uint64_t heap_offset, std::size_t bytes,
                            std::string &error)
{
    Impl &d = *impl_;
    if (source + bytes > buffer->buffer.size || heap_offset + bytes > d.heap.size) {
        error = "pinned copy outside its buffers";
        return false;
    }
    if (bytes == 0) return true;
    d.flush(buffer->buffer, source, bytes);
    d.barrier();
    VkBufferCopy region{source, heap_offset, bytes};
    const bool timed = d.time_begin();
    vkCmdCopyBuffer(d.cmd, buffer->buffer.buffer, d.heap.buffer, 1, &region);
    if (timed) d.time_end("[pinned to device]", false);
    ++d.stats.uploads;
    d.stats.upload_bytes += bytes;
    return true;
}

bool Device::copy_to_host(HostBuffer *buffer, std::uint64_t destination, std::uint64_t heap_offset, std::size_t bytes,
                          std::string &error)
{
    Impl &d = *impl_;
    if (destination + bytes > buffer->buffer.size || heap_offset + bytes > d.heap.size) {
        error = "pinned copy outside its buffers";
        return false;
    }
    if (bytes == 0) return true;
    if (!buffer->buffer.coherent) {
        d.flush(buffer->buffer, destination, bytes);
        d.pending_invalidates.push_back(d.mapped_range(buffer->buffer, destination, bytes));
    }
    d.barrier();
    VkBufferCopy region{heap_offset, destination, bytes};
    const bool timed = d.time_begin();
    vkCmdCopyBuffer(d.cmd, d.heap.buffer, buffer->buffer.buffer, 1, &region);
    if (timed) d.time_end("[device to pinned]", false);
    ++d.stats.downloads;
    d.stats.download_bytes += bytes;
    return true;
}

bool Device::busy() const { return impl_->recording; }

Shader *Device::create_shader(const std::vector<std::uint32_t> &spirv, std::uint32_t launch_block_bytes,
                              bool warp_synchronous, bool shared_in_storage, std::string &error)
{
    Impl &d = *impl_;
    if (launch_block_bytes > kLaunchRange) {
        error = "kernel launch block exceeds 4096 bytes";
        return nullptr;
    }
    // Warp-synchronous PTX relies on 32 lanes running in lockstep. Wider
    // subgroups (64/128 lanes) contain whole warps; narrower ones that cannot
    // be forced to 32 would silently compute wrong results.
    // (Kernels compiled with CompileOptions::emulate_warps do not report
    // warp_synchronous.)
    if (warp_synchronous && d.caps.narrow_subgroups()) {
        error = "warp-synchronous kernel needs 32-lane subgroups, device may use " +
                std::to_string(d.caps.min_subgroup_size);
        return nullptr;
    }
    auto shader = std::make_unique<Shader>();
    VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    info.codeSize = spirv.size() * 4;
    info.pCode = spirv.data();
    const VkResult r = vkCreateShaderModule(d.device, &info, nullptr, &shader->module);
    if (r != VK_SUCCESS) {
        error = vk_error("vkCreateShaderModule", r);
        return nullptr;
    }
    shader->launch_block_bytes = launch_block_bytes;
    shader->warp_synchronous = warp_synchronous;
    shader->shared_in_storage = shared_in_storage;
    d.shaders.push_back(std::move(shader));
    return d.shaders.back().get();
}

bool Device::dispatch(Shader *shader, const DispatchShape &shape, const void *launch_block,
                      std::size_t launch_block_bytes, std::string &error, const char *label)
{
    Impl &d = *impl_;
    if (!d.heap.buffer) {
        error = "dispatch before any device memory exists";
        return false;
    }
    const std::uint64_t threads = std::uint64_t(shape.block[0]) * shape.block[1] * shape.block[2];
    for (int i = 0; i < 3; ++i) {
        if (shape.block[i] == 0 || shape.block[i] > d.caps.max_workgroup_size[i] || shape.grid[i] == 0 ||
            shape.grid[i] > d.caps.max_workgroup_count[i]) {
            error = "launch dimensions exceed device limits";
            return false;
        }
    }
    if (threads > d.caps.max_workgroup_invocations) {
        error = "block size exceeds maxComputeWorkGroupInvocations";
        return false;
    }
    if (shader->shared_in_storage) {
        const std::uint64_t groups = std::uint64_t(shape.grid[0]) * shape.grid[1] * shape.grid[2];
        const std::uint64_t needed = groups * d.shared_words(*shader, shape.shared_bytes) * 4;
        if (needed > d.scratch.size) {
            VkDeviceSize size = std::max<VkDeviceSize>(d.scratch.size, 64u << 10);
            while (size < needed) size *= 2;
            if (size > d.limits.maxStorageBufferRange) {
                error = "storage-backed shared memory exceeds maxStorageBufferRange";
                return false;
            }
            if (!d.submit_and_wait(error)) return false;
            // Create the new buffer first: on failure the old one stays valid.
            Buffer grown;
            if (!d.create_buffer(size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0,
                                 grown, error))
                return false;
            d.destroy(d.scratch);
            d.scratch = grown;
            d.update_descriptors();
        }
    } else if (shape.shared_bytes > d.caps.max_shared_bytes) {
        error = "shared memory exceeds maxComputeSharedMemorySize";
        return false;
    }
    if (launch_block_bytes > kLaunchRange) {
        error = "launch block too large";
        return false;
    }
    const VkPipeline pipeline = d.pipeline(*shader, shape, error);
    if (!pipeline) return false;

    const VkDeviceSize align = std::max<VkDeviceSize>(d.limits.minUniformBufferOffsetAlignment, 16);
    VkDeviceSize offset = (d.launch_head + align - 1) / align * align;
    if (offset + kLaunchRange > d.launch.size) {
        if (!d.submit_and_wait(error)) return false;
        offset = 0;
    }
    d.launch_head = offset + std::max<std::size_t>(launch_block_bytes, 16);
    std::memcpy(static_cast<unsigned char *>(d.launch.mapped) + offset, launch_block, launch_block_bytes);

    d.barrier();
    const bool time_this = d.time_begin();
    vkCmdBindPipeline(d.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    const std::uint32_t dynamic_offset = static_cast<std::uint32_t>(offset);
    vkCmdBindDescriptorSets(d.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d.pipeline_layout, 0, 1, &d.set, 1,
                            &dynamic_offset);
    vkCmdDispatch(d.cmd, shape.grid[0], shape.grid[1], shape.grid[2]);
    if (time_this) d.time_end(label, true);
    ++d.stats.dispatches;
    return true;
}

bool Device::synchronize(std::string &error) { return impl_->submit_and_wait(error); }

void Device::load_pipeline_cache(const std::string &path)
{
    Impl &d = *impl_;
    FILE *file = std::fopen(path.c_str(), "rb");
    if (!file) return;
    std::vector<char> data;
    char chunk[65536];
    for (std::size_t n; (n = std::fread(chunk, 1, sizeof(chunk), file)) > 0;) data.insert(data.end(), chunk, chunk + n);
    std::fclose(file);
    VkPipelineCacheCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    info.initialDataSize = data.size();
    info.pInitialData = data.data();
    VkPipelineCache cache = VK_NULL_HANDLE;
    if (vkCreatePipelineCache(d.device, &info, nullptr, &cache) == VK_SUCCESS) {
        vkDestroyPipelineCache(d.device, d.pipeline_cache, nullptr);
        d.pipeline_cache = cache;
    }
}

bool Device::save_pipeline_cache(const std::string &path)
{
    Impl &d = *impl_;
    std::size_t size = 0;
    if (vkGetPipelineCacheData(d.device, d.pipeline_cache, &size, nullptr) != VK_SUCCESS || size == 0) return false;
    std::vector<char> data(size);
    if (vkGetPipelineCacheData(d.device, d.pipeline_cache, &size, data.data()) != VK_SUCCESS) return false;
    const std::string temporary = path + ".tmp" + std::to_string(GetCurrentProcessId());
    FILE *file = std::fopen(temporary.c_str(), "wb");
    if (!file) return false;
    const bool written = std::fwrite(data.data(), 1, size, file) == size;
    std::fclose(file);
    if (!written || !MoveFileExA(temporary.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING)) {
        DeleteFileA(temporary.c_str());
        return false;
    }
    return true;
}

void Device::set_timing(bool enabled) { impl_->timing = enabled; }

const std::vector<double> &Device::last_dispatch_times() const { return impl_->times; }

std::vector<std::pair<std::string, KernelTime>> Device::take_profile()
{
    std::vector<std::pair<std::string, KernelTime>> out(impl_->profile.begin(), impl_->profile.end());
    impl_->profile.clear();
    return out;
}

} // namespace pxvk::vk
