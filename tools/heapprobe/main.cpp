// pxvk-heapprobe: how much Vulkan memory of one type a 32-bit process can
// allocate, and what each allocation does to the process's address space.
//
//   pxvk-heapprobe [--device N] [--type N] [--step MiB] [--2gb] [--nofill]
//
// Lists the devices, heaps and memory types, then tests one type (default:
// the first host-visible, uncached type on the largest heap that is not
// device-local, i.e. the system heap of an integrated GPU):
//   single      growing single blocks, each freed before the next
//   cumulative  64 MiB blocks kept until allocation fails (at most 4 GiB)
//   growth      hold X, then allocate X + X/4 beside it, as the CUDA heap
//               grows (the old buffer stays allocated during the copy)
// Each block is bound to a buffer and filled by the GPU. The tool is
// large-address-aware; --2gb reserves everything above 2 GiB first, which
// is what a process without that flag sees.
#define PSAPI_VERSION 2 // GetProcessMemoryInfo from kernel32, not psapi.dll
#include <volk.h>
#include <windows.h>
#include <psapi.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr std::uint64_t MiB = 1ull << 20;

struct AddressSpace {
    std::uint64_t largest_free = 0, total_free = 0, private_bytes = 0;
};

AddressSpace address_space()
{
    AddressSpace r;
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    auto *p = static_cast<char *>(si.lpMinimumApplicationAddress);
    auto *end = static_cast<char *>(si.lpMaximumApplicationAddress);
    MEMORY_BASIC_INFORMATION m;
    while (p < end && VirtualQuery(p, &m, sizeof m)) {
        if (m.State == MEM_FREE) {
            r.total_free += m.RegionSize;
            if (m.RegionSize > r.largest_free) r.largest_free = m.RegionSize;
        }
        p = static_cast<char *>(m.BaseAddress) + m.RegionSize;
    }
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = sizeof pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&pmc), sizeof pmc))
        r.private_bytes = pmc.PrivateUsage;
    return r;
}

void print_address_space(const char *when)
{
    const AddressSpace a = address_space();
    std::printf("  %-22s largest free %5llu MiB, total free %5llu MiB, private %5llu MiB\n", when,
                static_cast<unsigned long long>(a.largest_free / MiB),
                static_cast<unsigned long long>(a.total_free / MiB),
                static_cast<unsigned long long>(a.private_bytes / MiB));
}

long long mib_delta(std::uint64_t after, std::uint64_t before)
{
    return (static_cast<long long>(after) - static_cast<long long>(before)) / static_cast<long long>(MiB);
}

// Reserve every free region above 2 GiB, as a process without
// /LARGEADDRESSAWARE cannot use them.
void reserve_upper_half()
{
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    auto *p = reinterpret_cast<char *>(0x80000000u);
    auto *end = static_cast<char *>(si.lpMaximumApplicationAddress);
    MEMORY_BASIC_INFORMATION m;
    while (p < end && VirtualQuery(p, &m, sizeof m)) {
        if (m.State == MEM_FREE) VirtualAlloc(m.BaseAddress, m.RegionSize, MEM_RESERVE, PAGE_NOACCESS);
        p = static_cast<char *>(m.BaseAddress) + m.RegionSize;
    }
}

void print_flags(VkMemoryPropertyFlags flags)
{
    static const char *names[] = {"DEVICE_LOCAL", "HOST_VISIBLE", "HOST_COHERENT", "HOST_CACHED", "LAZY",
                                  "PROTECTED", "DEVICE_COHERENT_AMD", "DEVICE_UNCACHED_AMD"};
    bool first = true;
    for (int i = 0; i < 8; ++i)
        if (flags & (1u << i)) {
            std::printf("%s%s", first ? "" : "|", names[i]);
            first = false;
        }
    if (first) std::printf("0");
}

struct Probe {
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    std::uint32_t type = 0;
    bool fill = true;

    struct Block {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
    };

    // Buffer usage as for the CUDA heap.
    VkResult allocate(std::uint64_t size, Block &b)
    {
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = size;
        info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkResult r = vkCreateBuffer(device, &info, nullptr, &b.buffer);
        if (r != VK_SUCCESS) return r;
        VkMemoryRequirements requirements;
        vkGetBufferMemoryRequirements(device, b.buffer, &requirements);
        if (!(requirements.memoryTypeBits & (1u << type))) {
            std::printf("memory type %u cannot back a storage buffer\n", type);
            std::exit(1);
        }
        VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        alloc.allocationSize = requirements.size;
        alloc.memoryTypeIndex = type;
        r = vkAllocateMemory(device, &alloc, nullptr, &b.memory);
        if (r != VK_SUCCESS) {
            release(b);
            return r;
        }
        vkBindBufferMemory(device, b.buffer, b.memory, 0);
        if (fill) {
            VkCommandBufferAllocateInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            cbi.commandPool = pool;
            cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cbi.commandBufferCount = 1;
            VkCommandBuffer cb;
            vkAllocateCommandBuffers(device, &cbi, &cb);
            VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            vkBeginCommandBuffer(cb, &begin);
            vkCmdFillBuffer(cb, b.buffer, 0, VK_WHOLE_SIZE, 0);
            vkEndCommandBuffer(cb);
            VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &cb;
            r = vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE);
            if (r == VK_SUCCESS) r = vkQueueWaitIdle(queue);
            vkFreeCommandBuffers(device, pool, 1, &cb);
            if (r != VK_SUCCESS) std::printf("  fill failed (VkResult %d)\n", r);
        }
        return VK_SUCCESS;
    }

    void release(Block &b)
    {
        if (b.buffer) vkDestroyBuffer(device, b.buffer, nullptr);
        if (b.memory) vkFreeMemory(device, b.memory, nullptr);
        b = {};
    }

    void single(std::uint64_t step)
    {
        std::printf("\n[single] growing single blocks, each freed before the next\n");
        std::uint64_t largest = 0;
        for (std::uint64_t size = step; size <= (4ull << 30); size += step) {
            const AddressSpace before = address_space();
            Block b;
            const VkResult r = allocate(size, b);
            const AddressSpace after = address_space();
            if (r != VK_SUCCESS) {
                std::printf("  %5llu MiB: failed (VkResult %d), largest free before %llu MiB\n",
                            static_cast<unsigned long long>(size / MiB), r,
                            static_cast<unsigned long long>(before.largest_free / MiB));
                break;
            }
            std::printf("  %5llu MiB: ok; largest free %5llu -> %5llu MiB, total free %+lld MiB, private %+lld MiB\n",
                        static_cast<unsigned long long>(size / MiB),
                        static_cast<unsigned long long>(before.largest_free / MiB),
                        static_cast<unsigned long long>(after.largest_free / MiB),
                        mib_delta(after.total_free, before.total_free),
                        mib_delta(after.private_bytes, before.private_bytes));
            largest = size;
            release(b);
        }
        std::printf("  largest single block: %llu MiB\n", static_cast<unsigned long long>(largest / MiB));
    }

    void cumulative()
    {
        std::printf("\n[cumulative] 64 MiB blocks kept until allocation fails\n");
        std::vector<Block> kept;
        VkResult r = VK_SUCCESS;
        while (kept.size() < 64) {
            Block b;
            r = allocate(64 * MiB, b);
            if (r != VK_SUCCESS) break;
            kept.push_back(b);
        }
        if (r != VK_SUCCESS) std::printf("  block %u failed (VkResult %d)\n", static_cast<unsigned>(kept.size()) + 1, r);
        std::printf("  held %u MiB\n", static_cast<unsigned>(kept.size()) * 64);
        print_address_space("while held:");
        for (Block &b : kept) release(b);
        print_address_space("after freeing:");
    }

    void growth()
    {
        std::printf("\n[growth] hold X, then allocate X + X/4 beside it\n");
        for (std::uint64_t x = 64 * MiB; x <= (2ull << 30); x += 64 * MiB) {
            Block old_heap, new_heap;
            if (allocate(x, old_heap) != VK_SUCCESS) {
                std::printf("  X = %llu MiB: X alone failed\n", static_cast<unsigned long long>(x / MiB));
                break;
            }
            const AddressSpace holding = address_space();
            const VkResult r = allocate(x + x / 4, new_heap);
            std::printf("  X = %5llu MiB -> %5llu MiB: %s (largest free while holding X: %llu MiB)\n",
                        static_cast<unsigned long long>(x / MiB), static_cast<unsigned long long>((x + x / 4) / MiB),
                        r == VK_SUCCESS ? "ok" : "failed", static_cast<unsigned long long>(holding.largest_free / MiB));
            release(new_heap);
            release(old_heap);
            if (r != VK_SUCCESS) break;
        }
    }
};

} // namespace

int main(int argc, char **argv)
{
    int device_index = -1, type_index = -1;
    std::uint64_t step = 64 * MiB;
    bool two_gb = false, fill = true;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--device") && i + 1 < argc) device_index = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--type") && i + 1 < argc) type_index = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--step") && i + 1 < argc) step = std::strtoull(argv[++i], nullptr, 10) * MiB;
        else if (!std::strcmp(argv[i], "--2gb")) two_gb = true;
        else if (!std::strcmp(argv[i], "--nofill")) fill = false;
        else {
            std::printf("usage: pxvk-heapprobe [--device N] [--type N] [--step MiB] [--2gb] [--nofill]\n");
            return 2;
        }
    }
    if (step == 0) step = 64 * MiB;
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (two_gb) reserve_upper_half();

    SYSTEM_INFO si;
    GetSystemInfo(&si);
    std::printf("%u-bit process, address space ends at %p%s\n", static_cast<unsigned>(sizeof(void *) * 8),
                si.lpMaximumApplicationAddress, two_gb ? " (above 2 GiB reserved: --2gb)" : "");
    print_address_space("start:");

    if (volkInitialize() != VK_SUCCESS) {
        std::printf("no Vulkan loader (vulkan-1.dll)\n");
        return 1;
    }
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "pxvk-heapprobe";
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo instance_info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instance_info.pApplicationInfo = &app;
    VkInstance instance;
    if (vkCreateInstance(&instance_info, nullptr, &instance) != VK_SUCCESS) {
        std::printf("vkCreateInstance failed\n");
        return 1;
    }
    volkLoadInstance(instance);

    std::uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance, &count, nullptr);
    std::vector<VkPhysicalDevice> physical(count);
    vkEnumeratePhysicalDevices(instance, &count, physical.data());
    VkPhysicalDevice chosen = VK_NULL_HANDLE;
    for (std::uint32_t i = 0; i < count; ++i) {
        VkPhysicalDeviceDriverProperties driver{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
        VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        vkGetPhysicalDeviceProperties(physical[i], &props.properties);
        if (props.properties.apiVersion >= VK_API_VERSION_1_2) {
            props.pNext = &driver;
            vkGetPhysicalDeviceProperties2(physical[i], &props);
        }
        const bool integrated = props.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
        std::printf("device %u: %s (%s), driver %s %s\n", i, props.properties.deviceName,
                    integrated ? "integrated" : "not integrated", driver.driverName, driver.driverInfo);
        if (device_index == static_cast<int>(i) || (device_index < 0 && !chosen && integrated)) chosen = physical[i];
    }
    if (!chosen) {
        std::printf("no integrated GPU; choose one with --device\n");
        return 1;
    }

    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 memory2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
    memory2.pNext = &budget;
    vkGetPhysicalDeviceMemoryProperties2(chosen, &memory2);
    const VkPhysicalDeviceMemoryProperties &memory = memory2.memoryProperties;
    for (std::uint32_t h = 0; h < memory.memoryHeapCount; ++h)
        std::printf("heap %u: %llu MiB (budget %llu MiB)%s\n", h,
                    static_cast<unsigned long long>(memory.memoryHeaps[h].size / MiB),
                    static_cast<unsigned long long>(budget.heapBudget[h] / MiB),
                    memory.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT ? " DEVICE_LOCAL" : "");
    for (std::uint32_t t = 0; t < memory.memoryTypeCount; ++t) {
        std::printf("type %2u: heap %u, ", t, memory.memoryTypes[t].heapIndex);
        print_flags(memory.memoryTypes[t].propertyFlags);
        std::printf("\n");
    }
    if (type_index < 0) {
        const VkMemoryPropertyFlags avoid = VK_MEMORY_PROPERTY_HOST_CACHED_BIT |
                                            VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD |
                                            VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD;
        std::uint64_t largest = 0;
        for (std::uint32_t t = 0; t < memory.memoryTypeCount; ++t) {
            const VkMemoryType &type = memory.memoryTypes[t];
            const VkMemoryHeap &heap = memory.memoryHeaps[type.heapIndex];
            if ((heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) || !(type.propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ||
                (type.propertyFlags & avoid))
                continue;
            if (heap.size > largest) {
                largest = heap.size;
                type_index = static_cast<int>(t);
            }
        }
        if (type_index < 0) {
            std::printf("no host-visible type outside device-local heaps; choose one with --type\n");
            return 1;
        }
    }
    if (static_cast<std::uint32_t>(type_index) >= memory.memoryTypeCount) {
        std::printf("no memory type %d\n", type_index);
        return 1;
    }

    std::uint32_t family_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(chosen, &family_count, nullptr);
    std::vector<VkQueueFamilyProperties> families(family_count);
    vkGetPhysicalDeviceQueueFamilyProperties(chosen, &family_count, families.data());
    std::uint32_t family = 0;
    while (family < family_count && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++family;
    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queue_info.queueFamilyIndex = family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;
    VkDeviceCreateInfo device_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    Probe probe;
    probe.type = static_cast<std::uint32_t>(type_index);
    probe.fill = fill;
    if (vkCreateDevice(chosen, &device_info, nullptr, &probe.device) != VK_SUCCESS) {
        std::printf("vkCreateDevice failed\n");
        return 1;
    }
    volkLoadDevice(probe.device);
    vkGetDeviceQueue(probe.device, family, 0, &probe.queue);
    VkCommandPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool_info.queueFamilyIndex = family;
    vkCreateCommandPool(probe.device, &pool_info, nullptr, &probe.pool);

    std::printf("\ntesting type %d (heap %u)%s\n", type_index, memory.memoryTypes[type_index].heapIndex,
                fill ? "" : ", no GPU fill");
    print_address_space("after vkCreateDevice:");
    probe.single(step);
    probe.cumulative();
    probe.growth();

    vkDestroyCommandPool(probe.device, probe.pool, nullptr);
    vkDestroyDevice(probe.device, nullptr);
    vkDestroyInstance(instance, nullptr);
    return 0;
}
