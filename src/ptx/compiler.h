// PTX entry -> Vulkan compute SPIR-V.
//
// Modules may be .address_size 32 or 64; either way a device pointer is a
// 32-bit heap address, zero-extended in 64-bit modules (narrow.h).
//
// Shader interface (descriptor set 0), shared by every compiled kernel so the
// runtime can use one pipeline layout and one descriptor set:
//   binding 0  storage buffer  uint  heap[]   CUDA global memory (byte addr/4)
//   binding 1  storage buffer  uvec2 heap2[]  same buffer, 8-byte view
//   binding 2  storage buffer  uvec4 heap4[]  same buffer, 16-byte view
//   binding 4  storage buffer  uint  scratch[] storage-backed shared memory
//              (only with CompileOptions::shared_in_storage)
//   binding 3  uniform buffer  launch block (dynamic offset):
//                bytes [0, param_bytes)            packed kernel parameters
//                bytes [texture_table_offset, ...) per texref: {address,
//                                                   element count,
//                                                   components, 0}, or
//                                                   {array_object(), 0, 0}
//                bytes [symbol_table_offset, ...)  u32 CUDA address of each
//                                                   KernelInfo::symbols entry
// Specialization constants:
//   0,1,2  workgroup size x/y/z (%ntid)
//   3      shared memory size in 32-bit words (static + dynamic)
//   4      heap base: CUDA address of heap byte 0
#pragma once

#include "early_exit.h"
#include "ptx.h"

#include <cstdint>
#include <string>
#include <vector>

namespace pxvk::ptx {

constexpr std::uint32_t kSpecWorkgroupX = 0;
constexpr std::uint32_t kSpecSharedWords = 3;
constexpr std::uint32_t kSpecHeapBase = 4;
constexpr std::uint32_t kBindingHeap = 0;
constexpr std::uint32_t kBindingHeap2 = 1;
constexpr std::uint32_t kBindingHeap4 = 2;
constexpr std::uint32_t kBindingLaunch = 3;
constexpr std::uint32_t kBindingScratch = 4;
constexpr std::uint32_t kTextureEntryBytes = 16;

// A texture object (cuTexObjectCreate) on linear memory is a 64-bit value
// holding everything a kernel needs to fetch from it:
//   bits 0-31   CUDA address of element 0
//   bits 32-61  element count
//   bits 62-63  32-bit components per element, minus one
constexpr std::uint64_t texture_object(std::uint32_t address, std::uint32_t count, std::uint32_t components)
{
    return address | (static_cast<std::uint64_t>((count & 0x3fffffffu) | ((components - 1u) << 30)) << 32);
}

// A CUDA array is a run of rows in the heap, without padding between them. A
// texture or surface object on one is a 64-bit value too:
//   bits 0-2    log2 of the bytes per element
//   bit  3      components are half floats (otherwise 32-bit)
//   bits 4-5    components per element, minus one
//   bits 8-31   CUDA address of element (0, 0, 0), which is 256-aligned
//   bits 32-42  width, 43-53 height, 54-63 depth, in elements (at least 1)
// Every texture fetch is a point sample at unnormalised coordinates with a
// zero border.
constexpr std::uint32_t kArrayAlignment = 256;
constexpr std::uint32_t kArrayMaxWidth = 2047, kArrayMaxHeight = 2047, kArrayMaxDepth = 1023;
constexpr std::uint64_t array_object(std::uint32_t address, std::uint32_t width, std::uint32_t height,
                                     std::uint32_t depth, bool half_float, std::uint32_t components)
{
    const std::uint32_t bytes = components * (half_float ? 2u : 4u);
    const std::uint32_t log2 = bytes == 2 ? 1u : bytes == 4 ? 2u : bytes == 8 ? 3u : 4u;
    const std::uint32_t low = address | log2 | (half_float ? 8u : 0u) | (components - 1u) << 4;
    return low | static_cast<std::uint64_t>(width | height << 11 | depth << 22) << 32;
}

struct CompileOptions {
    // Device supports VK_KHR_shader_float_controls denormFlushToZero for
    // fp32; kernels whose float arithmetic is entirely .ftz then use the
    // native execution mode instead of per-operation emulation.
    bool native_ftz = false;
    // Ignore .ftz where it would be emulated (PXVK_NO_FTZ_EMULATION): faster
    // on drivers without native flush-to-zero (NVIDIA), but subnormals then
    // survive where the native driver flushes them, so results are not exact.
    bool no_ftz_emulation = false;
    // Device supports the DenormPreserve execution mode for fp32. Kernels not
    // using native flush-to-zero request it, so float instructions without
    // .ftz keep denormals as CUDA does (drivers may flush by default).
    bool preserve_denorm = false;
    // Device supports the SignedZeroInfNanPreserve execution mode for fp32.
    // Without it Vulkan lets drivers assume NaN/Inf never occur, which breaks
    // PTX unordered comparisons (setp.ltu etc.) on some drivers.
    bool preserve_nan = false;
    // Forbid fusing f32 mul+add into fma (PTX permits fusion unless a
    // rounding modifier is present). Mainly for numerical experiments.
    bool no_contraction = false;
    // Place CUDA shared memory in a storage buffer (binding 4) instead of
    // Workgroup memory: each workgroup uses words [linear_id * S, (linear_id
    // + 1) * S) where S is spec constant 3. For launches whose shared memory
    // exceeds the device's maxComputeSharedMemorySize.
    bool shared_in_storage = false;
    // The device cannot guarantee subgroups of at least 32 lanes (e.g.
    // lavapipe's 8). Warp-synchronous code (volatile shared stores) is then
    // emulated with workgroup barriers around each store; `if` arms that
    // contain such code are predicated so that every invocation reaches
    // the barriers. The kernel no longer needs a subgroup size.
    bool emulate_warps = false;
    // Device supports shaderInt64. Without it, 64-bit integers become pairs of
    // 32-bit ones (narrow.h); kernels with a 64-bit operation that has no such
    // version fail to compile.
    bool int64 = true;
    // Device supports VK_EXT_shader_atomic_float's shaderBufferFloat32AtomicAdd:
    // global atom/red.add.f32 use OpAtomicFAddEXT instead of a compare-and-swap
    // loop (not with a split heap; shared memory always uses the loop).
    bool float_atomic_add = false;
    // Device supports subgroup shuffles (VK_SUBGROUP_FEATURE_SHUFFLE_BIT):
    // kernels with shfl fail to compile without them.
    bool subgroup_shuffle = true;
    // Device supports subgroup ballots (VK_SUBGROUP_FEATURE_BALLOT_BIT):
    // kernels with vote.ballot fail to compile without them.
    bool subgroup_ballot = true;
    // How warp-synchronous code (volatile shared memory) is made to work
    // without lockstep, when warps are not emulated:
    // maximal = the kernel declares MaximallyReconvergesKHR (the device must
    //   enable VK_KHR_shader_maximal_reconvergence); subgroup control
    //   barriers around volatile shared stores and at the merge of every
    //   construct containing one, where all lanes that entered it have
    //   reconverged, plus fences before such loads. Defined by the Vulkan
    //   memory model;
    // fence = memory-only subgroup barriers around the stores and before the
    //   loads (valid in divergent code, but lanes are only kept in step by
    //   the hardware);
    // control = subgroup control barriers around the stores without
    //   maximal reconvergence, so which lanes they synchronize is up to the
    //   driver, plus the load fences (pxvk-warptest only: breaks on NVIDIA);
    // none = no barriers (pxvk-warptest only, to see what the hardware does
    //   by itself);
    // mode_only, no_merge_barriers, merges_only = maximal's pieces
    //   separately (pxvk-warptest only, to measure their cost): the
    //   execution mode with fences; the mode with control barriers at the
    //   stores but none at merges; control barriers at stores and merges
    //   without the mode.
    enum class WarpSync { fence, maximal, control, none, mode_only, no_merge_barriers, merges_only };
    WarpSync warp_sync = WarpSync::fence;
    // Device supports VK_KHR_shader_clock's shaderSubgroupClock: %clock reads
    // it (otherwise %clock is 0).
    bool shader_clock = false;
    // Split heap, for devices whose maxStorageBufferRange is smaller than
    // the CUDA heap: binding 0 is an array of heap_windows descriptors, each
    // covering 2^heap_window_shift bytes of the heap buffer, selected per
    // access by address (non-uniform descriptor indexing), plus one dummy
    // descriptor that out-of-range indices are clamped to. Vector accesses
    // become scalar ones and bindings 1-2 are unused. 0 = one descriptor.
    std::uint32_t heap_window_shift = 0;
    std::uint32_t heap_windows = 0;
};

struct KernelInfo {
    std::string name;
    std::uint32_t param_bytes = 0;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> params; // offset, size per parameter
    std::uint32_t texture_table_offset = 0;
    std::uint32_t symbol_table_offset = 0;
    std::uint32_t launch_block_bytes = 0;
    std::uint32_t static_shared_bytes = 0;
    bool uses_dynamic_shared = false;
    std::uint32_t local_bytes = 0;
    std::uint32_t maxntid[3] = {0, 0, 0};
    std::uint32_t reqntid[3] = {0, 0, 0};
    std::vector<std::string> symbols;  // module .global/.const variables used
    std::vector<std::string> textures; // texrefs used, in texture-table order
    bool uses_int64 = false;
    bool uses_barrier = false;
    // Kernel relies on warp-synchronous shared memory (volatile accesses);
    // the runtime should request a subgroup size of 32.
    bool warp_synchronous = false;
    // Compiled with CompileOptions::emulate_warps and contains warp-
    // synchronous code, which is emulated with workgroup barriers.
    bool warp_emulated = false;
    // Whether threads return before a barrier others wait at (early_exit.h).
    EarlyExit early_exit = EarlyExit::none;
};

struct CompiledKernel {
    std::vector<std::uint32_t> spirv;
    KernelInfo info;
};

CompiledKernel compile_kernel(const Module &module, const std::string &entry,
                              const CompileOptions &options = {});

} // namespace pxvk::ptx
