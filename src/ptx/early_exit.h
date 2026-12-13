// Threads that return before a barrier other threads still wait at.
//
// CUDA's bar.sync waits only for threads that have not exited, so kernels
// return early on the threads they do not need (`if (tid >= count) return;`)
// and synchronize the rest. Vulkan requires every invocation to execute every
// barrier: NVIDIA's hardware tolerates the difference, Intel's hangs.
#pragma once

#include "ptx.h"

namespace pxvk::ptx {

enum class EarlyExit {
    none,      // no thread can exit before a barrier on its own
    kept,      // rewritten: exited threads stay, idle, until the last barrier
    unhandled, // it can, but the kernel's shape is not supported: unchanged
};

// Rewrites `function` in place. A thread that would return early clears a
// "live" predicate instead and follows the others to the last barrier without
// accessing memory. It takes the branches that lead to barriers the way they
// do because those must depend only on values equal across the workgroup;
// anything else is unhandled.
EarlyExit keep_exited_threads(Function &function);

} // namespace pxvk::ptx
