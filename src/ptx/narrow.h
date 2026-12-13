// 64-bit integers for a compiler whose addresses are 32-bit.
#pragma once

#include "ptx.h"

namespace pxvk::ptx {

// Rewrites a function's 64-bit integer registers. A register whose upper half
// cannot affect the result becomes 32-bit: pxvk's device pointers are 32-bit
// heap offsets, and most 64-bit arithmetic only computes addresses. The others
// stay 64-bit when native_int64 is set, and otherwise become pairs of 32-bit
// registers, so that the kernel needs no shaderInt64. See docs/64-bit.md.
//
// Throws Error, without native_int64, for an instruction that has no 32-bit
// version here.
Function narrow_int64(const Function &function, bool native_int64);

} // namespace pxvk::ptx
