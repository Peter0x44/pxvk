// pxvk-opcheck: per-instruction differential testing, native CUDA vs pxvk.
//
//   pxvk-opcheck [--device N] [--count N] [--block N] [--filter substring]
//                [--no-contract] [--no-int64] [--cpu-reference]
//
// For every instruction variant in the table below a small PTX kernel is
// generated. Each thread reads a 16-byte input record (a, b, c, d words),
// applies the instruction and writes a 16-byte result record. The same
// kernel runs through the NVIDIA driver (PTX JIT) and through the pxvk
// compiler on Vulkan, and the outputs are compared bit for bit. Inputs mix
// random bit patterns, ordinary floats and special values.
//
// A 64-bit build uses the 64-bit driver and .address_size 64 kernels, and
// also runs the variants that need them (64-bit addresses, texture objects,
// CUDA arrays). For those with arrays, the arrays are compared as well.
//
// --no-int64 compiles as for a device without shaderInt64.
//
// --cpu-reference compares with a CPU implementation instead of the native
// driver, for the variants that have one (shfl, global float atomic add), so
// that they can be checked on machines without NVIDIA.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "compiler.h"
#include "device.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

// ---- minimal CUDA driver API --------------------------------------------
using CUresult = int;
using CUdevice = int;
using CUcontext = void *;
using CUmodule = void *;
using CUfunction = void *;
using CUdeviceptr = std::uintptr_t;

constexpr bool k64Bit = sizeof(void *) == 8;

// CUDA_RESOURCE_DESC for linear memory, and CUDA_TEXTURE_DESC (64-bit).
struct LinearResource {
    int type = 2; // CU_RESOURCE_TYPE_LINEAR
    std::uint64_t address;
    int format;
    unsigned channels;
    std::uint64_t bytes;
    int reserved[26] = {};
    unsigned flags = 0;
};
struct TextureDescription {
    int words[26] = {};
};
static_assert(!k64Bit || (sizeof(LinearResource) == 144 && offsetof(LinearResource, flags) == 136), "CUDA_RESOURCE_DESC");
constexpr int kFormatFloat = 0x20, kFormatHalf = 0x10, kFormatInt32 = 0x0a, kFormatUint32 = 0x03; // CUarray_format

// CUDA_RESOURCE_DESC for an array, CUDA_ARRAY3D_DESCRIPTOR and CUDA_MEMCPY3D
// (64-bit).
struct ArrayResource {
    int type = 0; // CU_RESOURCE_TYPE_ARRAY
    void *array;
    int reserved[32] = {};
};
struct ArrayDescriptor {
    std::size_t width, height, depth; // in elements; depth 0 is a 2D array
    int format;
    unsigned channels;
    unsigned flags;
};
struct Copy3DSide {
    std::size_t x = 0, y = 0, z = 0, lod = 0;
    unsigned type = 0;
    const void *host = nullptr;
    CUdeviceptr device = 0;
    void *array = nullptr;
    void *reserved = nullptr;
    std::size_t pitch = 0, height = 0;
};
struct Copy3D {
    Copy3DSide source, destination;
    std::size_t width_bytes, height, depth;
};
static_assert(!k64Bit || (sizeof(ArrayResource) == 144 && sizeof(Copy3D) == 200), "CUDA array structures");

struct Cuda {
    HMODULE dll = nullptr;
    CUresult(__stdcall *cuInit)(unsigned) = nullptr;
    CUresult(__stdcall *cuDeviceGet)(CUdevice *, int) = nullptr;
    CUresult(__stdcall *cuCtxCreate)(CUcontext *, unsigned, CUdevice) = nullptr;
    CUresult(__stdcall *cuModuleLoadDataEx)(CUmodule *, const void *, unsigned, void *, void **) = nullptr;
    CUresult(__stdcall *cuModuleGetFunction)(CUfunction *, CUmodule, const char *) = nullptr;
    CUresult(__stdcall *cuModuleUnload)(CUmodule) = nullptr;
    CUresult(__stdcall *cuMemAlloc)(CUdeviceptr *, std::size_t) = nullptr;
    CUresult(__stdcall *cuMemcpyHtoD)(CUdeviceptr, const void *, std::size_t) = nullptr;
    CUresult(__stdcall *cuMemcpyDtoH)(void *, CUdeviceptr, std::size_t) = nullptr;
    CUresult(__stdcall *cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned,
                                        unsigned, unsigned, void *, void **, void **) = nullptr;
    CUresult(__stdcall *cuCtxSynchronize)() = nullptr;
    CUresult(__stdcall *cuTexObjectCreate)(std::uint64_t *, const void *, const void *, const void *) = nullptr;
    CUresult(__stdcall *cuSurfObjectCreate)(std::uint64_t *, const void *) = nullptr;
    CUresult(__stdcall *cuArray3DCreate)(void **, const ArrayDescriptor *) = nullptr;
    CUresult(__stdcall *cuMemcpy3D)(const Copy3D *) = nullptr;
    CUcontext context = nullptr;

    bool load()
    {
        // The real driver from the system directory, never pxvk's nvcuda.dll
        // that sits next to the tools in the build directory.
        char path[MAX_PATH];
        const UINT length = GetSystemDirectoryA(path, MAX_PATH - 16);
        lstrcpyA(path + length, "\\nvcuda.dll");
        dll = LoadLibraryA(path);
        if (!dll) return false;
        auto get = [&](auto &fn, const char *name) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(
                reinterpret_cast<void *>(GetProcAddress(dll, name)));
            return fn != nullptr;
        };
        if (!get(cuInit, "cuInit") || !get(cuDeviceGet, "cuDeviceGet") ||
            !get(cuCtxCreate, "cuCtxCreate_v2") || !get(cuModuleLoadDataEx, "cuModuleLoadDataEx") ||
            !get(cuModuleGetFunction, "cuModuleGetFunction") || !get(cuModuleUnload, "cuModuleUnload") ||
            !get(cuMemAlloc, "cuMemAlloc_v2") || !get(cuMemcpyHtoD, "cuMemcpyHtoD_v2") ||
            !get(cuMemcpyDtoH, "cuMemcpyDtoH_v2") || !get(cuLaunchKernel, "cuLaunchKernel") ||
            !get(cuCtxSynchronize, "cuCtxSynchronize") || !get(cuTexObjectCreate, "cuTexObjectCreate") ||
            !get(cuSurfObjectCreate, "cuSurfObjectCreate") || !get(cuArray3DCreate, "cuArray3DCreate_v2") ||
            !get(cuMemcpy3D, "cuMemcpy3D_v2"))
            return false;
        CUdevice device = 0;
        return cuInit(0) == 0 && cuDeviceGet(&device, 0) == 0 && cuCtxCreate(&context, 0, device) == 0;
    }
};

// ---- CPU reference --------------------------------------------------------------
// Expected results as the PTX ISA specifies them, computed per warp: 32
// consecutive input records, whose lanes are %tid.x modulo 32. Each result
// is word 0 of an output record (word 1 is 0).
using Warp = std::array<std::uint32_t, 32>;
using Reference = Warp (*)(const std::uint32_t *records);

Warp word(const std::uint32_t *records, int index)
{
    Warp w;
    for (int lane = 0; lane < 32; ++lane) w[lane] = records[lane * 4 + index];
    return w;
}

Warp splat(std::uint32_t value)
{
    Warp w;
    w.fill(value);
    return w;
}

enum class Shfl { up, down, bfly, idx };

struct Shuffled {
    Warp d;
    Warp p; // 1 where the source lane is in range
};

Shuffled shfl(Shfl mode, const Warp &a, const Warp &b, const Warp &c)
{
    Shuffled out;
    for (int lane = 0; lane < 32; ++lane) {
        const int offset = static_cast<int>(b[lane] & 31);
        const int clamp = static_cast<int>(c[lane] & 31);
        const int mask = static_cast<int>((c[lane] >> 8) & 31);
        const int min_lane = lane & mask;
        const int max_lane = min_lane | (clamp & ~mask);
        int j = lane;
        bool valid = false;
        switch (mode) {
        case Shfl::up: j = lane - offset; valid = j >= max_lane; break;
        case Shfl::down: j = lane + offset; valid = j <= max_lane; break;
        case Shfl::bfly: j = lane ^ offset; valid = j <= max_lane; break;
        case Shfl::idx: j = min_lane | (offset & ~mask); valid = j <= max_lane; break;
        }
        out.d[lane] = a[valid ? j : lane];
        out.p[lane] = valid;
    }
    return out;
}

// shfl with b and c from the input records, or as immediates.
template <Shfl mode, bool predicate>
Warp shfl_records(const std::uint32_t *records)
{
    const Shuffled s = shfl(mode, word(records, 0), word(records, 1), word(records, 2));
    return predicate ? s.p : s.d;
}

template <Shfl mode, std::uint32_t b, std::uint32_t c>
Warp shfl_immediate(const std::uint32_t *records)
{
    return shfl(mode, word(records, 0), splat(b), splat(c)).d;
}

Warp shfl_idx_record(const std::uint32_t *records)
{
    return shfl(Shfl::idx, word(records, 0), word(records, 1), splat(31)).d;
}

// Inclusive scan with shfl.up, then the warp total from lane 31.
Warp shfl_scan(const std::uint32_t *records)
{
    Warp a = word(records, 0);
    for (std::uint32_t offset = 1; offset < 32; offset *= 2) {
        const Shuffled s = shfl(Shfl::up, a, splat(offset), splat(0));
        for (int lane = 0; lane < 32; ++lane)
            if (s.p[lane]) a[lane] += s.d[lane];
    }
    return shfl(Shfl::idx, a, splat(31), splat(31)).d;
}

// Butterfly reduction: every lane gets the warp total.
Warp shfl_reduce(const std::uint32_t *records)
{
    Warp a = word(records, 0);
    for (std::uint32_t offset = 16; offset > 0; offset /= 2) {
        const Warp t = shfl(Shfl::bfly, a, splat(offset), splat(31)).d;
        for (int lane = 0; lane < 32; ++lane) a[lane] += t[lane];
    }
    return a;
}

// add.ftz.f32: subnormal inputs and results become zeros of their sign.
// Rounding the double sum to float rounds correctly (53 >= 2 * 24 + 2).
std::uint32_t add_ftz(std::uint32_t x, std::uint32_t y)
{
    auto flush = [](std::uint32_t w) { return (w & 0x7f800000u) ? w : w & 0x80000000u; };
    float a, b;
    x = flush(x);
    y = flush(y);
    std::memcpy(&a, &x, 4);
    std::memcpy(&b, &y, 4);
    const float sum = static_cast<float>(double{a} + double{b});
    std::uint32_t w;
    std::memcpy(&w, &sum, 4);
    return flush(w);
}

// a += a of the previous lane in the group that c selects, as in the
// runtimes' inline assembly.
Warp shfl_add_previous(const std::uint32_t *records)
{
    Warp a = word(records, 0);
    const Shuffled s = shfl(Shfl::up, a, splat(1), word(records, 1));
    for (int lane = 0; lane < 32; ++lane)
        if (s.p[lane]) a[lane] = add_ftz(a[lane], s.d[lane]);
    return a;
}

// Global float atomic add of b to a stored a: the sum flushes like add.ftz,
// and atom returns the stored word unchanged.
Warp atomic_add_sum(const std::uint32_t *records)
{
    Warp d;
    for (int lane = 0; lane < 32; ++lane) d[lane] = add_ftz(records[lane * 4], records[lane * 4 + 1]);
    return d;
}

Warp atomic_add_old(const std::uint32_t *records)
{
    return word(records, 0);
}

// Two blocks with the same loop label: a + 3 + 5.
Warp scoped_label_loops(const std::uint32_t *records)
{
    Warp a = word(records, 0);
    for (std::uint32_t &x : a) x += 8;
    return a;
}

// A branch from a block to a label outside it: a + 1 unless b is 0.
Warp branch_out_of_block(const std::uint32_t *records)
{
    Warp a = word(records, 0);
    const Warp b = word(records, 1);
    for (int lane = 0; lane < 32; ++lane) a[lane] += b[lane] != 0;
    return a;
}

// vote.ballot.b32: bit i is the predicate (bit 0 of word a) of lane i.
template <bool negated>
Warp ballot(const std::uint32_t *records)
{
    std::uint32_t mask = 0;
    for (int lane = 0; lane < 32; ++lane)
        if (((records[lane * 4] & 1) != 0) != negated) mask |= 1u << lane;
    return splat(mask);
}

// The same executed only by lanes whose b is set: the others contribute 0
// and keep d = 0.
Warp ballot_guarded(const std::uint32_t *records)
{
    std::uint32_t mask = 0;
    for (int lane = 0; lane < 32; ++lane)
        if ((records[lane * 4] & 1) && (records[lane * 4 + 1] & 1)) mask |= 1u << lane;
    Warp d;
    for (int lane = 0; lane < 32; ++lane) d[lane] = (records[lane * 4 + 1] & 1) ? mask : 0;
    return d;
}

// cvt.sat.f32.f32: clamp to [0, 1]; NaN and negative values (-0 too) give +0.
Warp saturate(const std::uint32_t *records)
{
    Warp d;
    for (int lane = 0; lane < 32; ++lane) {
        const std::uint32_t b = records[lane * 4];
        d[lane] = (b & 0x7fffffffu) > 0x7f800000u || (b & 0x80000000u) ? 0u : b > 0x3f800000u ? 0x3f800000u : b;
    }
    return d;
}

// setp.f64 on floats widened by cvt.f64.f32 (APEX 1.3), evaluated in double.
enum class Cmp { eq, ne, lt, le, gt, ge, equ, neu, ltu, leu, gtu, geu, num, nan };

bool compare_double(Cmp cmp, double x, double y)
{
    const bool unordered = std::isnan(x) || std::isnan(y);
    switch (cmp) {
    case Cmp::eq: return x == y;
    case Cmp::ne: return !unordered && x != y;
    case Cmp::lt: return x < y;
    case Cmp::le: return x <= y;
    case Cmp::gt: return x > y;
    case Cmp::ge: return x >= y;
    case Cmp::equ: return unordered || x == y;
    case Cmp::neu: return unordered || x != y;
    case Cmp::ltu: return unordered || x < y;
    case Cmp::leu: return unordered || x <= y;
    case Cmp::gtu: return unordered || x > y;
    case Cmp::geu: return unordered || x >= y;
    case Cmp::num: return !unordered;
    case Cmp::nan: return unordered;
    }
    return false;
}

double widened(std::uint32_t bits)
{
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// x (word a) against a double constant, on the left when swapped; with
// combine, and-ed with the predicate in word b.
template <Cmp cmp, std::uint64_t constant, bool swapped, bool combine = false>
Warp setp_f64_constant(const std::uint32_t *records)
{
    const std::uint64_t bits = constant;
    double c;
    std::memcpy(&c, &bits, 8);
    Warp d;
    for (int lane = 0; lane < 32; ++lane) {
        const double x = widened(records[lane * 4]);
        bool r = swapped ? compare_double(cmp, c, x) : compare_double(cmp, x, c);
        if (combine) r = r && (records[lane * 4 + 1] & 1);
        d[lane] = r;
    }
    return d;
}

// ---- test generation ----------------------------------------------------------
// Operand classes: f = f32, i = 32-bit int, h = 16-bit int, b = 8-bit int,
// l = 64-bit int, p = predicate.
// %w registers are 64-bit: %w5 and %w6 are the input and output buffers, %w7
// and %w8 this thread's records; variants that mention them only run in a
// 64-bit build.
struct Variant {
    const char *text;    // instruction text with {d},{a},{b},{c} placeholders
    char dst;
    const char *srcs;    // operand classes of a, b, c
    Reference reference = nullptr; // CPU reference (--cpu-reference)
};

// setp.<cmp>.f64 of a float widened into an .f64 register, against a double
// constant (APEX 1.3 writes `x < 1e-7`); the C variants put the constant
// first.
#define F64_SETP(cmp, hex)                                                                              \
    {"{ .reg .f64 w; cvt.f64.f32 w, {a}; setp." #cmp ".f64 {d}, w, 0d" #hex "; }", 'p', "f",            \
     setp_f64_constant<Cmp::cmp, 0x##hex##ull, false>}
#define F64_SETP_C(cmp, hex)                                                                            \
    {"{ .reg .f64 w; cvt.f64.f32 w, {a}; setp." #cmp ".f64 {d}, 0d" #hex ", w; }", 'p', "f",            \
     setp_f64_constant<Cmp::cmp, 0x##hex##ull, true>}
#define F64_SETP_ORDER(hex)                                                                             \
    F64_SETP(lt, hex), F64_SETP(le, hex), F64_SETP(gt, hex), F64_SETP(ge, hex), F64_SETP(ne, hex),      \
        F64_SETP(ltu, hex), F64_SETP(gtu, hex)

const Variant kVariants[] = {
    {"add.ftz.f32 {d}, {a}, {b};", 'f', "ff"},
    {"sub.ftz.f32 {d}, {a}, {b};", 'f', "ff"},
    {"mul.ftz.f32 {d}, {a}, {b};", 'f', "ff"},
    {"fma.rn.ftz.f32 {d}, {a}, {b}, {c};", 'f', "fff"},
    {"div.full.ftz.f32 {d}, {a}, {b};", 'f', "ff"},
    {"div.approx.ftz.f32 {d}, {a}, {b};", 'f', "ff"},
    {"div.rn.f32 {d}, {a}, {b};", 'f', "ff"},
    {"rcp.approx.ftz.f32 {d}, {a};", 'f', "f"},
    {"rsqrt.approx.ftz.f32 {d}, {a};", 'f', "f"},
    {"sqrt.approx.ftz.f32 {d}, {a};", 'f', "f"},
    {"abs.ftz.f32 {d}, {a};", 'f', "f"},
    {"neg.ftz.f32 {d}, {a};", 'f', "f"},
    {"min.ftz.f32 {d}, {a}, {b};", 'f', "ff"},
    {"max.ftz.f32 {d}, {a}, {b};", 'f', "ff"},
    {"cvt.rmi.ftz.f32.f32 {d}, {a};", 'f', "f"},
    {"cvt.rzi.ftz.s32.f32 {d}, {a};", 'i', "f"},
    {"cvt.rn.f32.u32 {d}, {a};", 'f', "i"},
    {"setp.eq.ftz.f32 {d}, {a}, {b};", 'p', "ff"},
    {"setp.lt.ftz.f32 {d}, {a}, {b};", 'p', "ff"},
    {"setp.le.ftz.f32 {d}, {a}, {b};", 'p', "ff"},
    {"setp.gt.ftz.f32 {d}, {a}, {b};", 'p', "ff"},
    {"setp.ge.ftz.f32 {d}, {a}, {b};", 'p', "ff"},
    {"setp.ltu.ftz.f32 {d}, {a}, {b};", 'p', "ff"},
    {"setp.leu.ftz.f32 {d}, {a}, {b};", 'p', "ff"},
    {"setp.gtu.ftz.f32 {d}, {a}, {b};", 'p', "ff"},
    {"setp.geu.ftz.f32 {d}, {a}, {b};", 'p', "ff"},
    {"setp.neu.ftz.f32 {d}, {a}, {b};", 'p', "ff"},
    {"selp.f32 {d}, {a}, {b}, {c};", 'f', "ffp"},
    {"add.s32 {d}, {a}, {b};", 'i', "ii"},
    {"sub.s32 {d}, {a}, {b};", 'i', "ii"},
    {"mul.lo.s32 {d}, {a}, {b};", 'i', "ii"},
    {"mad.lo.s32 {d}, {a}, {b}, {c};", 'i', "iii"},
    {"mul24.lo.u32 {d}, {a}, {b};", 'i', "ii"},
    {"mul24.lo.s32 {d}, {a}, {b};", 'i', "ii"},
    {"div.s32 {d}, {a}, {b};", 'i', "ii"},
    {"rem.s32 {d}, {a}, {b};", 'i', "ii"},
    {"div.u32 {d}, {a}, {b};", 'i', "ii"},
    {"rem.u32 {d}, {a}, {b};", 'i', "ii"},
    {"rcp.rn.f32 {d}, {a};", 'f', "f"},
    {"sqrt.rn.f32 {d}, {a};", 'f', "f"},
    {"ex2.approx.f32 {d}, {a};", 'f', "f"},
    {"ex2.approx.ftz.f32 {d}, {a};", 'f', "f"},
    {"lg2.approx.f32 {d}, {a};", 'f', "f"},
    {"lg2.approx.ftz.f32 {d}, {a};", 'f', "f"},
    // %clock varies by design; check that reading it compiles and runs.
    {"mov.u32 %i5, %clock; and.b32 %i6, %i5, 0; or.b32 {d}, %i6, {a};", 'i', "i"},
    {"mul.wide.s16 {d}, {a}, {b};", 'i', "hh"},
    {"neg.s32 {d}, {a};", 'i', "i"},
    {"min.s32 {d}, {a}, {b};", 'i', "ii"},
    {"max.s32 {d}, {a}, {b};", 'i', "ii"},
    {"min.u32 {d}, {a}, {b};", 'i', "ii"},
    {"and.b32 {d}, {a}, {b};", 'i', "ii"},
    {"or.b32 {d}, {a}, {b};", 'i', "ii"},
    {"shl.b32 {d}, {a}, {b};", 'i', "ii"},
    {"shr.u32 {d}, {a}, {b};", 'i', "ii"},
    {"shr.s32 {d}, {a}, {b};", 'i', "ii"},
    {"shl.b32 {d}, {a}, 3;", 'i', "i"},
    {"shr.s32 {d}, {a}, 7;", 'i', "i"},
    {"bfe.u32 {d}, {a}, {b}, {c};", 'i', "iii"},
    {"setp.eq.s32 {d}, {a}, {b};", 'p', "ii"},
    {"setp.ne.s32 {d}, {a}, {b};", 'p', "ii"},
    {"setp.lt.s32 {d}, {a}, {b};", 'p', "ii"},
    {"setp.gt.s32 {d}, {a}, {b};", 'p', "ii"},
    {"setp.ge.s32 {d}, {a}, {b};", 'p', "ii"},
    {"setp.lt.u32 {d}, {a}, {b};", 'p', "ii"},
    {"setp.le.u32 {d}, {a}, {b};", 'p', "ii"},
    {"setp.gt.u32 {d}, {a}, {b};", 'p', "ii"},
    {"setp.ge.u32 {d}, {a}, {b};", 'p', "ii"},
    {"setp.eq.s16 {d}, {a}, {b};", 'p', "hh"},
    {"setp.ne.s16 {d}, {a}, {b};", 'p', "hh"},
    {"setp.lt.s16 {d}, {a}, {b};", 'p', "hh"},
    {"setp.eq.b16 {d}, {a}, {b};", 'p', "hh"},
    {"selp.b32 {d}, {a}, {b}, {c};", 'i', "iip"},
    {"selp.u16 {d}, {a}, {b}, {c};", 'h', "hhp"},
    {"and.b16 {d}, {a}, {b};", 'h', "hh"},
    {"or.b16 {d}, {a}, {b};", 'h', "hh"},
    {"cvt.s32.s16 {d}, {a};", 'i', "h"},
    {"cvt.u32.u16 {d}, {a};", 'i', "h"},
    {"cvt.u16.u32 {d}, {a};", 'h', "i"},
    {"cvt.s32.s8 {d}, {a};", 'i', "h"},
    {"cvt.u32.u64 {d}, {a};", 'i', "l"},
    {"clz.b64 {d}, {a};", 'i', "l"},
    {"shl.b64 {d}, {a}, {b};", 'l', "li"},
    {"and.b64 {d}, {a}, {b};", 'l', "ll"},
    {"or.b64 {d}, {a}, {b};", 'l', "ll"},
    {"xor.b64 {d}, {a}, {b};", 'l', "ll"},
    {"add.s64 {d}, {a}, {b};", 'l', "ll"},
    {"setp.eq.s64 {d}, {a}, {b};", 'p', "ll"},
    {"setp.ne.s64 {d}, {a}, {b};", 'p', "ll"},
    {"selp.b64 {d}, {a}, {b}, {c};", 'l', "llp"},
    {"mul.ftz.f32 %f7, {a}, {b}; add.ftz.f32 {d}, %f7, {c};", 'f', "fff"},
    {"mul.ftz.f32 %f7, {a}, {b}; sub.ftz.f32 {d}, {c}, %f7;", 'f', "fff"},
    {"mul.ftz.f32 %f7, {a}, {b}; sub.ftz.f32 {d}, %f7, {c};", 'f', "fff"},
    {"mul.ftz.f32 %f7, {a}, {b}; add.ftz.f32 %f6, %f7, {c}; sub.ftz.f32 %f5, %f7, {c}; add.ftz.f32 {d}, %f6, %f5;", 'f', "fff"},
    {"mul.ftz.f32 %f7, {a}, {b}; add.ftz.f32 %f6, %f7, {c}; mul.ftz.f32 {d}, %f6, %f7;", 'f', "fff"},
    {"mul.ftz.f32 %f7, {a}, {b}; setp.ne.u32 %p7, %r13, 12345; @%p7 bra LX; mov.f32 %f7, 0f00000000; LX: add.ftz.f32 {d}, %f7, {c};", 'f', "fff"},
    {"mul.ftz.f32 %f7, {a}, {b}; setp.ne.u32 %p7, %r13, 12345; @%p7 bra LX; mov.f32 %f6, 0f00000000; LX: add.ftz.f32 {d}, %f7, {c};", 'f', "fff"},
    {"mul.ftz.f32 %f7, {a}, {b}; mov.f32 %f6, {c}; setp.ne.u32 %p7, %r13, 12345; @%p7 bra LX; add.ftz.f32 %f6, %f6, {b}; LX: add.ftz.f32 %f5, %f7, {c}; min.ftz.f32 {d}, %f5, %f6;", 'f', "fff"},
    {"mul.ftz.f32 %f7, {a}, {b}; mov.f32 %f6, {c}; setp.ne.u32 %p7, %r13, 12345; @%p7 bra LX; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; LX: add.ftz.f32 %f5, %f7, {c}; min.ftz.f32 {d}, %f5, %f6;", 'f', "fff"},
    {"mul.ftz.f32 %f7, {a}, {b}; mov.f32 %f6, {c}; setp.ne.u32 %p7, %r13, 12345; @%p7 bra LX; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; LX: add.ftz.f32 %f5, %f7, {c}; min.ftz.f32 {d}, %f5, %f6;", 'f', "fff"},
    {"mul.ftz.f32 %f7, {a}, {b}; mov.f32 %f6, {c}; setp.ne.u32 %p7, %r13, 12345; @%p7 bra LX; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; LX: add.ftz.f32 %f5, %f7, {c}; min.ftz.f32 {d}, %f5, %f6;", 'f', "fff"},
    {"mul.ftz.f32 %f7, {a}, {b}; mov.f32 %f6, {c}; setp.ne.u32 %p7, %r13, 12345; @%p7 bra LX; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; LX: add.ftz.f32 %f5, %f7, {c}; min.ftz.f32 {d}, %f5, %f6;", 'f', "fff"},
    {"mul.ftz.f32 %f7, {a}, {b}; mov.f32 %f6, {c}; setp.ne.u32 %p7, %r13, 12345; @%p7 bra LX; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; LX: add.ftz.f32 %f5, %f7, {c}; min.ftz.f32 {d}, %f5, %f6;", 'f', "fff"},
    {"mul.ftz.f32 %f7, {a}, {b}; mov.f32 %f6, {c}; setp.ne.u32 %p7, %r13, 12345; @%p7 bra LX; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; add.ftz.f32 %f6, %f6, {b}; LX: add.ftz.f32 %f5, %f7, {c}; min.ftz.f32 {d}, %f5, %f6;", 'f', "fff"},
    {"mul.ftz.f32 %f7, {a}, {b}; mul.ftz.f32 %f6, {c}, {a}; add.ftz.f32 {d}, %f7, %f6;", 'f', "fff"},
    {"mul.ftz.f32 %f7, {a}, {b}; mul.ftz.f32 %f6, {c}, {a}; sub.ftz.f32 {d}, %f7, %f6;", 'f', "fff"},
    {"mul.ftz.f32 %f6, {c}, {a}; mul.ftz.f32 %f7, {a}, {b}; add.ftz.f32 {d}, %f7, %f6;", 'f', "fff"},
    {"mul.ftz.f32 %f7, {a}, {b}; setp.gt.ftz.f32 %p6, %f7, 0f00000000; add.ftz.f32 %f6, %f7, {c}; selp.f32 {d}, %f6, %f7, %p6;", 'f', "fff"},
    {"mul.ftz.f32 %f7, {a}, {b}; add.ftz.f32 %f6, %f7, {c}; max.ftz.f32 {d}, %f6, %f7;", 'f', "fff"},
    {"mul.ftz.f32 %f7, {a}, {b}; add.ftz.f32 %f6, %f7, {c}; st.global.f32 [%r8+12], %f7; mov.f32 {d}, %f6;", 'f', "fff"},
    // Float atomic add (PhysX 2.8.4 cloth normals): sum, returned old value,
    // red, shared memory, and a contended shared counter that must be exact.
    {"st.global.f32 [%r8+12], {a}; atom.global.add.f32 %f6, [%r8+12], {b}; ld.global.f32 {d}, [%r8+12];", 'f', "ff", atomic_add_sum},
    {"st.global.f32 [%r8+12], {a}; atom.global.add.f32 {d}, [%r8+12], {b};", 'f', "ff", atomic_add_old},
    {"st.global.f32 [%r8+12], {a}; red.global.add.f32 [%r8+12], {b}; ld.global.f32 {d}, [%r8+12];", 'f', "ff", atomic_add_sum},
    // Shared float atomics keep subnormal inputs on NVIDIA; pxvk flushes
    // them. PhysX's cloth normals start shared slots at 0 and add only
    // results of .ftz arithmetic, then add the sums into global memory:
    // test that shape.
    {".shared .align 4 .f32 opsh[1024]; mov.u32 %r12, opsh; shl.b32 %r13, %r3, 2; add.u32 %r12, %r12, %r13; st.shared.f32 [%r12], 0f00000000; mul.ftz.f32 %f3, {a}, 0f3F800000; mul.ftz.f32 %f4, {b}, 0f3F800000; red.shared.add.f32 [%r12], %f3; atom.shared.add.f32 %f6, [%r12], %f4; ld.shared.f32 %f5, [%r12]; st.global.f32 [%r8+12], 0f00000000; red.global.add.f32 [%r8+12], %f5; ld.global.f32 {d}, [%r8+12];", 'f', "ff"},
    // The same with atom only, which is what PhysX uses and what RTX 50's
    // driver can compile for 32-bit code.
    {".shared .align 4 .f32 opsh[1024]; mov.u32 %r12, opsh; shl.b32 %r13, %r3, 2; add.u32 %r12, %r12, %r13; st.shared.f32 [%r12], 0f00000000; mul.ftz.f32 %f3, {a}, 0f3F800000; mul.ftz.f32 %f4, {b}, 0f3F800000; atom.shared.add.f32 %f7, [%r12], %f3; atom.shared.add.f32 %f6, [%r12], %f4; ld.shared.f32 %f5, [%r12]; st.global.f32 [%r8+12], 0f00000000; atom.global.add.f32 %f7, [%r8+12], %f5; ld.global.f32 {d}, [%r8+12];", 'f', "ff"},
    {".shared .align 4 .f32 opcnt; setp.ne.u32 %p6, %r3, 0; @!%p6 st.shared.f32 [opcnt], 0f00000000; bar.sync 0; atom.shared.add.f32 %f6, [opcnt], 0f3F800000; bar.sync 0; ld.shared.f32 %f5, [opcnt]; add.ftz.f32 {d}, %f5, {a};", 'f', "f"},
    {"mul.ftz.f32 %f7, {a}, {b}; neg.ftz.f32 %f6, %f7; add.ftz.f32 {d}, %f6, {c};", 'f', "fff"},
    {"mul.ftz.f32 %f7, {a}, {b}; add.ftz.f32 %f6, %f7, {c}; add.ftz.f32 {d}, %f6, %f7;", 'f', "fff"},
    {"mul.ftz.f32 %f7, {a}, {a}; fma.rn.ftz.f32 %f6, {b}, {b}, %f7; add.ftz.f32 {d}, %f6, {c};", 'f', "fff"},
    {"mul.ftz.f32 %f7, {a}, {b}; fma.rn.ftz.f32 %f6, {c}, {c}, {a}; add.ftz.f32 {d}, %f6, %f7;", 'f', "fff"},
    {"mul.ftz.f32 %f7, {a}, {b}; fma.rn.ftz.f32 %f6, {c}, {c}, {a}; add.ftz.f32 {d}, %f7, %f6;", 'f', "fff"},
    {"mul.ftz.f32 %f7, {a}, {b}; fma.rn.ftz.f32 %f6, {c}, {c}, {a}; sub.ftz.f32 {d}, %f6, %f7;", 'f', "fff"},
    {"mul.ftz.f32 %f7, {a}, {b}; fma.rn.ftz.f32 %f6, {c}, {c}, {a}; sub.ftz.f32 {d}, %f7, %f6;", 'f', "fff"},
    {"mul.ftz.f32 %f7, {a}, {b}; add.ftz.f32 %f6, {c}, {a}; add.ftz.f32 {d}, %f6, %f7;", 'f', "fff"},
    {"mul.ftz.f32 %f7, {a}, {b}; fma.rn.ftz.f32 %f6, {c}, {c}, {a}; add.ftz.f32 %f5, %f6, %f7; add.ftz.f32 {d}, %f5, %f7;", 'f', "fff"},
    {"mul.ftz.f32 %f7, {a}, {b}; @{c} add.ftz.f32 %f7, %f7, {b}; mov.f32 {d}, %f7;", 'f', "ffp"},
    // f32 without .ftz keeps denormals (APEX uses only these). Exact where the
    // driver supports DenormPreserve (Intel); NVIDIA's flushes add/mul/fma.
    {"add.f32 {d}, {a}, {b};", 'f', "ff"},
    {"mul.f32 {d}, {a}, {b};", 'f', "ff"},
    {"abs.f32 {d}, {a};", 'f', "f"},
    {"min.f32 {d}, {a}, {b};", 'f', "ff"},
    // .ftz kernels with an integer conversion (native flush-to-zero where
    // supported) and with a plain neg (emulated .ftz plus DenormPreserve).
    {"cvt.rn.f32.u32 %f7, {b}; add.ftz.f32 {d}, {a}, %f7;", 'f', "fi"},
    {"neg.f32 %f7, {b}; add.ftz.f32 {d}, {a}, %f7;", 'f', "ff"},
    // Warp shuffles (PhysX 3, APEX, GRB). Every thread has its own a, b and c,
    // so a match also shows that lanes correspond to %tid.x. Forms from the
    // runtimes' inline assembly follow: blocks with their own registers.
    {"shfl.up.b32 {d}, {a}, {b}, {c};", 'i', "iii", shfl_records<Shfl::up, false>},
    {"shfl.down.b32 {d}, {a}, {b}, {c};", 'i', "iii", shfl_records<Shfl::down, false>},
    {"shfl.bfly.b32 {d}, {a}, {b}, {c};", 'i', "iii", shfl_records<Shfl::bfly, false>},
    {"shfl.idx.b32 {d}, {a}, {b}, {c};", 'i', "iii", shfl_records<Shfl::idx, false>},
    {"shfl.up.b32 %i5|{d}, {a}, {b}, {c};", 'p', "iii", shfl_records<Shfl::up, true>},
    {"shfl.down.b32 %i5|{d}, {a}, {b}, {c};", 'p', "iii", shfl_records<Shfl::down, true>},
    {"shfl.bfly.b32 %i5|{d}, {a}, {b}, {c};", 'p', "iii", shfl_records<Shfl::bfly, true>},
    {"shfl.idx.b32 %i5|{d}, {a}, {b}, {c};", 'p', "iii", shfl_records<Shfl::idx, true>},
    {"shfl.up.b32 {d}, {a}, 1, 0;", 'i', "i", shfl_immediate<Shfl::up, 1, 0>},
    {"shfl.down.b32 {d}, {a}, 1, 31;", 'i', "i", shfl_immediate<Shfl::down, 1, 31>},
    {"shfl.bfly.b32 {d}, {a}, 16, 31;", 'i', "i", shfl_immediate<Shfl::bfly, 16, 31>},
    {"shfl.idx.b32 {d}, {a}, 31, 31;", 'i', "i", shfl_immediate<Shfl::idx, 31, 31>},
    {"shfl.idx.b32 {d}, {a}, {b}, 31;", 'i', "ii", shfl_idx_record},
    {"shfl.up.b32 {d}, {a}, 2, 0x1f00;", 'i', "i", shfl_immediate<Shfl::up, 2, 0x1f00>},
    {"shfl.down.b32 {d}, {a}, 2, 0x1c03;", 'i', "i", shfl_immediate<Shfl::down, 2, 0x1c03>},
    {"shfl.bfly.b32 {d}, {a}, 5, 0x1807;", 'i', "i", shfl_immediate<Shfl::bfly, 5, 0x1807>},
    {"shfl.idx.b32 {d}, {a}, 5, 0x1807;", 'i', "i", shfl_immediate<Shfl::idx, 5, 0x1807>},
    {"{ .reg .u32 tmp; .reg .pred p; shfl.up.b32 tmp|p, {a}, 0x1, 0x0; @p add.u32 {a}, tmp, {a}; shfl.up.b32 tmp|p, {a}, 0x2, 0x0; @p add.u32 {a}, tmp, {a}; shfl.up.b32 tmp|p, {a}, 0x4, 0x0; @p add.u32 {a}, tmp, {a}; shfl.up.b32 tmp|p, {a}, 0x8, 0x0; @p add.u32 {a}, tmp, {a}; shfl.up.b32 tmp|p, {a}, 0x10, 0x0; @p add.u32 {a}, tmp, {a}; shfl.idx.b32 {a}, {a}, 0x1f, 0x1f; } mov.u32 {d}, {a};", 'i', "i", shfl_scan},
    {"{ .reg .u32 tmp; shfl.bfly.b32 tmp, {a}, 0x10, 0x1f; add.u32 {a}, tmp, {a}; shfl.bfly.b32 tmp, {a}, 0x08, 0x1f; add.u32 {a}, tmp, {a}; shfl.bfly.b32 tmp, {a}, 0x04, 0x1f; add.u32 {a}, tmp, {a}; shfl.bfly.b32 tmp, {a}, 0x02, 0x1f; add.u32 {a}, tmp, {a}; shfl.bfly.b32 tmp, {a}, 0x01, 0x1f; add.u32 {a}, tmp, {a}; } mov.u32 {d}, {a};", 'i', "i", shfl_reduce},
    {"{ .reg .f32 tmp; .reg .u32 utemp; .reg .pred p0; mov.b32 utemp, {a}; shfl.up.b32 utemp | p0, utemp, 0x1, {b}; @p0 mov.b32 tmp, utemp; @p0 add.ftz.f32 {a}, {a}, tmp; } { .reg .u32 tmp; mov.b32 tmp, {a}; mov.b32 {d}, tmp; }", 'f', "fi", shfl_add_previous},
    // Labels in a block are private to it too (PhysX 3.3's simulateCloths
    // repeats an inline-assembly block, labels and all).
    {"{ .reg .u32 n; .reg .pred q; mov.u32 n, 0; Lp: add.u32 n, n, 1; setp.lt.u32 q, n, 3; @q bra Lp; add.u32 {a}, {a}, n; } { .reg .u32 n; .reg .pred q; mov.u32 n, 0; Lp: add.u32 n, n, 1; setp.lt.u32 q, n, 5; @q bra Lp; add.u32 {a}, {a}, n; } mov.u32 {d}, {a};", 'i', "i", scoped_label_loops},
    {"{ .reg .pred q; setp.eq.u32 q, {b}, 0; @q bra Skip; add.u32 {a}, {a}, 1; } Skip: mov.u32 {d}, {a};", 'i', "ii", branch_out_of_block},
    // 64-bit integers (64-bit PhysX, APEX and FleX). Without shaderInt64 these
    // become pairs of 32-bit operations (src/ptx/narrow.cpp).
    {"sub.s64 {d}, {a}, {b};", 'l', "ll"},
    {"add.u64 {d}, {a}, 0x1FFFFFFFF;", 'l', "l"},
    {"add.s64 {d}, {a}, -1;", 'l', "l"},
    {"neg.s64 {d}, {a};", 'l', "l"},
    {"not.b64 {d}, {a};", 'l', "l"},
    {"mul.lo.s64 {d}, {a}, {b};", 'l', "ll"},
    {"mul.lo.u64 {d}, {a}, 48;", 'l', "l"},
    {"mad.lo.s64 {d}, {a}, {b}, {c};", 'l', "lll"},
    {"mul.wide.s32 {d}, {a}, {b};", 'l', "ii"},
    {"mul.wide.u32 {d}, {a}, {b};", 'l', "ii"},
    {"mul.wide.s32 {d}, {a}, 48;", 'l', "i"},
    {"mad.wide.s32 {d}, {a}, {b}, {c};", 'l', "iil"},
    {"mad.wide.u32 {d}, {a}, {b}, {c};", 'l', "iil"},
    {"shr.u64 {d}, {a}, {b};", 'l', "li"},
    {"shr.s64 {d}, {a}, {b};", 'l', "li"},
    {"and.b32 %r9, {b}, 63; shl.b64 {d}, {a}, %r9;", 'l', "li"},
    {"and.b32 %r9, {b}, 63; shr.u64 {d}, {a}, %r9;", 'l', "li"},
    {"and.b32 %r9, {b}, 63; shr.s64 {d}, {a}, %r9;", 'l', "li"},
    {"shl.b64 {d}, {a}, 4;", 'l', "l"},
    {"shl.b64 {d}, {a}, 32;", 'l', "l"},
    {"shl.b64 {d}, {a}, 40;", 'l', "l"},
    {"shr.u64 {d}, {a}, 32;", 'l', "l"},
    {"shr.u64 {d}, {a}, 7;", 'l', "l"},
    {"shr.s64 {d}, {a}, 45;", 'l', "l"},
    {"setp.lt.s64 {d}, {a}, {b};", 'p', "ll"},
    {"setp.le.s64 {d}, {a}, {b};", 'p', "ll"},
    {"setp.gt.s64 {d}, {a}, {b};", 'p', "ll"},
    {"setp.ge.s64 {d}, {a}, {b};", 'p', "ll"},
    {"setp.lt.u64 {d}, {a}, {b};", 'p', "ll"},
    {"setp.le.u64 {d}, {a}, {b};", 'p', "ll"},
    {"setp.gt.u64 {d}, {a}, {b};", 'p', "ll"},
    {"setp.ge.u64 {d}, {a}, {b};", 'p', "ll"},
    {"setp.lo.u64 {d}, {a}, {b};", 'p', "ll"},
    {"setp.hs.u64 {d}, {a}, {b};", 'p', "ll"},
    // Random pairs rarely have equal upper halves: give them the same one.
    {"mov.b64 %l5, {{a}, {b}}; mov.b64 %l6, {{c}, {b}}; setp.lt.s64 {d}, %l5, %l6;", 'p', "iii"},
    {"mov.b64 %l5, {{a}, {b}}; mov.b64 %l6, {{c}, {b}}; setp.ge.u64 {d}, %l5, %l6;", 'p', "iii"},
    {"mov.b64 %l5, {{a}, {b}}; mov.b64 %l6, {{a}, {b}}; setp.le.s64 {d}, %l5, %l6;", 'p', "iii"},
    {"and.b64 %l5, {a}, 0xF0000000F; setp.eq.s64 {d}, %l5, 0;", 'p', "l"},
    {"setp.lt.and.s64 {d}, {a}, {b}, {c};", 'p', "llp"},
    {"setp.gt.or.u64 {d}, {a}, {b}, !{c};", 'p', "llp"},
    {"cvt.s64.s32 {d}, {a};", 'l', "i"},
    {"cvt.u64.u32 {d}, {a};", 'l', "i"},
    {"cvt.s64.s16 {d}, {a};", 'l', "h"},
    {"cvt.u64.u16 {d}, {a};", 'l', "h"},
    {"cvt.u64.s32 {d}, {a};", 'l', "i"},
    {"popc.b64 {d}, {a};", 'i', "l"},
    {"mov.b64 {{d}, %i5}, {a};", 'i', "l"},
    {"mov.b64 {%i5, {d}}, {a};", 'i', "l"},
    // Only the low half is used: computed in 32 bits in 64-bit modules.
    {"add.s64 %l5, {a}, {b}; mul.lo.s64 %l5, %l5, {a}; shl.b64 %l5, %l5, 3; cvt.u32.u64 {d}, %l5;", 'i', "ll"},
    {"mad.wide.s32 %l5, {a}, {b}, {c}; selp.b64 %l5, %l5, {c}, %p7; cvt.u32.u64 {d}, %l5;", 'i', "iil"},
    // A value whose low half is used first and whose upper half later.
    {"add.s64 %l5, {a}, {b}; cvt.u32.u64 %i5, %l5; shr.u64 %l6, %l5, 32; cvt.u32.u64 %i6, %l6; xor.b32 {d}, %i5, %i6;", 'i', "ll"},
    {"add.s64 %l5, {a}, {b}; add.s64 %l5, %l5, %l5; sub.s64 %l5, {a}, %l5; mov.b64 {d}, %l5;", 'l', "ll"},
    {"mov.b64 %l5, 0; setp.gt.s32 %p6, {a}, 0; @%p6 add.s64 %l5, {b}, 1; @!%p6 sub.s64 %l5, {b}, 1; mov.b64 {d}, %l5;", 'l', "il"},
    // Loads and stores, and 64-bit addresses.
    {"ld.global.u64 {d}, [%w7+8];", 'l', "i"},
    {"st.global.u64 [%w8+8], {a}; ld.global.v2.u32 {%i5, %i6}, [%w8+8]; mov.b64 {d}, {%i6, %i5};", 'l', "l"},
    {"st.global.v2.u64 [%w8], {{a}, {b}}; ld.global.v2.u64 {%l5, %l6}, [%w8]; xor.b64 {d}, %l5, %l6;", 'l', "ll"},
    {"ld.global.s32 {d}, [%w7];", 'l', "i"},
    {"ld.global.u32 {d}, [%w7];", 'l', "i"},
    {"ld.global.s8 {d}, [%w7+1];", 'l', "i"},
    {"and.b32 %r9, {a}, 0x3FF; mul.wide.s32 %w9, %r9, 16; add.s64 %w10, %w5, %w9; ld.global.u32 {d}, [%w10+4];", 'i', "i"},
    {"and.b32 %r9, {a}, 0x3FF; cvt.s64.s32 %w9, %r9; shl.b64 %w9, %w9, 4; add.s64 %w10, %w9, %w5; add.s64 %w10, %w10, 8; ld.global.u32 {d}, [%w10+-4];", 'i', "i"},
    {"and.b32 %r9, {a}, 0x3FF; sub.s32 %r9, 0, %r9; mul.wide.s32 %w9, %r9, 4; add.s64 %w10, %w5, %w9; ld.global.u32 {d}, [%w10+4096];", 'i', "i"},
    {"and.b64 %w9, {a}, 1; setp.eq.s64 %p6, %w9, 0; selp.b64 %w10, %w5, %w7, %p6; ld.global.u32 {d}, [%w10];", 'i', "l"},
    // Texture objects on linear memory (FleX): float4 and int32 elements of
    // the input buffer, with coordinates in and out of range.
    {"ld.param.u64 %w9, [ptexf]; and.b32 %r9, {a}, 0x3FF; tex.1d.v4.f32.s32 {%f4, %f5, %f6, {d}}, [%w9, {%r9}];", 'f', "i"},
    {"ld.param.u64 %w9, [ptexf]; tex.1d.v4.f32.s32 {%f4, {d}, %f5, %f6}, [%w9, {{a}}];", 'f', "i"},
    // 3D and 2D arrays (APEX's TurbulenceFS). FETCH reads at whole coordinates
    // inside the array and a little outside it, FETCH_AT anywhere.
#define FETCH_XYZ "and.b32 %r20, {a}, 127; sub.s32 %r20, %r20, 8; and.b32 %r21, {b}, 63; sub.s32 %r21, %r21, 8; " \
                  "and.b32 %r22, {c}, 63; sub.s32 %r22, %r22, 8; cvt.rn.f32.s32 %f4, %r20; cvt.rn.f32.s32 %f5, %r21; cvt.rn.f32.s32 %f6, %r22; "
#define FETCH(NAME, TYPE, TO) FETCH_XYZ "ld.param.u64 %w9, [t_" NAME "]; tex.3d.v4." TYPE ".f32 {" TO "}, [%w9, {%f4, %f5, %f6, %f6}];"
    {FETCH("f1", "f32", "{d}, %f1, %f2, %f3"), 'f', "iii"},
    {FETCH("f1", "f32", "%f1, {d}, %f2, %f3"), 'f', "iii"},
    {FETCH("f1", "f32", "%f1, %f2, {d}, %f3"), 'f', "iii"},
    {FETCH("f1", "f32", "%f1, %f2, %f3, {d}"), 'f', "iii"},
    {FETCH("h4", "f32", "{d}, %f1, %f2, %f3"), 'f', "iii"},
    {FETCH("h4", "f32", "%f1, {d}, %f2, %f3"), 'f', "iii"},
    {FETCH("h4", "f32", "%f1, %f2, {d}, %f3"), 'f', "iii"},
    {FETCH("h4", "f32", "%f1, %f2, %f3, {d}"), 'f', "iii"},
    {FETCH("f4", "f32", "%f1, %f2, {d}, %f3"), 'f', "iii"},
    {FETCH("f4", "f32", "%f1, %f2, %f3, {d}"), 'f', "iii"},
    {FETCH("u1", "u32", "{d}, %r24, %r25, %r26"), 'i', "iii"},
    {FETCH("u1", "u32", "%r24, {d}, %r25, %r26"), 'i', "iii"},
    {FETCH("u1", "u32", "%r24, %r25, %r26, {d}"), 'i', "iii"},
    {FETCH_XYZ "ld.param.u64 %w9, [t_u2d]; tex.2d.v4.u32.f32 {{d}, %r24, %r25, %r26}, [%w9, {%f4, %f5}];", 'i', "iii"},
#define FETCH_AT(SCALE) "ld.param.u64 %w9, [t_f1]; and.b32 %r20, {a}, 0xFFFFFF; cvt.rn.f32.u32 %f4, %r20; mul.f32 %f4, %f4, " SCALE \
                        "; tex.3d.v4.f32.f32 {{d}, %f1, %f2, %f3}, [%w9, {%f4, %f4, %f4, %f4}];"
    {FETCH_AT("0f36000000"), 'f', "i"}, // 2^-19: 0 to 32 in steps below what filtering resolves
    {"ld.param.u64 %w9, [t_f1]; tex.3d.v4.f32.f32 {{d}, %f1, %f2, %f3}, [%w9, {{a}, {b}, {c}, {c}}];", 'f', "fff"},
    // Every thread stores to its own element, moved by (DX, DY, DZ).
#define ELEMENT(DX, DY, DZ) "shr.u32 %r20, %r4, 4; rem.u32 %r21, %r20, 60; add.s32 %r21, %r21, " DX "; div.u32 %r22, %r20, 60; " \
                            "rem.u32 %r22, %r22, 30; add.s32 %r22, %r22, " DY "; div.u32 %r23, %r20, 1800; add.s32 %r23, %r23, " DZ "; "
#define STORE(NAME, TYPE, SHIFT, VALUES, DX, DY, DZ) ELEMENT(DX, DY, DZ) "shl.b32 %r21, %r21, " SHIFT "; ld.param.u64 %w9, [s_" NAME \
                                                     "]; sust.b.3d." TYPE ".zero [%w9, {%r21, %r22, %r23, %r23}], {" VALUES "}; mov.u32 {d}, 0;"
    {STORE("u1", "b32", "2", "{a}", "0", "0", "0"), 'i', "i"},
    {STORE("u1", "b32", "2", "{a}", "3", "2", "7"), 'i', "i"},
    {STORE("f1", "b32", "2", "{a}", "-3", "-2", "-1"), 'i', "f"},
    {STORE("h4", "b64", "3", "{a}", "0", "0", "0"), 'i', "l"},
    {STORE("h4", "b64", "3", "{a}", "-1", "1", "5"), 'i', "l"},
    {STORE("f4", "v4.b32", "4", "{a}, {b}, {a}, {b}", "1", "0", "-1"), 'i', "ii"},
    {ELEMENT("0", "0", "0") "shl.b32 %r21, %r21, 2; ld.param.u64 %w9, [s_u1]; @{b} sust.b.3d.b32.zero [%w9, {%r21, %r22, %r23, %r23}], {{a}}; mov.u32 {d}, 0;", 'i', "ip"},
    {"shr.u32 %r20, %r4, 4; rem.u32 %r21, %r20, 70; div.u32 %r22, %r20, 70; shl.b32 %r21, %r21, 2; ld.param.u64 %w9, [s_u2d]; "
     "sust.b.2d.b32.zero [%w9, {%r21, %r22}], {{a}}; mov.u32 {d}, 0;", 'i', "i"},
#define LOAD(NAME, TYPE, MODE, SHIFT, TO) FETCH_XYZ "shl.b32 %r20, %r20, " SHIFT "; ld.param.u64 %w9, [s_" NAME "]; suld.b.3d." TYPE MODE \
                                          " {" TO "}, [%w9, {%r20, %r21, %r22, %r22}];"
    {LOAD("u1", "b32", ".zero", "2", "{d}"), 'i', "iii"},
    {LOAD("u1", "b32", ".clamp", "2", "{d}"), 'i', "iii"},
    {LOAD("h4", "b64", ".zero", "3", "{d}"), 'l', "iii"},
    {LOAD("f4", "v4.b32", ".zero", "4", "%r24, %r25, {d}, %r26"), 'i', "iii"},
    {"{ .reg .b16 w; cvt.rn.f16.f32 w, {a}; mov.b16 {d}, w; }", 'h', "f"},
    {"ld.param.u64 %w9, [ptexi]; and.b32 %r9, {a}, 0xFFF; tex.1d.v4.s32.s32 {{d}, %i5, %i6, %i7}, [%w9, {%r9}];", 'i', "i"},
    {"ld.param.u64 %w9, [ptexi]; tex.1d.v4.s32.s32 {{d}, %i5, %i6, %i7}, [%w9, {{a}}];", 'i', "i"},
    // FleX's SolveVelocities: max(x, 0.0) in double.
    {"cvt.ftz.f64.f32 %d1, {a}; mov.f64 %d2, 0d0000000000000000; max.f64 %d3, %d1, %d2; cvt.rn.ftz.f32.f64 {d}, %d3;", 'f', "f"},
    {"cvt.ftz.f64.f32 %d1, {a}; min.f64 %d3, %d1, 0d3FE0000000000000; cvt.rn.ftz.f32.f64 {d}, %d3;", 'f', "f"},
    {"cvt.ftz.f64.f32 %d1, {a}; cvt.ftz.f64.f32 %d2, {b}; max.f64 %d3, %d1, %d2; cvt.rn.ftz.f32.f64 {d}, %d3;", 'f', "ff"},
    // Warp votes (CUB's radix sort), also with lanes inactive. Random
    // predicates almost never agree: combine them so that some warps do.
    {"shr.u32 %r9, %r3, 5; and.b32 %r9, %r9, 3; setp.ne.u32 %p6, %r9, 0; or.pred %p6, %p6, {a}; vote.all.pred {d}, %p6;", 'p', "p"},
    {"shr.u32 %r9, %r3, 5; and.b32 %r9, %r9, 3; setp.eq.u32 %p6, %r9, 0; and.pred %p6, %p6, {a}; vote.any.pred {d}, %p6;", 'p', "p"},
    {"setp.ne.u32 {d}, 0, 0; @{a} vote.all.pred {d}, {a};", 'p', "p"},
    {"setp.ne.u32 {d}, 0, 0; @{a} vote.any.pred {d}, !{a};", 'p', "p"},
    {"and.pred {d}, {a}, {b};", 'p', "pp"},
    {"or.pred {d}, {a}, {b};", 'p', "pp"},
    {"not.pred {d}, {a};", 'p', "p"},
    // Warp ballot (APEX 1.3 IOFX), also with lanes inactive.
    {"vote.ballot.b32 {d}, {a};", 'i', "p", ballot<false>},
    {"vote.ballot.b32 {d}, !{a};", 'i', "p", ballot<true>},
    {"mov.u32 {d}, 0; @{b} vote.ballot.b32 {d}, {a};", 'i', "pp", ballot_guarded},
    // Saturating float copy (APEX 1.3 IOFX packs colours with it).
    {"cvt.sat.f32.f32 {d}, {a};", 'f', "f", saturate},
    // Comparisons of floats widened to f64 (APEX 1.3 TurbulenceFS, BasicFS):
    // every comparison against 1e-7 as the game has it except eq and neu,
    // which are only supported against constants that are floats; the
    // ordered ones against the game's other constants and nearby cases (near
    // 1.0 and FLT_MIN). Inputs include NaN, infinities and denormals. Zero
    // and denormal constants are not supported (NVIDIA's Vulkan driver
    // flushes denormal comparison operands), nor two widened registers.
    F64_SETP(ne, 3E7AD7F29ABCAF48), F64_SETP(lt, 3E7AD7F29ABCAF48), F64_SETP(le, 3E7AD7F29ABCAF48),
    F64_SETP(gt, 3E7AD7F29ABCAF48), F64_SETP(ge, 3E7AD7F29ABCAF48), F64_SETP(equ, 3E7AD7F29ABCAF48),
    F64_SETP(ltu, 3E7AD7F29ABCAF48), F64_SETP(leu, 3E7AD7F29ABCAF48), F64_SETP(gtu, 3E7AD7F29ABCAF48),
    F64_SETP(geu, 3E7AD7F29ABCAF48), F64_SETP(num, 3E7AD7F29ABCAF48), F64_SETP(nan, 3E7AD7F29ABCAF48),
    F64_SETP_ORDER(3E45798EE2308C3A), // 1e-8
    F64_SETP_ORDER(3FD999999999999A), // 0.4
    F64_SETP_ORDER(3FE0000000000000), // 0.5, a float
    F64_SETP(eq, 3FE0000000000000), F64_SETP(neu, 3FE0000000000000),
    F64_SETP_ORDER(3FF0000004000000), // just above 1
    F64_SETP_ORDER(3FEFFFFFF8000000), // just below 1
    F64_SETP_ORDER(BFF0000004000000), // just below -1
    F64_SETP_ORDER(3810000000000000), // FLT_MIN, against denormal inputs
    F64_SETP_ORDER(3810000000000001), // just above FLT_MIN
    F64_SETP_ORDER(B810000000000001), // just below -FLT_MIN
    F64_SETP_C(lt, 3E7AD7F29ABCAF48), F64_SETP_C(ge, 3E7AD7F29ABCAF48), F64_SETP_C(ltu, 3E7AD7F29ABCAF48),
    F64_SETP_C(eq, 3FE0000000000000),
    {"{ .reg .f64 w; cvt.f64.f32 w, {a}; setp.lt.and.f64 {d}, w, 0d3E7AD7F29ABCAF48, {b}; }", 'p', "fp",
     setp_f64_constant<Cmp::lt, 0x3E7AD7F29ABCAF48ull, false, true>},
};

// CUDA arrays for the variants that mention their objects: [t_NAME] is the
// texture object, with point sampling and a zero border, and [s_NAME] the
// surface object. The sizes tell the dimensions apart and are no powers of
// two, and the 3D arrays have an element for each of the default 65536 threads.
struct ArrayCase {
    const char *name;
    std::uint32_t width, height, depth; // depth 0 is a 2D array
    int format;
    std::uint32_t channels;

    bool half() const { return format == kFormatHalf; }
    std::size_t row_bytes() const { return std::size_t{width} * channels * (half() ? 2 : 4); }
    std::size_t bytes() const { return row_bytes() * height * std::max(depth, 1u); }
};
const ArrayCase kArrays[] = {
    {"f1", 60, 30, 40, kFormatFloat, 1}, {"u1", 60, 30, 40, kFormatUint32, 1}, {"h4", 60, 30, 40, kFormatHalf, 4},
    {"f4", 60, 30, 40, kFormatFloat, 4}, {"u2d", 60, 30, 0, kFormatUint32, 1},
};
constexpr std::size_t kArrayCount = sizeof(kArrays) / sizeof(kArrays[0]);

bool uses_arrays(const Variant &v) { return std::strstr(v.text, "[t_") || std::strstr(v.text, "[s_"); }

std::string reg_for(char cls, int index)
{
    switch (cls) {
    case 'f': return "%f" + std::to_string(index);
    case 'h':
    case 'b': return "%h" + std::to_string(index);
    case 'l': return "%l" + std::to_string(index);
    case 'p': return "%p" + std::to_string(index);
    default: return "%i" + std::to_string(index);
    }
}

// The contents of array i.
std::vector<std::uint32_t> array_contents(std::size_t i)
{
    std::vector<std::uint32_t> words(kArrays[i].bytes() / 4);
    std::mt19937 rng(static_cast<std::uint32_t>(100 + i));
    for (std::uint32_t &w : words) w = rng();
    return words;
}

// To (upload) or from a native array.
bool copy_array(const Cuda &cuda, void *array, const ArrayCase &a, std::uint32_t *host, bool upload)
{
    Copy3D copy;
    Copy3DSide &memory = upload ? copy.source : copy.destination, &there = upload ? copy.destination : copy.source;
    memory.type = 1; // CU_MEMORYTYPE_HOST
    memory.host = host;
    memory.pitch = a.row_bytes();
    memory.height = a.height;
    there.type = 3; // CU_MEMORYTYPE_ARRAY
    there.array = array;
    copy.width_bytes = a.row_bytes();
    copy.height = a.height;
    copy.depth = std::max(a.depth, 1u);
    return cuda.cuMemcpy3D(&copy) == 0;
}

bool needs_64_bit(const Variant &v) { return std::strstr(v.text, "%w") != nullptr; }

std::string make_ptx(const Variant &v)
{
    std::string body = ".version 4.1\n.target sm_52\n", array_parameters;
    for (const char *kind : {"t_", "s_"})
        for (const ArrayCase &a : kArrays) array_parameters += std::string(", .param .u64 ") + kind + a.name;
    body += k64Bit ? ".address_size 64\n.visible .entry k(.param .u64 pin, .param .u64 pout, .param .u64 ptexf, .param .u64 ptexi" +
                         array_parameters + ")\n{\n"
                   : ".address_size 32\n.visible .entry k(.param .u32 pin, .param .u32 pout)\n{\n";
    body += ".reg .u32 %r<32>;\n.reg .f32 %f<8>;\n.reg .u32 %i<8>;\n.reg .u16 %h<8>;\n"
            ".reg .u64 %l<8>;\n.reg .pred %p<8>;\n";
    if (std::strstr(v.text, "%d1")) body += ".reg .f64 %d<8>;\n";
    if (k64Bit) body += ".reg .u64 %w<16>;\n";
    body += "mov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmov.u32 %r3, %tid.x;\n"
            "mad.lo.s32 %r4, %r1, %r2, %r3;\nsetp.lt.s32 %p7, %r4, 100;\nshl.b32 %r4, %r4, 4;\n";
    if (k64Bit)
        body += "ld.param.u64 %w5, [pin];\nld.param.u64 %w6, [pout];\ncvt.s64.s32 %w4, %r4;\n"
                "add.s64 %w7, %w5, %w4;\nadd.s64 %w8, %w6, %w4;\n"
                "ld.global.v4.u32 {%r10, %r11, %r12, %r13}, [%w7];\n";
    else
        body += "ld.param.u32 %r5, [pin];\nld.param.u32 %r6, [pout];\n"
                "add.s32 %r7, %r5, %r4;\nadd.s32 %r8, %r6, %r4;\n"
                "ld.global.v4.u32 {%r10, %r11, %r12, %r13}, [%r7];\n";
    // Operand i takes input word i (64-bit operands take words 2i, 2i+1 mod 4).
    for (int i = 0; v.srcs[i]; ++i) {
        const std::string word = "%r1" + std::to_string(i);
        const std::string r = reg_for(v.srcs[i], i + 1);
        switch (v.srcs[i]) {
        case 'f': body += "mov.b32 " + r + ", " + word + ";\n"; break;
        case 'h': body += "cvt.u16.u32 " + r + ", " + word + ";\n"; break;
        case 'l':
            body += "mov.b64 " + r + ", {" + word + ", %r1" + std::to_string((i + 1) % 4) + "};\n";
            break;
        case 'p': body += "and.b32 %r9, " + word + ", 1;\nsetp.ne.u32 " + r + ", %r9, 0;\n"; break;
        default: body += "mov.u32 " + r + ", " + word + ";\n"; break;
        }
    }
    std::string text = v.text;
    auto replace = [&](const std::string &key, const std::string &value) {
        for (std::size_t at; (at = text.find(key)) != std::string::npos;) text.replace(at, key.size(), value);
    };
    replace("{d}", reg_for(v.dst, 0));
    for (int i = 0; v.srcs[i]; ++i) replace(std::string("{") + char('a' + i) + "}", reg_for(v.srcs[i], i + 1));
    if (k64Bit) {
        // The variants address this thread's output record, and shared
        // memory, with 32-bit registers.
        replace("[%r8", "[%w8");
        replace("mov.u32 %r12, opsh;", "mov.u64 %w12, opsh;");
        replace("add.u32 %r12, %r12, %r13;", "cvt.u64.u32 %w13, %r13; add.s64 %w12, %w12, %w13;");
        replace("[%r12]", "[%w12]");
    }
    body += text + "\n";
    switch (v.dst) {
    case 'f': body += "mov.b32 %r14, %f0;\nmov.u32 %r15, 0;\n"; break;
    case 'h': body += "cvt.u32.u16 %r14, %h0;\nmov.u32 %r15, 0;\n"; break;
    case 'l': body += "mov.b64 {%r14, %r15}, %l0;\n"; break;
    case 'p': body += "selp.u32 %r14, 1, 0, %p0;\nmov.u32 %r15, 0;\n"; break;
    default: body += "mov.u32 %r14, %i0;\nmov.u32 %r15, 0;\n"; break;
    }
    body += k64Bit ? "st.global.v4.u32 [%w8]" : "st.global.v4.u32 [%r8]";
    body += ", {%r14, %r15, %r10, %r11};\nret;\n}\n";
    return body;
}

std::vector<std::uint32_t> make_inputs(std::size_t records, std::uint32_t seed)
{
    std::mt19937 rng(seed);
    static const std::uint32_t specials[] = {
        0x00000000, 0x80000000, 0x3f800000, 0xbf800000, 0x7f800000, 0xff800000, 0x7fc00000,
        0x00000001, 0x007fffff, 0x80000001, 0x00800000, 0x7f7fffff, 0xff7fffff, 0x4b000000,
        0x4effffff, 0x4f000000, 0xcf000000, 0x4f800000, 0x3f000000, 0x40490fdb, 0x0000001f,
        0x00000020, 0x00000021, 0xffffffff, 0x7fffffff, 0x0000ffff, 0x00008000, 0x00000080};
    std::uniform_real_distribution<float> uniform(-100.0f, 100.0f);
    std::vector<std::uint32_t> words(records * 4);
    for (std::size_t i = 0; i < words.size(); ++i) {
        const std::uint32_t pick = rng() % 8;
        std::uint32_t w;
        if (pick == 0) w = specials[rng() % (sizeof(specials) / 4)];
        else if (pick < 4) {
            const float f = uniform(rng) * std::ldexp(1.0f, static_cast<int>(rng() % 40) - 20);
            std::memcpy(&w, &f, 4);
        } else if (pick < 6) w = rng() % 64;
        else w = rng();
        words[i] = w;
    }
    return words;
}

} // namespace

int main(int argc, char **argv)
{
    std::string device_selector;
    std::size_t count = 65536;
    std::uint32_t block = 256;
    std::string filter;
    bool no_contraction = false;
    bool cpu_reference = false;
    bool int64 = true;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--device" && i + 1 < argc) device_selector = argv[++i];
        else if (arg == "--count" && i + 1 < argc) count = static_cast<std::size_t>(std::atoi(argv[++i]));
        else if (arg == "--block" && i + 1 < argc) block = static_cast<std::uint32_t>(std::atoi(argv[++i]));
        else if (arg == "--filter" && i + 1 < argc) filter = argv[++i];
        else if (arg == "--no-contract") no_contraction = true;
        else if (arg == "--no-int64") int64 = false;
        else if (arg == "--cpu-reference") cpu_reference = true;
    }
    // Whole warps only: shfl from a lane past the end of the block is undefined.
    if (block == 0 || block % 32 != 0 || block > 1024) {
        std::fprintf(stderr, "--block must be a multiple of 32 up to 1024\n");
        return 2;
    }
    count = (count + block - 1) / block * block;
    Cuda cuda;
    if (!cpu_reference && !cuda.load()) {
        std::fprintf(stderr, "native CUDA unavailable\n");
        return 2;
    }
    pxvk::vk::Device device;
    std::string error;
    if (!device.initialize(device_selector, error)) {
        std::fprintf(stderr, "vulkan: %s\n", error.c_str());
        return 2;
    }
    std::printf("device: %s (warp subgroup %u)\n", device.caps().name.c_str(), device.caps().warp_subgroup_size);
    pxvk::ptx::CompileOptions options;
    options.native_ftz = device.caps().native_ftz;
    options.preserve_denorm = device.caps().preserve_denorm;
    options.preserve_nan = device.caps().preserve_nan;
    options.float_atomic_add = device.caps().float_atomic_add;
    options.shader_clock = device.caps().shader_clock;
    options.subgroup_shuffle = device.caps().subgroup_shuffle;
    options.subgroup_ballot = device.caps().subgroup_ballot;
    if (device.caps().maximal_reconvergence) options.warp_sync = pxvk::ptx::CompileOptions::WarpSync::maximal;
    options.no_contraction = no_contraction;
    options.int64 = int64 && device.caps().int64;
    std::printf("%d-bit kernels, %s shaderInt64\n", k64Bit ? 64 : 32, options.int64 ? "with" : "without");

    const std::size_t bytes = count * 16;
    CUdeviceptr native_in = 0, native_out = 0;
    if (!cpu_reference) {
        cuda.cuMemAlloc(&native_in, bytes);
        cuda.cuMemAlloc(&native_out, bytes);
    }
    std::uint64_t native_textures[2] = {};
    if (!cpu_reference && k64Bit) {
        LinearResource resource;
        const TextureDescription description; // coordinates and elements as they are
        resource.address = native_in;
        resource.bytes = bytes;
        for (int i = 0; i < 2; ++i) {
            resource.format = i == 0 ? kFormatFloat : kFormatInt32;
            resource.channels = i == 0 ? 4 : 1;
            if (cuda.cuTexObjectCreate(&native_textures[i], &resource, &description, nullptr) != 0) {
                std::fprintf(stderr, "cuTexObjectCreate failed\n");
                return 2;
            }
        }
    }
    void *native_arrays[kArrayCount] = {};
    std::uint64_t native_objects[2 * kArrayCount] = {}; // textures, then surfaces
    if (!cpu_reference && k64Bit) {
        for (std::size_t i = 0; i < kArrayCount; ++i) {
            const ArrayCase &a = kArrays[i];
            const ArrayDescriptor descriptor{a.width, a.height, a.depth, a.format, a.channels, 2 /* CUDA_ARRAY3D_SURFACE_LDST */};
            TextureDescription description;
            for (int d = 0; d < 3; ++d) description.words[d] = 3; // CU_TR_ADDRESS_MODE_BORDER
            description.words[4] = a.format == kFormatUint32 ? 1 : 0; // CU_TRSF_READ_AS_INTEGER
            ArrayResource resource;
            if (cuda.cuArray3DCreate(&native_arrays[i], &descriptor) != 0) {
                std::fprintf(stderr, "cuArray3DCreate failed\n");
                return 2;
            }
            resource.array = native_arrays[i];
            if (cuda.cuTexObjectCreate(&native_objects[i], &resource, &description, nullptr) != 0 ||
                cuda.cuSurfObjectCreate(&native_objects[kArrayCount + i], &resource) != 0) {
                std::fprintf(stderr, "cannot create objects for array %s\n", a.name);
                return 2;
            }
        }
    }
    // Vulkan layout: input at heap offset 0, output after it, then the arrays.
    const std::uint32_t base = 0x10000;
    std::size_t heap_bytes = (bytes * 2 + pxvk::ptx::kArrayAlignment - 1) / pxvk::ptx::kArrayAlignment * pxvk::ptx::kArrayAlignment;
    std::size_t array_offsets[kArrayCount];
    std::uint64_t objects[2 * kArrayCount];
    for (std::size_t i = 0; i < kArrayCount; ++i) {
        const ArrayCase &a = kArrays[i];
        array_offsets[i] = heap_bytes;
        objects[i] = objects[kArrayCount + i] =
            pxvk::ptx::array_object(static_cast<std::uint32_t>(base + heap_bytes), a.width, a.height,
                                    std::max(a.depth, 1u), a.half(), a.channels);
        heap_bytes += (a.bytes() + pxvk::ptx::kArrayAlignment - 1) / pxvk::ptx::kArrayAlignment * pxvk::ptx::kArrayAlignment;
    }
    device.set_heap_base(base);
    device.ensure_heap(heap_bytes, error);

    int failed_variants = 0;
    std::uint32_t seed = 1;
    for (const Variant &v : kVariants) {
        if (!filter.empty() && std::string(v.text).find(filter) == std::string::npos) continue;
        if (cpu_reference && !v.reference) continue;
        if (!k64Bit && needs_64_bit(v)) continue;
        const std::string ptx = make_ptx(v);
        const std::vector<std::uint32_t> input = make_inputs(count, seed++);
        std::vector<std::uint32_t> native(count * 4), vulkan(count * 4);

        if (cpu_reference) {
            for (std::size_t r = 0; r < count; r += 32) {
                const Warp d = v.reference(&input[r * 4]);
                for (int lane = 0; lane < 32; ++lane) native[(r + lane) * 4] = d[lane];
            }
        } else {
            CUmodule module = nullptr;
            CUfunction function = nullptr;
            char jit_log[1024] = "";
            int jit_options[] = {5 /* CU_JIT_ERROR_LOG_BUFFER */, 6 /* CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES */};
            void *jit_values[] = {jit_log, reinterpret_cast<void *>(std::uintptr_t{sizeof(jit_log)})};
            if (cuda.cuModuleLoadDataEx(&module, ptx.c_str(), 2, jit_options, jit_values) != 0 ||
                cuda.cuModuleGetFunction(&function, module, "k") != 0) {
                std::printf("%-40s native JIT failed: %s\n", v.text, jit_log);
                ++failed_variants;
                continue;
            }
            cuda.cuMemcpyHtoD(native_in, input.data(), bytes);
            void *params[4 + 2 * kArrayCount] = {&native_in, &native_out, &native_textures[0], &native_textures[1]};
            for (std::size_t i = 0; i < 2 * kArrayCount; ++i) params[4 + i] = &native_objects[i];
            for (std::size_t i = 0; uses_arrays(v) && i < kArrayCount; ++i) {
                std::vector<std::uint32_t> contents = array_contents(i);
                copy_array(cuda, native_arrays[i], kArrays[i], contents.data(), true);
            }
            cuda.cuLaunchKernel(function, static_cast<unsigned>(count / block), 1, 1, block, 1, 1, 0, nullptr, params,
                                nullptr);
            if (const int result = cuda.cuCtxSynchronize(); result != 0)
                std::printf("%-40s native launch failed: %d\n", v.text, result);
            cuda.cuMemcpyDtoH(native.data(), native_out, bytes);
            cuda.cuModuleUnload(module);
        }

        try {
            const auto parsed = pxvk::ptx::parse(ptx);
            const auto kernel = pxvk::ptx::compile_kernel(parsed, "k", options);
            auto *shader = device.create_shader(kernel.spirv, kernel.info.launch_block_bytes,
                                                kernel.info.warp_synchronous, false, error);
            const std::uint32_t launch_params[2] = {base, static_cast<std::uint32_t>(base + bytes)};
            std::uint64_t launch_params64[4 + 2 * kArrayCount] = {
                base, base + bytes, pxvk::ptx::texture_object(base, static_cast<std::uint32_t>(count), 4),
                pxvk::ptx::texture_object(base, static_cast<std::uint32_t>(count * 4), 1)};
            std::copy(std::begin(objects), std::end(objects), launch_params64 + 4);
            for (std::size_t i = 0; uses_arrays(v) && i < kArrayCount; ++i)
                if (!device.upload(array_offsets[i], array_contents(i).data(), kArrays[i].bytes(), error))
                    throw std::runtime_error(error);
            std::vector<std::uint8_t> launch(kernel.info.launch_block_bytes, 0);
            if (k64Bit) std::memcpy(launch.data(), launch_params64, sizeof(launch_params64));
            else std::memcpy(launch.data(), launch_params, sizeof(launch_params));
            pxvk::vk::DispatchShape shape;
            shape.grid[0] = static_cast<std::uint32_t>(count / block);
            shape.block[0] = block;
            shape.shared_bytes = kernel.info.static_shared_bytes; // sizes the pipeline's shared memory
            if (!shader || !device.upload(0, input.data(), bytes, error) ||
                !device.dispatch(shader, shape, launch.data(), launch.size(), error) ||
                !device.download(vulkan.data(), bytes, bytes, error))
                throw std::runtime_error(error);
        } catch (const std::exception &e) {
            std::printf("%-40s pxvk failed: %s\n", v.text, e.what());
            ++failed_variants;
            continue;
        }

        std::size_t mismatches = 0;
        int max_ulp = 0;
        std::string example;
        for (std::size_t r = 0; r < count; ++r) {
            const std::uint32_t *n = &native[r * 4], *g = &vulkan[r * 4];
            if (n[0] == g[0] && n[1] == g[1]) continue;
            // NaN payloads are not portable (NVIDIA canonicalizes to
            // 0x7fffffff); any NaN matches any NaN.
            auto is_nan = [](std::uint32_t w) { return (w & 0x7f800000u) == 0x7f800000u && (w & 0x007fffffu); };
            if (v.dst == 'f' && is_nan(n[0]) && is_nan(g[0])) continue;
            ++mismatches;
            if (v.dst == 'f') {
                const std::int64_t a = (n[0] & 0x80000000u) ? -std::int64_t(n[0] & 0x7fffffff) : n[0];
                const std::int64_t b = (g[0] & 0x80000000u) ? -std::int64_t(g[0] & 0x7fffffff) : g[0];
                max_ulp = static_cast<int>(std::min<std::int64_t>(std::max<std::int64_t>(max_ulp, std::llabs(a - b)), 1 << 30));
            }
            if (example.size() < 400) {
                char text[160];
                const std::uint32_t *in = &input[r * 4];
                std::snprintf(text, sizeof(text), "\n      in=%08x %08x %08x %s=%08x:%08x pxvk=%08x:%08x",
                              in[0], in[1], in[2], cpu_reference ? "cpu" : "native", n[0], n[1], g[0], g[1]);
                example += text;
            }
        }
        for (std::size_t i = 0; uses_arrays(v) && !cpu_reference && i < kArrayCount; ++i) {
            const std::size_t words = kArrays[i].bytes() / 4;
            std::vector<std::uint32_t> ours(words), theirs(words);
            if (!copy_array(cuda, native_arrays[i], kArrays[i], theirs.data(), false) ||
                !device.download(ours.data(), array_offsets[i], kArrays[i].bytes(), error)) {
                ++mismatches;
                example += "\n      cannot read array " + std::string(kArrays[i].name);
                continue;
            }
            for (std::size_t w = 0; w < words; ++w) {
                if (ours[w] == theirs[w]) continue;
                ++mismatches;
                if (example.size() >= 400) continue;
                char text[160];
                std::snprintf(text, sizeof(text), "\n      array %s word %zu: native=%08x pxvk=%08x", kArrays[i].name, w,
                              theirs[w], ours[w]);
                example += text;
            }
        }
        if (mismatches == 0) {
            std::printf("%-40s exact\n", v.text);
        } else {
            ++failed_variants;
            std::printf("%-40s %zu/%zu mismatches%s%s\n", v.text, mismatches, count,
                        v.dst == 'f' ? (" max_ulp=" + std::to_string(max_ulp)).c_str() : "", example.c_str());
        }
        std::fflush(stdout);
    }
    std::printf("%d variant(s) differ\n", failed_variants);
    return failed_variants == 0 ? 0 : 1;
}
