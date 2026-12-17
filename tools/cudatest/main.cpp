// pxvk-cudatest: a small CUDA application, to test nvcuda.dll as games use it.
//
//   pxvk-cudatest <cudart DLL> <output file>
//
// opcheck and replay use the compiler and the Vulkan layer directly and never
// load nvcuda.dll. This program goes through NVIDIA's own CUDA runtime
// (cudart32_NN.dll or cudart64_NN.dll, from the PhysX System Software or a
// game), which loads nvcuda.dll and finds the kernels, variables and textures
// registered here, as it does for PhysX 2.x and FleX. Started directly it runs
// on the NVIDIA driver, and through pxvk-launch on pxvk.
//
// The kernels use only arithmetic that is exact everywhere, so the expected
// results are computed here and the test needs no NVIDIA driver. Every call's
// return code goes to the output file (pxvk-launch has no console), which
// tools/check.py compares between the driver and pxvk.
//
// Exit codes: 0 passed, 1 failed, 2 could not start, 3 no CUDA device.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <d3d11.h>
#include <dxgi.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

// Types of cuda_runtime_api.h and driver_types.h, the same in every version
// used here (4.1 to 6.5).
struct Dim3 {
    unsigned x, y, z;
};
struct ChannelDesc {
    int x, y, z, w, kind;
};
struct TextureReference {
    int normalized, filter, address[3];
    ChannelDesc channel;
    int srgb;
    int reserved[32]; // newer fields, all zero
};
struct ResourceDesc {
    int type;
    union {
        struct {
            void *pointer;
            ChannelDesc channel;
            std::size_t size;
        } linear;
        std::int64_t size[7];
    } resource;
};
struct TextureDesc {
    int fields[32]; // point filtering and no conversion are all zero
};
struct Extent {
    std::size_t width, height, depth;
};
struct Copy3DSide {
    void *array;
    Extent position;
    void *pointer;
    std::size_t pitch, width, height;
};
struct Copy3D {
    Copy3DSide source, destination;
    Extent extent; // in elements
    int kind;
};
constexpr int kToDevice = 1, kFromDevice = 2;
constexpr int kResourceArray = 0, kResourceLinear = 2;
constexpr int kAddressBorder = 3;
constexpr unsigned kArraySurface = 2; // cudaArraySurfaceLoadStore
constexpr ChannelDesc kFloat4 = {32, 32, 32, 32, 2}, kUint = {32, 0, 0, 0, 1};
constexpr Extent kGrid = {6, 5, 4}; // the 3D array

constexpr unsigned kThreads = 64;
constexpr unsigned kCount = kThreads * 50;
constexpr unsigned kLaunches = 20; // of each kernel in one round

#ifdef _WIN64
#define PTR "u64"
#define OFFSET(to, index) "  mul.wide.u32 " to ", " index ", 4;\n"
#define ADDRESS_SIZE "64"
#else
#define PTR "u32"
#define OFFSET(to, index) "  shl.b32 " to ", " index ", 2;\n"
#define ADDRESS_SIZE "32"
#endif

const char kPtx[] =
    ".version 3.2\n.target sm_30\n.address_size " ADDRESS_SIZE "\n"
    ".const .align 4 .b8 table[16];\n"
    ".global .align 4 .b8 total[4];\n"
    ".global .texref points;\n"
    // Reads a global buffer, shared memory written by a neighbour before a
    // barrier, a constant and a texture reference, and counts in a global.
    ".visible .entry mix(.param ." PTR " p_out, .param ." PTR " p_in, .param .u32 p_count, .param .u32 p_seed) {\n"
    "  .reg ." PTR " %a<12>; .reg .u32 %r<24>; .reg .f32 %f<4>;\n"
    "  .shared .align 4 .b8 slots[256];\n"
    "  ld.param." PTR " %a0, [p_out]; ld.param." PTR " %a1, [p_in];\n"
    "  ld.param.u32 %r0, [p_count]; ld.param.u32 %r1, [p_seed];\n"
    "  mov.u32 %r2, %ctaid.x; mov.u32 %r3, %ntid.x; mov.u32 %r4, %tid.x;\n"
    "  mad.lo.u32 %r5, %r2, %r3, %r4;\n"
    "  add.u32 %r6, %r5, %r1; rem.u32 %r7, %r6, %r0;\n"
    OFFSET("%a2", "%r7")
    "  add." PTR " %a3, %a1, %a2; ld.global.u32 %r8, [%a3];\n"
    "  mov." PTR " %a4, slots;\n"
    OFFSET("%a5", "%r4")
    "  add." PTR " %a6, %a4, %a5; st.shared.u32 [%a6], %r8;\n"
    "  bar.sync 0;\n"
    "  add.u32 %r9, %r4, 1; and.b32 %r10, %r9, 63;\n"
    OFFSET("%a5", "%r10")
    "  add." PTR " %a6, %a4, %a5; ld.shared.u32 %r11, [%a6];\n"
    "  and.b32 %r12, %r5, 3; mov." PTR " %a7, table;\n"
    OFFSET("%a8", "%r12")
    "  add." PTR " %a9, %a7, %a8; ld.const.u32 %r13, [%a9];\n"
    "  tex.1d.v4.f32.s32 {%f0, %f1, %f2, %f3}, [points, {%r5}];\n"
    "  cvt.rzi.u32.f32 %r14, %f1;\n"
    "  mad.lo.u32 %r15, %r8, 31, %r11; xor.b32 %r16, %r15, %r13; add.u32 %r17, %r16, %r14;\n"
    OFFSET("%a10", "%r5")
    "  add." PTR " %a11, %a0, %a10; st.global.u32 [%a11], %r17;\n"
    "  atom.global.add.u32 %r18, [total], %r8;\n"
    "  ret;\n}\n"
#ifdef _WIN64
    // Reads the same points through a texture object.
    ".visible .entry fetch(.param .u64 p_out, .param .u64 p_points) {\n"
    "  .reg .u64 %a<4>; .reg .u32 %r<6>; .reg .f32 %f<4>;\n"
    "  ld.param.u64 %a0, [p_out]; ld.param.u64 %a1, [p_points];\n"
    "  mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
    "  mad.lo.u32 %r3, %r0, %r1, %r2;\n"
    "  tex.1d.v4.f32.s32 {%f0, %f1, %f2, %f3}, [%a1, {%r3}];\n"
    "  cvt.rzi.u32.f32 %r4, %f2;\n"
    "  mul.wide.u32 %a2, %r3, 4; add.s64 %a3, %a0, %a2; st.global.u32 [%a3], %r4;\n"
    "  ret;\n}\n"
    // Reads a 3D array through a texture object, from one element outside it
    // on every side.
    ".visible .entry sample(.param .u64 p_out, .param .u64 p_grid) {\n"
    "  .reg .u64 %a<4>; .reg .u32 %r<16>; .reg .f32 %f<4>;\n"
    "  ld.param.u64 %a0, [p_out]; ld.param.u64 %a1, [p_grid];\n"
    "  mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
    "  mad.lo.u32 %r3, %r0, %r1, %r2;\n"
    "  rem.u32 %r4, %r3, 8; sub.s32 %r4, %r4, 1; cvt.rn.f32.s32 %f0, %r4;\n"
    "  div.u32 %r5, %r3, 8; rem.u32 %r5, %r5, 7; sub.s32 %r5, %r5, 1; cvt.rn.f32.s32 %f1, %r5;\n"
    "  div.u32 %r6, %r3, 56; rem.u32 %r6, %r6, 6; sub.s32 %r6, %r6, 1; cvt.rn.f32.s32 %f2, %r6;\n"
    "  tex.3d.v4.u32.f32 {%r7, %r8, %r9, %r10}, [%a1, {%f0, %f1, %f2, %f2}];\n"
    "  mul.wide.u32 %a2, %r3, 4; add.s64 %a3, %a0, %a2; st.global.u32 [%a3], %r7;\n"
    "  ret;\n}\n"
    // Adds the thread's number to its element through a surface object. Most
    // threads are outside the array.
    ".visible .entry add_number(.param .u64 p_grid) {\n"
    "  .reg .u64 %a<4>; .reg .u32 %r<16>;\n"
    "  ld.param.u64 %a1, [p_grid];\n"
    "  mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
    "  mad.lo.u32 %r3, %r0, %r1, %r2;\n"
    "  rem.u32 %r4, %r3, 6; shl.b32 %r4, %r4, 2; div.u32 %r5, %r3, 6; rem.u32 %r5, %r5, 5; div.u32 %r6, %r3, 30;\n"
    "  suld.b.3d.b32.zero {%r7}, [%a1, {%r4, %r5, %r6, %r6}];\n"
    "  add.u32 %r8, %r7, %r3;\n"
    "  sust.b.3d.b32.zero [%a1, {%r4, %r5, %r6, %r6}], {%r8};\n"
    "  ret;\n}\n"
#endif
    ;

// A fat binary holding the PTX uncompressed (src/ptx/fatbin.cpp reads the
// same format; nvcc writes it).
std::vector<std::uint64_t> fat_binary()
{
    constexpr std::size_t kHeader = 80;
    const std::size_t payload = (sizeof(kPtx) + 7) & ~std::size_t{7};
    std::vector<std::uint64_t> words((16 + kHeader + payload) / 8);
    auto *bytes = reinterpret_cast<unsigned char *>(words.data());
    const auto put = [&](std::size_t offset, auto value) { std::memcpy(bytes + offset, &value, sizeof(value)); };
    put(0, std::uint32_t{0xBA55ED50});
    put(4, std::uint16_t{1});
    put(6, std::uint16_t{16});
    put(8, static_cast<std::uint64_t>(kHeader + payload));
    put(16, std::uint16_t{1}); // PTX
    put(18, std::uint16_t{0x101});
    put(20, static_cast<std::uint32_t>(kHeader));
    put(24, static_cast<std::uint32_t>(payload));
    put(36, std::uint32_t{64}); // where in the header the compile options are
    put(40, std::uint32_t{0x00030002}); // PTX 3.2
    put(44, std::uint32_t{30});
    put(48, static_cast<std::uint32_t>(sizeof(void *) * 8));
    put(56, static_cast<std::uint64_t>(sizeof(void *) == 8 ? 0x45 : 0x44)); // Windows, CUDA, bitness
    put(16 + 64, std::uint32_t{72}); // and their text, which is empty
    std::memcpy(bytes + 16 + kHeader, kPtx, sizeof(kPtx));
    return words;
}

HMODULE g_cudart;
FILE *g_out;
int g_failures;

void fail(const char *what)
{
    std::fprintf(g_out, "FAIL %s\n", what);
    ++g_failures;
}

template <class R, class... A>
R raw(const char *name, A... arguments)
{
    const auto function = reinterpret_cast<R(__stdcall *)(A...)>(reinterpret_cast<void *>(GetProcAddress(g_cudart, name)));
    if (function == nullptr) {
        std::fprintf(g_out, "FAIL %s is not exported\n", name);
        std::fclose(g_out);
        ExitProcess(2);
    }
    return function(arguments...);
}

// Calls a runtime function and writes its return code down.
template <class... A>
int code(const char *name, A... arguments)
{
    const int result = raw<int>(name, arguments...);
    std::fprintf(g_out, "%s -> %d\n", name, result);
    std::fflush(g_out);
    return result;
}

// The same for calls that must succeed.
template <class... A>
void call(const char *name, A... arguments)
{
    if (code(name, arguments...) != 0) fail(name);
}

// Calls nvcuda.dll itself.
template <class... A>
int driver_call(const char *name, A... arguments)
{
    const auto function =
        reinterpret_cast<int(__stdcall *)(A...)>(reinterpret_cast<void *>(GetProcAddress(GetModuleHandleA("nvcuda.dll"), name)));
    return function == nullptr ? -1 : function(arguments...);
}

// Their addresses are the runtime's names for the kernels and variables.
char g_mix, g_table[16], g_total[4];
#ifdef _WIN64
char g_fetch, g_sample, g_add_number;
#endif
TextureReference g_points;

void register_module(void **module)
{
    const auto kernel = [&](const void *host, const char *name) {
        raw<void>("__cudaRegisterFunction", module, host, const_cast<char *>(name), name, -1, static_cast<void *>(nullptr),
                  static_cast<void *>(nullptr), static_cast<void *>(nullptr), static_cast<void *>(nullptr),
                  static_cast<int *>(nullptr));
    };
    kernel(&g_mix, "mix");
#ifdef _WIN64
    kernel(&g_fetch, "fetch");
    kernel(&g_sample, "sample");
    kernel(&g_add_number, "add_number");
#endif
    const auto variable = [&](char *host, const char *name, int size, int constant) {
        raw<void>("__cudaRegisterVar", module, host, const_cast<char *>(name), name, 0, size, constant, 0);
    };
    variable(g_table, "table", sizeof(g_table), 1);
    variable(g_total, "total", sizeof(g_total), 0);
    g_points.channel = kFloat4;
    raw<void>("__cudaRegisterTexture", module, static_cast<const void *>(&g_points), reinterpret_cast<const void **>(const_cast<char *>("points")),
              "points", 1, 0, 0);
}

template <class T>
void argument(T value, std::size_t offset)
{
    if (raw<int>("cudaSetupArgument", static_cast<const void *>(&value), sizeof(value), offset) != 0) fail("cudaSetupArgument");
}

void configure(void *stream)
{
    if (raw<int>("cudaConfigureCall", Dim3{kCount / kThreads, 1, 1}, Dim3{kThreads, 1, 1}, std::size_t{0}, stream) != 0)
        fail("cudaConfigureCall");
}

#ifdef _WIN64
// A 3D array: copied to and from, sampled through a texture object and changed
// through a surface object, as APEX's TurbulenceFS does with the driver.
void array_round(void *out)
{
    constexpr std::size_t kElements = kGrid.width * kGrid.height * kGrid.depth;
    std::vector<std::uint32_t> contents(kElements), output(kCount);
    for (std::size_t i = 0; i < kElements; ++i) contents[i] = static_cast<std::uint32_t>(i * 7919 + 3);

    void *array = nullptr;
    call("cudaMalloc3DArray", &array, &kUint, kGrid, kArraySurface);
    if (array == nullptr) return fail("array allocation");
    const Copy3DSide in_array = {array, {}, nullptr, 0, 0, 0};
    const Copy3DSide in_memory = {nullptr, {}, contents.data(), kGrid.width * 4, kGrid.width, kGrid.height};
    Copy3D copy = {in_memory, in_array, kGrid, kToDevice};
    call("cudaMemcpy3D", &copy);

    ResourceDesc resource{};
    resource.type = kResourceArray;
    std::memcpy(&resource.resource, &array, sizeof(array));
    TextureDesc description{};
    for (int i = 0; i < 3; ++i) description.fields[i] = kAddressBorder;
    std::uint64_t texture = 0, surface = 0;
    call("cudaCreateTextureObject", &texture, &resource, &description, static_cast<void *>(nullptr));
    call("cudaCreateSurfaceObject", &surface, &resource);

    // Sampled once as copied, and once more after the surface store.
    for (const char *when : {"after a copy", "after a surface store"}) {
        configure(nullptr);
        argument(out, 0);
        argument(texture, 8);
        if (raw<int>("cudaLaunch", static_cast<const void *>(&g_sample)) != 0) fail("cudaLaunch sample");
        call("cudaMemcpy", static_cast<void *>(output.data()), static_cast<const void *>(out), output.size() * 4, kFromDevice);
        unsigned wrong = 0;
        for (unsigned i = 0; i < kCount; ++i) {
            // Unsigned, so that -1 is outside as well.
            const std::size_t x = i % 8 - std::size_t{1}, y = i / 8 % 7 - std::size_t{1}, z = i / 56 % 6 - std::size_t{1};
            const bool inside = x < kGrid.width && y < kGrid.height && z < kGrid.depth;
            wrong += output[i] != (inside ? contents[(z * kGrid.height + y) * kGrid.width + x] : 0);
        }
        std::fprintf(g_out, "sample %s: %u of %u words wrong\n", when, wrong, kCount);
        if (wrong != 0) fail("sample result");
        if (std::strcmp(when, "after a copy") != 0) break;

        configure(nullptr);
        argument(surface, 0);
        if (raw<int>("cudaLaunch", static_cast<const void *>(&g_add_number)) != 0) fail("cudaLaunch add_number");
        for (std::size_t i = 0; i < kElements; ++i) contents[i] += static_cast<std::uint32_t>(i);
    }

    std::vector<std::uint32_t> back(kElements);
    Copy3DSide to_memory = in_memory;
    to_memory.pointer = back.data();
    copy = {in_array, to_memory, kGrid, kFromDevice};
    call("cudaMemcpy3D", &copy);
    if (back != contents) fail("cudaMemcpy3D from the array");
    call("cudaDestroySurfaceObject", surface);
    call("cudaDestroyTextureObject", texture);
    call("cudaFreeArray", array);
}
#endif

// Calls nvcuda.dll and writes the return code down.
template <class... A>
int driver_code(const char *name, A... arguments)
{
    const int result = driver_call(name, arguments...);
    std::fprintf(g_out, "%s -> %d\n", name, result);
    std::fflush(g_out);
    return result;
}

// CUDA_MEMCPY2D of the driver API.
struct DriverCopy2D {
    std::size_t source_x, source_y;
    int source_type;
    const void *source_host;
    std::uintptr_t source_device; // CUdeviceptr: the width of a pointer
    void *source_array;
    std::size_t source_pitch;
    std::size_t destination_x, destination_y;
    int destination_type;
    void *destination_host;
    std::uintptr_t destination_device;
    void *destination_array;
    std::size_t destination_pitch;
    std::size_t width_bytes, height;
};
constexpr int kDriverDevice = 2, kDriverArray = 3;
constexpr unsigned kMapWriteDiscard = 2;

// Direct3D 11 interop as Batman: Arkham Knight's smoke uses it, through the
// driver API as APEX calls it: an RGBA32F texture is registered, mapped
// write-discard, filled with 2D copies from device memory and unmapped, in two
// frames, and read back through Direct3D. The texture's other rows must keep
// what Direct3D put there.
void d3d11_round()
{
    std::fprintf(g_out, "-- Direct3D 11 interop\n");
    // The first adapter the driver can share with; natively an NVIDIA one.
    IDXGIFactory1 *factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void **>(&factory)))) return fail("CreateDXGIFactory1");
    IDXGIAdapter1 *adapter = nullptr;
    for (UINT i = 0; factory->EnumAdapters1(i, &adapter) == S_OK; ++i) {
        int device = -1;
        if (driver_call("cuD3D11GetDevice", &device, static_cast<IDXGIAdapter *>(adapter)) == 0) break;
        adapter->Release();
        adapter = nullptr;
    }
    factory->Release();
    if (adapter == nullptr) return fail("no adapter cuD3D11GetDevice accepts");
    ID3D11Device *device = nullptr;
    ID3D11DeviceContext *context = nullptr;
    const HRESULT created = D3D11CreateDevice(adapter, D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, nullptr, 0,
                                              D3D11_SDK_VERSION, &device, nullptr, &context);
    adapter->Release();
    if (FAILED(created)) return fail("D3D11CreateDevice");

    constexpr UINT kWidth = 64, kHeight = 16, kRowFloats = kWidth * 4;
    std::vector<float> texels(kRowFloats * kHeight);
    for (std::size_t i = 0; i < texels.size(); ++i) texels[i] = static_cast<float>(i) * 0.25f;
    D3D11_TEXTURE2D_DESC desc = {};
    desc.Width = kWidth;
    desc.Height = kHeight;
    desc.MipLevels = desc.ArraySize = desc.SampleDesc.Count = 1;
    desc.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    desc.Usage = D3D11_USAGE_DEFAULT;
    desc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET; // as the game's
    const D3D11_SUBRESOURCE_DATA initial = {texels.data(), kRowFloats * 4, 0};
    ID3D11Texture2D *texture = nullptr, *readable = nullptr;
    device->CreateTexture2D(&desc, &initial, &texture);
    desc.Usage = D3D11_USAGE_STAGING;
    desc.BindFlags = 0;
    desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    device->CreateTexture2D(&desc, nullptr, &readable);
    void *source = nullptr;
    call("cudaMalloc", &source, std::size_t{kRowFloats * 4 * kHeight});
    if (texture == nullptr || readable == nullptr || source == nullptr) return fail("interop resources");

    void *resource = nullptr, *array = nullptr;
    if (driver_code("cuGraphicsD3D11RegisterResource", &resource, static_cast<ID3D11Resource *>(texture), 0u) != 0)
        return fail("cuGraphicsD3D11RegisterResource");
    driver_code("cuGraphicsUnmapResources", 1u, &resource, static_cast<void *>(nullptr)); // not mapped
    driver_code("cuGraphicsSubResourceGetMappedArray", &array, resource, 0u, 0u);       // not mapped
    // Two frames, each writing other rows of the texture.
    const struct {
        std::size_t first, count;
    } frames[2][2] = {{{3, 5}, {10, 2}}, {{0, 1}, {14, 2}}};
    for (int frame = 0; frame < 2; ++frame) {
        std::vector<float> rows(kRowFloats * kHeight);
        for (std::size_t i = 0; i < rows.size(); ++i) rows[i] = -static_cast<float>(i + frame * 10000) * 0.5f;
        call("cudaMemcpy", source, static_cast<const void *>(rows.data()), rows.size() * 4, kToDevice);
        driver_code("cuGraphicsResourceSetMapFlags_v2", resource, kMapWriteDiscard);
        driver_code("cuGraphicsMapResources", 1u, &resource, static_cast<void *>(nullptr));
        driver_code("cuGraphicsMapResources", 1u, &resource, static_cast<void *>(nullptr)); // already mapped
        driver_code("cuGraphicsResourceSetMapFlags_v2", resource, kMapWriteDiscard);       // while mapped
        driver_code("cuGraphicsSubResourceGetMappedArray", &array, resource, 0u, 0u);
        for (const auto &f : frames[frame]) {
            DriverCopy2D copy = {};
            copy.source_type = kDriverDevice;
            copy.source_device = reinterpret_cast<std::uintptr_t>(source) + f.first * kRowFloats * 4;
            copy.source_pitch = kRowFloats * 4;
            copy.destination_type = kDriverArray;
            copy.destination_array = array;
            copy.destination_y = f.first;
            copy.width_bytes = kRowFloats * 4;
            copy.height = f.count;
            driver_code("cuMemcpy2DAsync_v2", &copy, static_cast<void *>(nullptr));
            for (std::size_t i = f.first * kRowFloats; i < (f.first + f.count) * kRowFloats; ++i) texels[i] = rows[i];
        }
        driver_code("cuGraphicsUnmapResources", 1u, &resource, static_cast<void *>(nullptr));
        context->CopyResource(readable, texture);
        D3D11_MAPPED_SUBRESOURCE mapped = {};
        if (FAILED(context->Map(readable, 0, D3D11_MAP_READ, 0, &mapped))) return fail("ID3D11DeviceContext::Map");
        unsigned written = 0, kept = 0;
        for (UINT y = 0; y < kHeight; ++y) {
            const float *row = reinterpret_cast<const float *>(static_cast<const char *>(mapped.pData) + y * mapped.RowPitch);
            const bool copied = std::memcmp(row, &texels[y * kRowFloats], kRowFloats * 4) == 0;
            bool target = false;
            for (const auto &f : frames[frame]) target = target || (y >= f.first && y < f.first + f.count);
            (target ? written : kept) += copied;
        }
        context->Unmap(readable, 0);
        std::fprintf(g_out, "frame %d: %u rows written, %u kept, of %u\n", frame, written, kept, kHeight);
        if (written + kept != kHeight) fail("texture contents");
    }
    driver_code("cuGraphicsUnregisterResource", resource);
    call("cudaFree", source);
    readable->Release();
    texture->Release();
    context->Release();
    device->Release();
}

// Allocates, uploads, launches, checks and frees, as a frame of a game would.
void round(const char *title)
{
    std::fprintf(g_out, "-- %s\n", title);
    std::vector<std::uint32_t> input(kCount), output(kCount);
    std::vector<float> points(kCount * 4);
    for (unsigned i = 0; i < kCount; ++i) {
        input[i] = i * 2654435761u;
        for (unsigned j = 0; j < 4; ++j) points[i * 4 + j] = static_cast<float>((i * 37 + j * 1001) % 65521);
    }
    const std::uint32_t table[4] = {0x01234567u, 0x89abcdefu, 0xdeadbeefu, 0x00ff00ffu};
    const std::size_t bytes = input.size() * 4, point_bytes = points.size() * 4;

    void *in = nullptr, *out = nullptr, *texture = nullptr, *pinned = nullptr, *stream = nullptr;
    call("cudaMalloc", &in, bytes);
    call("cudaMalloc", &out, bytes);
    call("cudaMalloc", &texture, point_bytes);
    call("cudaMallocHost", &pinned, point_bytes);
    call("cudaStreamCreate", &stream);
    if (in == nullptr || out == nullptr || texture == nullptr || pinned == nullptr) return fail("allocation");
    std::memcpy(pinned, points.data(), point_bytes);
    call("cudaMemcpy", in, static_cast<const void *>(input.data()), bytes, kToDevice);
    call("cudaMemcpyAsync", texture, static_cast<const void *>(pinned), point_bytes, kToDevice, stream);
    call("cudaStreamSynchronize", stream);
    call("cudaMemset", out, 0x5a, bytes);
    call("cudaMemcpy", static_cast<void *>(output.data()), static_cast<const void *>(out), bytes, kFromDevice);
    for (std::uint32_t word : output)
        if (word != 0x5a5a5a5au) {
            fail("cudaMemset result");
            break;
        }

    const std::uint32_t zero = 0;
    call("cudaMemcpyToSymbol", static_cast<const void *>(g_table), static_cast<const void *>(table), sizeof(table), std::size_t{0},
         kToDevice);
    call("cudaMemcpyToSymbol", static_cast<const void *>(g_total), static_cast<const void *>(&zero), sizeof(zero), std::size_t{0},
         kToDevice);
    std::size_t offset = 1;
    call("cudaBindTexture", &offset, static_cast<const void *>(&g_points), static_cast<const void *>(texture), &kFloat4, point_bytes);
    if (offset != 0) fail("cudaBindTexture offset");

    std::uint32_t expected_total = 0;
    for (unsigned launch = 0; launch < kLaunches; ++launch) {
        configure(stream);
        argument(out, 0);
        argument(in, sizeof(void *));
        argument(kCount, 2 * sizeof(void *));
        argument(launch, 2 * sizeof(void *) + 4);
        if (raw<int>("cudaLaunch", static_cast<const void *>(&g_mix)) != 0) fail("cudaLaunch mix");
        for (std::uint32_t word : input) expected_total += word;
    }
    call("cudaDeviceSynchronize");
    call("cudaMemcpy", static_cast<void *>(output.data()), static_cast<const void *>(out), bytes, kFromDevice);
    unsigned wrong = 0;
    for (unsigned i = 0; i < kCount; ++i) {
        const unsigned seed = kLaunches - 1, next = i / kThreads * kThreads + (i + 1) % kThreads;
        const std::uint32_t want = ((input[(i + seed) % kCount] * 31 + input[(next + seed) % kCount]) ^ table[i & 3]) +
                                   static_cast<std::uint32_t>(points[i * 4 + 1]);
        wrong += output[i] != want;
    }
    std::fprintf(g_out, "mix: %u of %u words wrong\n", wrong, kCount);
    if (wrong != 0) fail("mix result");
    std::uint32_t total = 0;
    call("cudaMemcpyFromSymbol", static_cast<void *>(&total), static_cast<const void *>(g_total), sizeof(total), std::size_t{0},
         kFromDevice);
    if (total != expected_total) fail("global variable");
    call("cudaUnbindTexture", static_cast<const void *>(&g_points));

#ifdef _WIN64
    if (GetProcAddress(g_cudart, "cudaCreateTextureObject") != nullptr) { // CUDA 5.0
        ResourceDesc resource{};
        resource.type = kResourceLinear;
        resource.resource.linear = {texture, kFloat4, point_bytes};
        TextureDesc description{};
        std::uint64_t object = 0;
        call("cudaCreateTextureObject", &object, &resource, &description, static_cast<void *>(nullptr));
        configure(nullptr);
        argument(out, 0);
        argument(object, 8);
        if (raw<int>("cudaLaunch", static_cast<const void *>(&g_fetch)) != 0) fail("cudaLaunch fetch");
        call("cudaMemcpy", static_cast<void *>(output.data()), static_cast<const void *>(out), bytes, kFromDevice);
        wrong = 0;
        for (unsigned i = 0; i < kCount; ++i) wrong += output[i] != static_cast<std::uint32_t>(points[i * 4 + 2]);
        std::fprintf(g_out, "fetch: %u of %u words wrong\n", wrong, kCount);
        if (wrong != 0) fail("fetch result");
        call("cudaDestroyTextureObject", object);
        array_round(out);
    }
#endif

    call("cudaStreamDestroy", stream);
    call("cudaFreeHost", pinned);
    call("cudaFree", texture);
    call("cudaFree", out);
    call("cudaFree", in);
    // Games free addresses that are no longer valid when they exit.
    if (code("cudaFree", reinterpret_cast<void *>(std::uintptr_t{0x12345678})) == 0) fail("cudaFree of an invalid address");
}

// PhysX creates its own context, and on every scene change destroys it and
// creates another. The runtime uses that context and loads its modules again.
DWORD WINAPI own_contexts(void *)
{
    for (const char *title : {"own context", "second own context"}) {
        void *context = nullptr;
        if (driver_call("cuCtxCreate_v2", &context, 0u, 0) != 0 || context == nullptr) {
            fail("cuCtxCreate");
            return 0;
        }
        round(title);
        if (driver_call("cuCtxDestroy_v2", context) != 0) fail("cuCtxDestroy");
        driver_call("cuCtxGetCurrent", &context);
        std::fprintf(g_out, "context after cuCtxDestroy: %s\n", context == nullptr ? "none" : "one");
    }
    return 0;
}

// Runs a function in a thread of its own, which has no context at first.
void in_thread(DWORD(WINAPI *function)(void *))
{
    const HANDLE thread = CreateThread(nullptr, 0, function, nullptr, 0, nullptr);
    if (thread == nullptr) return fail("CreateThread");
    WaitForSingleObject(thread, INFINITE);
    CloseHandle(thread);
}

// The GPU PhysX chooses: PhysXDevice asks NVAPI and compares the devices' ids.
void physx_device(const std::string &folder)
{
    const char *name = sizeof(void *) == 8 ? "PhysXDevice64.dll" : "PhysXDevice.dll";
    const HMODULE device = LoadLibraryA((folder + name).c_str());
    if (device == nullptr) return;
    const auto init = reinterpret_cast<int(__cdecl *)(int)>(reinterpret_cast<void *>(GetProcAddress(device, "physxDevInit")));
    const auto ordinal =
        reinterpret_cast<int(__cdecl *)(int *)>(reinterpret_cast<void *>(GetProcAddress(device, "physxDevGetCudaOrdinal")));
    if (init == nullptr || ordinal == nullptr) return;
    int value = -1;
    init(0);
    ordinal(&value);
    std::fprintf(g_out, "physxDevGetCudaOrdinal: %d\n", value);
}

// Writes down whether this thread has a current context, and whether it is the
// one it had first. CUDART keeps the primary context's handle for good, so it
// must stay the same when the device is reset.
void current_context(const char *when)
{
    static void *first;
    void *context = nullptr;
    const int result = driver_call("cuCtxGetCurrent", &context);
    if (first == nullptr) first = context;
    std::fprintf(g_out, "context %s: cuCtxGetCurrent -> %d, %s\n", when, result,
                 context == nullptr ? "none" : context == first ? "the first" : "another");
}

DWORD WINAPI second_thread(void *)
{
    current_context("in a new thread");
    round("second thread");
    current_context("in the second thread");
    return 0;
}

} // namespace

int main(int argc, char **argv)
{
    if (argc != 3) {
        std::fprintf(stderr, "Usage: pxvk-cudatest <cudart DLL> <output file>\n");
        return 2;
    }
    g_out = std::fopen(argv[2], "w");
    if (g_out == nullptr) {
        std::fprintf(stderr, "cannot write %s\n", argv[2]);
        return 2;
    }
    g_cudart = LoadLibraryA(argv[1]);
    if (g_cudart == nullptr) {
        std::fprintf(g_out, "FAIL cannot load %s (error %lu)\n", argv[1], GetLastError());
        return 2;
    }

    const std::vector<std::uint64_t> binary = fat_binary();
    struct {
        std::uint32_t magic, version;
        const void *data;
        void *unused;
    } wrapper = {0x466243b1, 1, binary.data(), nullptr};
    void **module = raw<void **>("__cudaRegisterFatBinary", static_cast<void *>(&wrapper));
    register_module(module);

    int devices = 0;
    if (code("cudaGetDeviceCount", &devices) != 0 || devices == 0) return 3;
    char driver[MAX_PATH] = "";
    GetModuleFileNameA(GetModuleHandleA("nvcuda.dll"), driver, MAX_PATH);
    std::fprintf(g_out, "driver: %s\n", driver);
    // No context is created here, as in FleX: the runtime asks the driver for
    // the primary context.
    call("cudaSetDevice", 0);
    current_context("after cudaSetDevice");
    round("first thread");
    d3d11_round();
    current_context("after the first use");
    in_thread(second_thread);
    in_thread(own_contexts);
    call("cudaDeviceReset");
    current_context("after cudaDeviceReset");
    round("after cudaDeviceReset");
    current_context("at the end");

    const std::string path = argv[1];
    const std::size_t slash = path.find_last_of("\\/");
    physx_device(slash == std::string::npos ? std::string() : path.substr(0, slash + 1));
    raw<void>("__cudaUnregisterFatBinary", module);
    std::fprintf(g_out, "%s\n", g_failures == 0 ? "PASS" : "FAILED");
    std::fclose(g_out);
    return g_failures == 0 ? 0 : 1;
}
