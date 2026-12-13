/* Runs APEX Turbulence's kind of GPU work through the tracer on the native
 * driver: a kernel writes a 3D array through a surface object, another reads
 * it through a texture object, and a Direct3D 11 3D texture is shared. Every
 * entry point comes from GetProcAddress on "nvcuda.dll", as PhysX 3 GPU and
 * APEX do it, including one the tracer does not export (cuDeviceGetUuid). */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#define COBJMACROS
#include <d3d11.h>

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <cuda.h>

#if defined(_WIN64)
#define PTX_HEADER ".version 4.1\n.target sm_50\n.address_size 64\n"
#define PTX_POINTER "u64"
#else
#define PTX_HEADER ".version 4.1\n.target sm_50\n.address_size 32\n"
#define PTX_POINTER "u32"
#endif

static const char *const ptx =
    PTX_HEADER
    ".visible .entry fill(.param .u64 surface) {\n"
    "  .reg .u64 %rd1; .reg .u32 %r<6>; .reg .f32 %f1;\n"
    "  ld.param.u64 %rd1, [surface];\n"
    "  mov.u32 %r0, %tid.x; mov.u32 %r1, %tid.y; mov.u32 %r2, %tid.z;\n"
    "  mad.lo.u32 %r3, %r2, 4, %r1; mad.lo.u32 %r3, %r3, 4, %r0;\n"
    "  cvt.rn.f32.u32 %f1, %r3; shl.b32 %r4, %r0, 2;\n"
    "  sust.b.3d.b32.zero [%rd1, {%r4, %r1, %r2, %r2}], {%f1};\n"
    "  ret;\n}\n"
    ".visible .entry read(.param .u64 texture, .param ." PTX_POINTER " output) {\n"
    "  .reg .u64 %rd1; .reg ." PTX_POINTER " %rp<3>; .reg .u32 %r<6>; .reg .f32 %f<8>;\n"
    "  ld.param.u64 %rd1, [texture]; ld.param." PTX_POINTER " %rp0, [output];\n"
    "  mov.u32 %r0, %tid.x; mov.u32 %r1, %tid.y; mov.u32 %r2, %tid.z;\n"
    "  cvt.rn.f32.u32 %f0, %r0; cvt.rn.f32.u32 %f1, %r1; cvt.rn.f32.u32 %f2, %r2;\n"
    "  add.f32 %f0, %f0, 0f3F000000; add.f32 %f1, %f1, 0f3F000000; add.f32 %f2, %f2, 0f3F000000;\n"
    "  tex.3d.v4.f32.f32 {%f4, %f5, %f6, %f7}, [%rd1, {%f0, %f1, %f2, %f2}];\n"
    "  mad.lo.u32 %r3, %r2, 4, %r1; mad.lo.u32 %r3, %r3, 4, %r0; shl.b32 %r3, %r3, 2;\n"
#if defined(_WIN64)
    "  cvt.u64.u32 %rp1, %r3; add.u64 %rp2, %rp0, %rp1;\n"
#else
    "  add.u32 %rp2, %rp0, %r3;\n"
#endif
    "  st.global.f32 [%rp2], %f4;\n  ret;\n}\n";

static HMODULE driver;

/* Not inlined: the tracer hooks GetProcAddress during cuInit, and main would
 * otherwise keep the import's earlier value in a register. */
static __attribute__((noinline)) FARPROC entry_point(const char *name)
{
    return GetProcAddress(driver, name);
}

#define CALL(name, type, ...)                                                        \
    do {                                                                             \
        typedef CUresult(CUDAAPI *fn)type;                                           \
        FARPROC raw = entry_point(name);                                             \
        fn function;                                                                 \
        CUresult r;                                                                  \
        memcpy(&function, &raw, sizeof(function));                                   \
        if (function == NULL) return fprintf(stderr, "%s is missing\n", name), 2;    \
        r = function(__VA_ARGS__);                                                   \
        if (r != CUDA_SUCCESS) return fprintf(stderr, "%s: %d\n", name, (int)r), 3;  \
    } while (0)

/* Registers a 3D texture on the CUDA device's adapter; skipped without one. */
static int share_texture(void)
{
    ID3D11Device *device = NULL;
    ID3D11Texture3D *texture = NULL;
    IDXGIFactory1 *factory = NULL;
    IDXGIAdapter1 *adapter = NULL;
    CUgraphicsResource resource;
    CUarray array;
    const GUID factory_id = {0x770aae78, 0xf26f, 0x4dba, {0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87}};
    D3D11_TEXTURE3D_DESC d = {8, 8, 8, 1, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D11_USAGE_DEFAULT,
                              D3D11_BIND_SHADER_RESOURCE, 0, 0};
    if (FAILED(CreateDXGIFactory1(&factory_id, (void **)&factory))) return puts("no DXGI: sharing skipped"), 0;
    for (UINT i = 0; IDXGIFactory1_EnumAdapters1(factory, i, &adapter) == S_OK; ++i) {
        DXGI_ADAPTER_DESC1 desc;
        IDXGIAdapter1_GetDesc1(adapter, &desc);
        if (desc.VendorId == 0x10de) break;
        IDXGIAdapter1_Release(adapter);
        adapter = NULL;
    }
    if (adapter == NULL) return puts("no NVIDIA adapter: sharing skipped"), 0;
    if (FAILED(D3D11CreateDevice((IDXGIAdapter *)adapter, D3D_DRIVER_TYPE_UNKNOWN, NULL, 0, NULL, 0,
                                 D3D11_SDK_VERSION, &device, NULL, NULL)) ||
        FAILED(ID3D11Device_CreateTexture3D(device, &d, NULL, &texture)))
        return fputs("D3D11 setup failed\n", stderr), 4;
    {
        CUdevice cuda_device;
        CALL("cuD3D11GetDevice", (CUdevice *, IDXGIAdapter *), &cuda_device, (IDXGIAdapter *)adapter);
    }
    CALL("cuGraphicsD3D11RegisterResource", (CUgraphicsResource *, ID3D11Resource *, unsigned int), &resource,
         (ID3D11Resource *)texture, 0);
    CALL("cuGraphicsMapResources", (unsigned int, CUgraphicsResource *, CUstream), 1, &resource, NULL);
    CALL("cuGraphicsSubResourceGetMappedArray", (CUarray *, CUgraphicsResource, unsigned int, unsigned int), &array,
         resource, 0, 0);
    CALL("cuGraphicsUnmapResources", (unsigned int, CUgraphicsResource *, CUstream), 1, &resource, NULL);
    CALL("cuGraphicsUnregisterResource", (CUgraphicsResource), resource);
    ID3D11Texture3D_Release(texture);
    ID3D11Device_Release(device);
    return 0;
}

int main(void)
{
    CUdevice device;
    CUcontext context;
    CUmodule module;
    CUfunction fill, read;
    CUarray array;
    CUsurfObject surface;
    CUtexObject texture;
    CUdeviceptr output;
    CUuuid uuid;
    float values[64];
    CUDA_ARRAY3D_DESCRIPTOR descriptor = {4, 4, 4, CU_AD_FORMAT_FLOAT, 1, CUDA_ARRAY3D_SURFACE_LDST};
    CUDA_RESOURCE_DESC resource;
    CUDA_TEXTURE_DESC sampling;

    driver = LoadLibraryA("nvcuda.dll");
    if (driver == NULL) return fputs("nvcuda.dll not found\n", stderr), 1;
    CALL("cuInit", (unsigned int), 0);
    CALL("cuDeviceGet", (CUdevice *, int), &device, 0);
    CALL("cuDeviceGetUuid", (CUuuid *, CUdevice), &uuid, device);
    CALL("cuCtxCreate_v2", (CUcontext *, unsigned int, CUdevice), &context, 0, device);
    CALL("cuModuleLoadDataEx", (CUmodule *, const void *, unsigned int, CUjit_option *, void **), &module, ptx, 0,
         NULL, NULL);
    CALL("cuModuleGetFunction", (CUfunction *, CUmodule, const char *), &fill, module, "fill");
    CALL("cuModuleGetFunction", (CUfunction *, CUmodule, const char *), &read, module, "read");
    CALL("cuArray3DCreate_v2", (CUarray *, const CUDA_ARRAY3D_DESCRIPTOR *), &array, &descriptor);
    CALL("cuMemAlloc_v2", (CUdeviceptr *, size_t), &output, sizeof(values));
    memset(&resource, 0, sizeof(resource));
    resource.resType = CU_RESOURCE_TYPE_ARRAY;
    resource.res.array.hArray = array;
    memset(&sampling, 0, sizeof(sampling));
    for (int i = 0; i < 3; ++i) sampling.addressMode[i] = CU_TR_ADDRESS_MODE_CLAMP;
    sampling.filterMode = CU_TR_FILTER_MODE_LINEAR;
    CALL("cuSurfObjectCreate", (CUsurfObject *, const CUDA_RESOURCE_DESC *), &surface, &resource);
    CALL("cuTexObjectCreate", (CUtexObject *, const CUDA_RESOURCE_DESC *, const CUDA_TEXTURE_DESC *, const void *),
         &texture, &resource, &sampling, NULL);
    {
        /* As APEX launches: a packed parameter buffer. */
        struct {
            unsigned long long texture;
            CUdeviceptr output;
        } parameters = {texture, output};
        size_t surface_size = sizeof(surface);
        size_t size = sizeof(parameters.texture) + sizeof(parameters.output);
        void *fill_extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, &surface, CU_LAUNCH_PARAM_BUFFER_SIZE, &surface_size,
                              CU_LAUNCH_PARAM_END};
        void *read_extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, &parameters, CU_LAUNCH_PARAM_BUFFER_SIZE, &size,
                              CU_LAUNCH_PARAM_END};
        typedef unsigned int u;
        CALL("cuLaunchKernel", (CUfunction, u, u, u, u, u, u, u, CUstream, void **, void **), fill, 1, 1, 1, 4, 4, 4,
             0, NULL, NULL, fill_extra);
        CALL("cuLaunchKernel", (CUfunction, u, u, u, u, u, u, u, CUstream, void **, void **), read, 1, 1, 1, 4, 4, 4,
             0, NULL, NULL, read_extra);
    }
    CALL("cuMemcpyDtoH_v2", (void *, CUdeviceptr, size_t), values, output, sizeof(values));
    for (int i = 0; i < 64; ++i)
        if (values[i] != (float)i) return fprintf(stderr, "texel %d is %g\n", i, values[i]), 5;
    {
        const int shared = share_texture();
        if (shared != 0) return shared;
    }
    CALL("cuTexObjectDestroy", (CUtexObject), texture);
    CALL("cuSurfObjectDestroy", (CUsurfObject), surface);
    CALL("cuArrayDestroy", (CUarray), array);
    CALL("cuCtxDestroy_v2", (CUcontext), context);
    puts("array, texture object and surface object smoke passed");
    return 0;
}
