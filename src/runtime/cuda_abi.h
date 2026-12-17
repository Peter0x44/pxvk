#ifndef PXVK_CUDA_ABI_H
#define PXVK_CUDA_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#define PXVK_CUDAAPI __stdcall
#define PXVK_EXPORT extern "C" __declspec(dllexport)
#else
#define PXVK_CUDAAPI
#define PXVK_EXPORT extern "C"
#endif

typedef int32_t CUresult;
typedef int32_t CUdevice;
typedef uintptr_t CUdeviceptr; /* the width of the process's pointers */
typedef uint64_t CUtexObject;  /* 64-bit in 32-bit processes too */
typedef uint64_t CUsurfObject;
typedef struct CUctx_st *CUcontext;
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
typedef struct CUstream_st *CUstream;
typedef struct CUtexref_st *CUtexref;
typedef struct CUsurfref_st *CUsurfref;
typedef struct CUevent_st *CUevent;
typedef int32_t CUdevice_attribute;
typedef int32_t CUarray_format;
typedef int32_t CUfilter_mode;
typedef int32_t CUaddress_mode;
typedef int32_t CUfunc_cache;
typedef int32_t CUsharedconfig;
typedef int32_t CUfunction_attribute;

typedef struct CUuuid_st {
    unsigned char bytes[16];
} CUuuid;

typedef struct CUdevprop_st {
    int maxThreadsPerBlock;
    int maxThreadsDim[3];
    int maxGridSize[3];
    int sharedMemPerBlock;
    int totalConstantMemory;
    int SIMDWidth;
    int memPitch;
    int regsPerBlock;
    int clockRate;
    int textureAlign;
} CUdevprop;

typedef struct CUarray_st *CUarray;
typedef struct CUgraphicsResource_st *CUgraphicsResource;

/* CUDA_ARRAY_DESCRIPTOR and CUDA_ARRAY3D_DESCRIPTOR. */
typedef struct PxvkArrayDesc {
    size_t width, height;
    CUarray_format format;
    uint32_t channels;
} PxvkArrayDesc;

typedef struct PxvkArray3DDesc {
    size_t width, height, depth;
    CUarray_format format;
    uint32_t channels;
    uint32_t flags;
} PxvkArray3DDesc;

/* CUDA_MEMCPY2D and CUDA_MEMCPY3D. */
typedef struct PxvkCopy2DSide {
    size_t x_bytes, y;
    int32_t memory_type;
    void *host;
    CUdeviceptr device;
    CUarray array;
    size_t pitch;
} PxvkCopy2DSide;

typedef struct PxvkCopy2D {
    PxvkCopy2DSide source, destination;
    size_t width_bytes, height;
} PxvkCopy2D;

typedef struct PxvkCopy3DSide {
    size_t x_bytes, y, z, lod;
    int32_t memory_type;
    void *host;
    CUdeviceptr device;
    CUarray array;
    void *reserved;
    size_t pitch, height;
} PxvkCopy3DSide;

typedef struct PxvkCopy3D {
    PxvkCopy3DSide source, destination;
    size_t width_bytes, height, depth;
} PxvkCopy3D;

/* CUDA_RESOURCE_DESC. res is a union; only the members pxvk supports are
   declared. */
typedef struct PxvkResourceDesc {
    int32_t type; /* CUresourcetype */
    union {
        struct {
            CUdeviceptr pointer;
            CUarray_format format;
            uint32_t channels;
            size_t bytes;
        } linear;
        struct {
            CUarray handle;
        } array;
        int32_t reserved[32];
    } res;
    uint32_t flags;
} PxvkResourceDesc;

typedef struct PxvkTextureDesc {
    CUaddress_mode address_mode[3];
    CUfilter_mode filter_mode;
    uint32_t flags;
    uint32_t max_anisotropy;
    CUfilter_mode mipmap_filter_mode;
    float mipmap_level_bias, min_mipmap_level, max_mipmap_level;
    float border_color[4];
    int32_t reserved[12];
} PxvkTextureDesc;

/* CUDA_RESOURCE_VIEW_DESC */
typedef struct PxvkResourceViewDesc {
    int32_t format;
    size_t width, height, depth;
    uint32_t first_level, last_level, first_layer, last_layer;
    uint32_t reserved[16];
} PxvkResourceViewDesc;

enum {
    PXVK_RESOURCE_TYPE_ARRAY = 0,
    PXVK_RESOURCE_TYPE_LINEAR = 2,
    PXVK_MEMORY_TYPE_HOST = 1,
    PXVK_MEMORY_TYPE_DEVICE = 2,
    PXVK_MEMORY_TYPE_ARRAY = 3,
    PXVK_ADDRESS_MODE_BORDER = 3,
    PXVK_FILTER_MODE_POINT = 0,
    PXVK_ARRAY_SURFACE_LDST = 2,
    PXVK_FORMAT_UINT32 = 0x03,
    PXVK_FORMAT_SINT32 = 0x0a,
    PXVK_FORMAT_HALF = 0x10,
    PXVK_FORMAT_FLOAT = 0x20
};

/* Graphics interop (cuGraphics*). */
enum {
    PXVK_GRAPHICS_REGISTER_SURFACE_LDST = 4,
    PXVK_GRAPHICS_REGISTER_TEXTURE_GATHER = 8,
    PXVK_GRAPHICS_MAP_NONE = 0,
    PXVK_GRAPHICS_MAP_READ_ONLY = 1,
    PXVK_GRAPHICS_MAP_WRITE_DISCARD = 2
};

enum {
    CUDA_SUCCESS = 0,
    CUDA_ERROR_INVALID_VALUE = 1,
    CUDA_ERROR_OUT_OF_MEMORY = 2,
    CUDA_ERROR_NOT_INITIALIZED = 3,
    CUDA_ERROR_DEINITIALIZED = 4,
    CUDA_ERROR_NO_DEVICE = 100,
    CUDA_ERROR_INVALID_DEVICE = 101,
    CUDA_ERROR_INVALID_IMAGE = 200,
    CUDA_ERROR_INVALID_CONTEXT = 201,
    CUDA_ERROR_ALREADY_MAPPED = 208,
    CUDA_ERROR_NO_BINARY_FOR_GPU = 209,
    CUDA_ERROR_NOT_MAPPED = 211,
    CUDA_ERROR_NOT_MAPPED_AS_ARRAY = 212,
    CUDA_ERROR_NOT_MAPPED_AS_POINTER = 213,
    CUDA_ERROR_INVALID_PTX = 218,
    CUDA_ERROR_INVALID_SOURCE = 300,
    CUDA_ERROR_FILE_NOT_FOUND = 301,
    CUDA_ERROR_OPERATING_SYSTEM = 304,
    CUDA_ERROR_INVALID_HANDLE = 400,
    CUDA_ERROR_NOT_FOUND = 500,
    CUDA_ERROR_NOT_READY = 600,
    CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES = 701,
    CUDA_ERROR_NOT_SUPPORTED = 801,
    CUDA_ERROR_UNKNOWN = 999
};

enum {
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 1,
    CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X = 2,
    CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y = 3,
    CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z = 4,
    CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X = 5,
    CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y = 6,
    CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z = 7,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK = 8,
    CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY = 9,
    CU_DEVICE_ATTRIBUTE_WARP_SIZE = 10,
    CU_DEVICE_ATTRIBUTE_MAX_PITCH = 11,
    CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK = 12,
    CU_DEVICE_ATTRIBUTE_CLOCK_RATE = 13,
    CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT = 14,
    CU_DEVICE_ATTRIBUTE_GPU_OVERLAP = 15,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16,
    CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT = 17,
    CU_DEVICE_ATTRIBUTE_INTEGRATED = 18,
    CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY = 19,
    CU_DEVICE_ATTRIBUTE_COMPUTE_MODE = 20,
    CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS = 31,
    CU_DEVICE_ATTRIBUTE_ECC_ENABLED = 32,
    CU_DEVICE_ATTRIBUTE_PCI_BUS_ID = 33,
    CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID = 34,
    CU_DEVICE_ATTRIBUTE_TCC_DRIVER = 35,
    CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE = 36,
    CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH = 37,
    CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE = 38,
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR = 39,
    CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING = 41,
    CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID = 50,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR = 81,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76,
    /* Undocumented: PhysXDevice64.dll finds the CUDA device of the GPU that
       NVAPI names for PhysX by it. */
    CU_DEVICE_ATTRIBUTE_NVAPI_GPU_ID = 0x20080402
};

static const uintptr_t PXVK_LAUNCH_PARAM_END = 0;
static const uintptr_t PXVK_LAUNCH_PARAM_BUFFER_POINTER = 1;
static const uintptr_t PXVK_LAUNCH_PARAM_BUFFER_SIZE = 2;

#pragma pack(push, 1)
typedef struct PxvkFatbinHeader {
    uint32_t magic;
    uint16_t version;
    uint16_t header_size;
    uint64_t files_size;
} PxvkFatbinHeader;
#pragma pack(pop)

typedef struct PxvkFatbinWrapper {
    uint32_t magic;
    uint32_t version;
    const PxvkFatbinHeader *data;
    const void *filename_or_fatbins;
} PxvkFatbinWrapper;

#endif
