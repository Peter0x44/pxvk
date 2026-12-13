/* Launches for the tracer to capture and pxvk-replay to replay, in the style
 * of NVIDIA FleX in Batman: Arkham Knight: pointers and texture objects in a
 * .const structure as well as in parameters, texture objects on linear
 * memory, and float atomics whose result depends on thread order. 64-bit
 * only: pxvk supports texture objects only there. */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <cuda.h>

#define COUNT 1024u

static const char *const ptx =
    ".version 3.2\n.target sm_30\n.address_size 64\n"
    ".const .align 8 .b8 params[40];\n" /* output, positions (float4), indices (s32), scale, two u32 */
    /* output[i] = positions[indices[i]].x * scale + positions[i].w + 1, all
     * through the .const structure. The 1 is a u32 followed by a 0: together
     * they look like the first texture object the driver hands out. */
    ".visible .entry gather() {\n"
    "  .reg .u64 %rd<6>; .reg .s32 %r<8>; .reg .f32 %f<12>;\n"
    "  mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
    "  mad.lo.s32 %r3, %r0, %r1, %r2;\n"
    "  ld.const.u64 %rd0, [params]; ld.const.u64 %rd1, [params+8]; ld.const.u64 %rd2, [params+16];\n"
    "  ld.const.f32 %f0, [params+24];\n"
    "  tex.1d.v4.s32.s32 {%r4, %r5, %r6, %r7}, [%rd2, {%r3}];\n"
    "  tex.1d.v4.f32.s32 {%f1, %f2, %f3, %f4}, [%rd1, {%r4}];\n"
    "  tex.1d.v4.f32.s32 {%f5, %f6, %f7, %f8}, [%rd1, {%r3}];\n"
    "  mad.rn.f32 %f9, %f1, %f0, %f8;\n"
    "  ld.const.u32 %r0, [params+32]; cvt.rn.f32.u32 %f10, %r0; add.f32 %f9, %f9, %f10;\n"
    "  mul.wide.s32 %rd3, %r3, 4; add.s64 %rd4, %rd0, %rd3;\n"
    "  st.global.f32 [%rd4], %f9;\n  ret;\n}\n"
    /* sums[i & 7] += positions[i].y, in whatever order the threads come, and
     * a pointer to sums[i & 7] stored in pointers[i]. */
    ".visible .entry accumulate(.param .u64 sums, .param .u64 positions, .param .u64 pointers) {\n"
    "  .reg .u64 %rd<9>; .reg .s32 %r<5>; .reg .f32 %f<6>;\n"
    "  ld.param.u64 %rd0, [sums]; ld.param.u64 %rd1, [positions]; ld.param.u64 %rd5, [pointers];\n"
    "  cvta.to.global.u64 %rd2, %rd0;\n"
    "  mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
    "  mad.lo.s32 %r3, %r0, %r1, %r2;\n"
    "  tex.1d.v4.f32.s32 {%f1, %f2, %f3, %f4}, [%rd1, {%r3}];\n"
    "  and.b32 %r4, %r3, 7; mul.wide.s32 %rd3, %r4, 4; add.s64 %rd4, %rd2, %rd3;\n"
    "  atom.global.add.f32 %f5, [%rd4], %f2;\n"
    "  mul.wide.s32 %rd6, %r3, 8; add.s64 %rd7, %rd5, %rd6; add.s64 %rd8, %rd0, %rd3;\n"
    "  st.global.u64 [%rd7], %rd8;\n  ret;\n}\n"
    /* Threads that return before barriers the others wait at, as in FleX's
     * CalculateBounds: those past the last element, whole warps of them, and
     * then every thread whose number is a multiple of 3, by a branch around
     * the return. The rest rotate values through shared memory, round after
     * round, in a loop with a barrier (its trip count is a parameter) and one
     * without (its trip count varies). Thread 1 sums the block at the end. */
    ".visible .entry partial(.param .u64 output, .param .u64 input, .param .u32 count, .param .u32 rounds) {\n"
    "  .reg .u64 %rd<12>; .reg .s32 %r<24>; .reg .pred %p<12>;\n"
    "  .shared .align 4 .b8 slots[1024];\n"
    "  ld.param.u64 %rd0, [output]; ld.param.u64 %rd1, [input];\n"
    "  ld.param.u32 %r0, [count]; ld.param.u32 %r1, [rounds];\n"
    "  mov.u32 %r2, %ctaid.x; mov.u32 %r3, %ntid.x; mov.u32 %r4, %tid.x;\n"
    "  mad.lo.s32 %r5, %r2, %r3, %r4;\n"
    "  setp.ge.s32 %p0, %r5, %r0;\n"
    "  @%p0 bra DONE;\n"
    "  mul.wide.s32 %rd2, %r5, 4; add.s64 %rd3, %rd1, %rd2; add.s64 %rd4, %rd0, %rd2;\n"
    "  ld.global.u32 %r6, [%rd3];\n"
    "  mul.wide.s32 %rd5, %r4, 4; mov.u64 %rd6, slots; add.s64 %rd7, %rd6, %rd5;\n"
    "  st.shared.u32 [%rd7], %r6;\n"
    "  bar.sync 0;\n"
    "  rem.s32 %r7, %r4, 3; setp.ne.s32 %p1, %r7, 0;\n"
    "  @%p1 bra STAY;\n"
    "  st.global.u32 [%rd4], %r6;\n" /* not only a return: stays supported natively */
    "  bra STAY;\n"
    "STAY:\n"
    "  @%p1 bra ON;\n"
    "  ret;\n"
    "ON:\n"
    "  mov.u32 %r8, 0;\n"
    "ROUND:\n"
    /* the slot three before, whose thread is also still here */
    "  sub.s32 %r9, %r4, 3; setp.lt.s32 %p2, %r9, 0; selp.b32 %r9, %r4, %r9, %p2;\n"
    "  mul.wide.s32 %rd8, %r9, 4; add.s64 %rd9, %rd6, %rd8;\n"
    "  ld.shared.u32 %r10, [%rd9];\n"
    "  and.b32 %r11, %r4, 7;\n"
    "INNER:\n"
    "  mad.lo.s32 %r10, %r10, 31, %r11; sub.s32 %r11, %r11, 1;\n"
    "  setp.ge.s32 %p3, %r11, 0;\n"
    "  @%p3 bra INNER;\n"
    "  bar.sync 0;\n"
    "  st.shared.u32 [%rd7], %r10;\n"
    "  bar.sync 0;\n"
    "  add.s32 %r8, %r8, 1; setp.lt.s32 %p4, %r8, %r1;\n"
    "  @%p4 bra ROUND;\n"
    "  st.global.u32 [%rd4], %r10;\n"
    "  setp.ne.s32 %p5, %r4, 1;\n"
    "  @%p5 bra DONE;\n"
    "  mov.u32 %r12, 0; mov.u32 %r13, 0; mov.u64 %rd10, %rd6;\n"
    "SUM:\n"
    "  mad.lo.s32 %r14, %r2, %r3, %r12; setp.ge.s32 %p6, %r14, %r0;\n"
    "  @%p6 bra SUMMED;\n" /* slots past the last element were never written */
    "  ld.shared.u32 %r15, [%rd10]; xor.b32 %r13, %r13, %r15;\n"
    "  add.s64 %rd10, %rd10, 4; add.s32 %r12, %r12, 1; setp.lt.s32 %p7, %r12, 256;\n"
    "  @%p7 bra SUM;\n"
    "SUMMED:\n"
    "  st.global.u32 [%rd4], %r13;\n"
    "DONE:\n  ret;\n}\n";

static HMODULE driver;

/* Not inlined: the tracer hooks GetProcAddress during cuInit. */
static __attribute__((noinline)) FARPROC entry_point(const char *name)
{
    return GetProcAddress(driver, name);
}

#define CALL(name, type, ...)                                                           \
    do {                                                                                \
        __typeof__(type) fn = (__typeof__(type))entry_point(name);                      \
        const CUresult r = fn != NULL ? fn(__VA_ARGS__) : CUDA_ERROR_NOT_FOUND;         \
        if (r != CUDA_SUCCESS) {                                                        \
            fprintf(stderr, "%s failed: %d\n", name, (int)r);                           \
            return 1;                                                                   \
        }                                                                               \
    } while (0)

typedef CUresult(CUDAAPI *texture_fn)(CUtexObject *, const CUDA_RESOURCE_DESC *, const CUDA_TEXTURE_DESC *,
                                      const CUDA_RESOURCE_VIEW_DESC *);
typedef CUresult(CUDAAPI *launch_fn)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int,
                                     unsigned int, unsigned int, CUstream, void **, void **);
typedef CUresult(CUDAAPI *alloc_fn)(CUdeviceptr *, size_t);
typedef CUresult(CUDAAPI *upload_fn)(CUdeviceptr, const void *, size_t);
typedef CUresult(CUDAAPI *function_fn)(CUfunction *, CUmodule, const char *);

int main(void)
{
    static float positions[COUNT][4];
    static int32_t indices[COUNT];
    static float output[COUNT];
    CUdevice device;
    CUcontext context;
    CUmodule module;
    CUfunction gather, accumulate, partial;
    CUdeviceptr positions_memory, indices_memory, output_memory, sums_memory, pointers_memory, constants;
    size_t constants_bytes = 0;
    CUtexObject positions_object = 0, indices_object = 0;
    CUDA_RESOURCE_DESC resource;
    CUDA_TEXTURE_DESC texture;

    driver = LoadLibraryA("nvcuda.dll");
    if (driver == NULL) return 1;
    CALL("cuInit", CUresult(CUDAAPI *)(unsigned int), 0);
    CALL("cuDeviceGet", CUresult(CUDAAPI *)(CUdevice *, int), &device, 0);
    CALL("cuCtxCreate_v2", CUresult(CUDAAPI *)(CUcontext *, unsigned int, CUdevice), &context, 0, device);
    CALL("cuModuleLoadDataEx", CUresult(CUDAAPI *)(CUmodule *, const void *, unsigned int, CUjit_option *, void **),
         &module, ptx, 0, NULL, NULL);
    CALL("cuModuleGetFunction", function_fn, &gather, module, "gather");
    CALL("cuModuleGetFunction", function_fn, &accumulate, module, "accumulate");
    CALL("cuModuleGetFunction", function_fn, &partial, module, "partial");
    CALL("cuModuleGetGlobal_v2", CUresult(CUDAAPI *)(CUdeviceptr *, size_t *, CUmodule, const char *), &constants,
         &constants_bytes, module, "params");

    for (unsigned int i = 0; i < COUNT; ++i) {
        for (unsigned int c = 0; c < 4; ++c) positions[i][c] = (float)((i * 7919u + c * 104729u) % 10007u) / 977.0f;
        indices[i] = (int32_t)((i * 389u) % COUNT);
    }
    CALL("cuMemAlloc_v2", alloc_fn, &positions_memory, sizeof(positions));
    CALL("cuMemAlloc_v2", alloc_fn, &indices_memory, sizeof(indices));
    CALL("cuMemAlloc_v2", alloc_fn, &output_memory, sizeof(output));
    CALL("cuMemAlloc_v2", alloc_fn, &sums_memory, 8 * sizeof(float));
    CALL("cuMemAlloc_v2", alloc_fn, &pointers_memory, COUNT * sizeof(uint64_t));
    CALL("cuMemcpyHtoD_v2", upload_fn, positions_memory, positions, sizeof(positions));
    CALL("cuMemcpyHtoD_v2", upload_fn, indices_memory, indices, sizeof(indices));
    CALL("cuMemcpyHtoD_v2", upload_fn, sums_memory, positions, 8 * sizeof(float));

    memset(&resource, 0, sizeof(resource));
    memset(&texture, 0, sizeof(texture));
    texture.addressMode[0] = texture.addressMode[1] = texture.addressMode[2] = CU_TR_ADDRESS_MODE_CLAMP;
    resource.resType = CU_RESOURCE_TYPE_LINEAR;
    resource.res.linear.devPtr = positions_memory;
    resource.res.linear.format = CU_AD_FORMAT_FLOAT;
    resource.res.linear.numChannels = 4;
    resource.res.linear.sizeInBytes = sizeof(positions);
    CALL("cuTexObjectCreate", texture_fn, &positions_object, &resource, &texture, NULL);
    resource.res.linear.devPtr = indices_memory;
    resource.res.linear.format = CU_AD_FORMAT_SIGNED_INT32;
    resource.res.linear.numChannels = 1;
    resource.res.linear.sizeInBytes = sizeof(indices);
    texture.flags = CU_TRSF_READ_AS_INTEGER;
    CALL("cuTexObjectCreate", texture_fn, &indices_object, &resource, &texture, NULL);

    {
        struct {
            uint64_t output, positions, indices;
            float scale, pad;
            uint32_t one, zero;
        } values = {output_memory, positions_object, indices_object, 1.5f, 0.0f, 1, 0};
        size_t no_bytes = 0;
        void *no_parameters[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, &values, CU_LAUNCH_PARAM_BUFFER_SIZE, &no_bytes,
                                 CU_LAUNCH_PARAM_END};
        if (constants_bytes != sizeof(values)) return 1;
        CALL("cuMemcpyHtoD_v2", upload_fn, constants, &values, sizeof(values));
        CALL("cuLaunchKernel", launch_fn, gather, COUNT / 128, 1, 1, 128, 1, 1, 0, NULL, NULL, no_parameters);
    }
    {
        uint64_t parameters[3] = {sums_memory, positions_object, pointers_memory};
        size_t bytes = sizeof(parameters);
        void *extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, parameters, CU_LAUNCH_PARAM_BUFFER_SIZE, &bytes,
                         CU_LAUNCH_PARAM_END};
        for (int i = 0; i < 2; ++i)
            CALL("cuLaunchKernel", launch_fn, accumulate, COUNT / 128, 1, 1, 128, 1, 1, 0, NULL, NULL, extra);
    }
    {
        /* 3 blocks of 256: the last has 10 elements, the one before is full. */
        struct {
            uint64_t output, input;
            uint32_t count, rounds;
        } parameters = {pointers_memory, indices_memory, 522, 1};
        size_t bytes = sizeof(parameters);
        void *extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, &parameters, CU_LAUNCH_PARAM_BUFFER_SIZE, &bytes,
                         CU_LAUNCH_PARAM_END};
        for (parameters.rounds = 1; parameters.rounds < 4; ++parameters.rounds)
            CALL("cuLaunchKernel", launch_fn, partial, 3, 1, 1, 256, 1, 1, 0, NULL, NULL, extra);
    }
    CALL("cuMemcpyDtoH_v2", CUresult(CUDAAPI *)(void *, CUdeviceptr, size_t), output, output_memory, sizeof(output));
    for (unsigned int i = 0; i < COUNT; ++i) {
        const float expected = positions[indices[i]][0] * 1.5f + positions[i][3] + 1.0f;
        const float error = output[i] - expected;
        if (error > 1e-4f || error < -1e-4f) {
            fprintf(stderr, "output %u is %g, expected %g\n", i, output[i], expected);
            return 1;
        }
    }
    {
        /* Repeats must leave what one launch leaves. */
        float sums[8];
        CALL("cuMemcpyDtoH_v2", CUresult(CUDAAPI *)(void *, CUdeviceptr, size_t), sums, sums_memory, sizeof(sums));
        for (unsigned int s = 0; s < 8; ++s) {
            double expected = positions[s / 4][s % 4];
            for (unsigned int i = s; i < COUNT; i += 8) expected += 2.0 * positions[i][1];
            if (sums[s] > expected + 0.1 || sums[s] < expected - 0.1) {
                fprintf(stderr, "sum %u is %g, expected %g\n", s, sums[s], expected);
                return 1;
            }
        }
    }
    CALL("cuTexObjectDestroy", CUresult(CUDAAPI *)(CUtexObject), positions_object);
    CALL("cuCtxDestroy_v2", CUresult(CUDAAPI *)(CUcontext), context);
    printf("capture smoke ok\n");
    return 0;
}
