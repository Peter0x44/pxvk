# 64-bit games

What pxvk needs for 64-bit GPU PhysX games, the current charter stage
([`charter.md`](charter.md)), what has been built so far, and the design for
the rest. The first game is Batman: Arkham Knight, and within it one effect
at a time: the paper debris first, then the smoke.

## Status (December 2026)

| Part | State |
|---|---|
| 64-bit tracer (`tools/nvcuda-trace`) | done, tested on the native driver |
| Native trace of Arkham Knight | done (RTX 5070 Laptop) |
| PTX compiler for 64-bit kernels | done for the debris, PhysX 3 GPU and APEX Particles; the 22 debris kernels match native in replays |
| 64-bit captures in `pxvk-replay` | done |
| zlib-compressed PTX (FleX) | done |
| 64-bit `nvcuda.dll`, NVAPI replacement and `pxvk-launch` | built, and tested outside the game with its CUDA runtime |
| Paper debris in the game | runs through the benchmark on an RTX 5070 Laptop and its Intel iGPU; looked right by eye on NVIDIA; on AMD, replays pass but the game has not been tried |
| 3D textures and surfaces (smoke) | done; all 68 kernels of the smoke match native in replays on NVIDIA, Intel and AMD, apart from three whose order or race native does not fix either and two copies of host memory |
| Direct3D 11 sharing (smoke) | done, through host memory; the smoke runs through the benchmark on an RTX 5070 Laptop (179 fps, native 186). One run of six lost the Vulkan device, not reproduced since |

Arkham Knight is the first 64-bit game to run on pxvk (December 2026).

## Batman: Arkham Knight

GOG version, traced natively on an RTX 5070 Laptop in December 2026 with both
effects and the rain option on.

### Running it

- The game needs the 64-bit Visual C++ 2010 runtime. It was missing after
  the GOG install here, and the game then exits at once with 0xC0000135.
- The effects, Interactive Smoke/Fog and Interactive Paper Debris, apply only
  after a restart. Before that, the game makes a few `cuInit` calls and
  launches no kernels. With the game closed they can be set in
  `BmGame\Config\BmSystemSettings.ini`: `bEnableInteractiveSmoke` and
  `bEnableInteractivePaperDebris` (not the `bDefault...` lines).
  `GFXSettings.BatmanArkhamKnight.xml` in `Documents\WB Games\Batman Arkham
  Knight` has the same options (`Interactive_Smoke`,
  `Interactive_Paper_Debris`) and wins where the two differ, so change both.
- pxvk's drop-in does not apply: it replaces a game's `PhysXLoader.dll`, which
  PhysX 3 games like this one do not ship. The game is to start through the
  64-bit `pxvk-launch.exe`, which also redirects NVAPI
  (`PhysXDevice64.dll` loads `nvapi64.dll`).
- Copying `nvcuda.dll` next to `BatmanAK.exe` might work without the launcher.
  PhysX 3 GPU, APEX, `PhysXDevice64.dll` and both of the game's CUDA runtimes
  (`cudart64_55.dll` for the debris, `cudart64_42_9.dll` for texture
  compression) load it by plain name, which searches the game's folder first.
  Unlike the 32-bit CUDART, they import no function that gives the System32
  path. The loaded `nvcuda.dll` would redirect NVAPI itself if it is loaded
  before `PhysXDevice64.dll` asks for it. This works for a test program
  using `cudart64_55.dll`; not tried with the game.

### Libraries

- **PhysX 3.3 with APEX 1.3**, from the PhysX System Software: the update
  GUID in `BatmanAK.exe`, `351C9090-206D-4915-AF80-86C5F4F22ECD`, selects
  `Engine\86C5F4F22ECD` with APEX 1.3.1.5 and `PhysX3Gpu_x64` 3.3.1.4, which
  carry PTX 4.1. The APEX DLLs in the game folder hold only cubins for sm_20
  to sm_50 and are not the ones used. These DLLs load `nvcuda.dll` by name
  and call the driver API directly.
- **NVIDIA FleX**, an early build: `GFSDK_DebrisRelease_x64.dll` exports
  `flexCreateSolver`, `flexUpdateSolver`, ... and uses the CUDA 5.5 runtime,
  `cudart64_55.dll`. Its PTX (3.2, sm_30) is zlib-compressed.

### What each effect needs

The trace has 1.36 million launches of 90 different kernels. A second run with
only the paper debris on launched FleX kernels and nothing else (334,000
launches), so the rest belongs to the smoke. The first run also had the
game's other two GameWorks options on, which should need nothing from pxvk:
enhanced light shafts (`bEnableVolumetricLighting`) come from
`GFSDK_GodraysLib.x64.dll`, which takes a Direct3D 11 device and does not
mention CUDA, and reviewers ran enhanced rain (`bEnableRainFX`) and the light
shafts on AMD cards. No trace has rain without smoke, though.

| | Paper debris | Smoke |
|---|---|---|
| Libraries | FleX | APEX TurbulenceFS and Particles, PhysX 3 GPU |
| Kernels used | 22 | 68 (36, 22 and 10) |
| Launches | 326,000 | 1,030,000 |
| How the driver is reached | `cudart64_55.dll` | directly |
| PTX | zlib-compressed | uncompressed |
| Textures | linear memory, through texture objects | linear memory, and 3D arrays |
| Surfaces | none | 2D and 3D |
| Direct3D 11 sharing | none | yes |

**Paper debris.** The 22 kernels are 19 of FleX's own and 3 of CUB's radix
sort. Beyond what pxvk's 32-bit kernels use, they need:

- 64-bit pointers: as parameters, and loaded from the constant `gParams`;
- `tex.1d` on linear memory through texture objects (`float4` and 32-bit
  integer elements), where 32-bit PhysX uses texture references;
- one `.f64` pattern, in `SolveVelocities`: `max` of a widened float and
  0.0, rounded back to `.f32`. Rounding is monotonic, so it equals an `.f32`
  `max` and needs no `shaderFloat64`;
- `vote.all` in the radix sort.

No launch uses dynamic shared memory, and blocks are 128, 256 or 512 threads.
The kernels contain 27 `atom.global.add.f32`, whose sums depend on the order
threads arrive. So two native runs may already differ, and how close pxvk has
to be must be measured against that.

**Smoke.** All 36 TurbulenceFS kernels use 3D textures, or 2D or 3D surfaces
(`TurbulenceFS_dynamicGrid*`, which Arkham Origins did not have).

- Every texture object on an array uses point sampling, border addressing
  and unnormalised coordinates. Elements are one 32-bit uint, one 32-bit
  float or four 16-bit floats, and arrays are at most 128x128x64. A read is
  therefore a bounds-checked element load, so arrays could live in pxvk's
  buffer heap instead of Vulkan images.
- Direct3D 11 sharing is one-way. The game registers RGBA32F 2D textures
  (256x118, 256x254, 512x196; 1.5 MB at most), maps them write-discard, and
  APEX fills them with `cuMemcpy2DAsync` from device memory. No call reads them
  back, so a copy through host memory should do. A later trace (December 15,
  2026, smoke only) shows how often: 45 textures registered over the
  benchmark, about 21,000 maps, one a frame of 6 textures (sometimes 9), each
  map followed by copies of 2 to 94 rows of 4 KB into some of them (290 KB on
  average in the logged ones), then the unmap. The mapped arrays are only
  ever copy targets: no texture or surface object is made on them.

**Both.** The only failed calls were three `cuMemFree` of garbage addresses
while shutting down. They return an error natively and must stay harmless.

### What compiles

With the PTX compiler of nanofuxion's `x64` branch (a reference only: compiled,
not run or validated):

| Module | Kernels | Compile | Used by the trace | Of those, compile | What the failures need |
|---|---|---|---|---|---|
| APEX TurbulenceFS | 105 | 46 | 36 | 0 | 3D textures, 2D and 3D surfaces (57), `.f64` copies (2) |
| APEX Particles | 72 | 70 | 22 | 22 | `madc.hi.u32` |
| PhysX3Gpu | 51 | 50 | 10 | 10 | `atom.global.inc.u32` (`simulateCloths`) |
| FleX | 49 | 48 | 22 | 22 | 3D textures |

Nothing in the trace needs `madc.hi.u32`, `atom.global.inc.u32`, `.f64` copies
or FleX's 3D textures. Other scenes might.

## Design

### 64-bit values in kernels

`shaderInt64` must not be required. pxvk may use it where the device has it
and it is faster.

pxvk's device pointers stay 32-bit offsets into one heap, so the upper half of
a 64-bit pointer is always zero, and most 64-bit arithmetic in these kernels
only computes addresses. An addition, multiplication or left shift never
carries information from the upper half to the lower one, so a value that only
ends up as an address can be computed in 32 bits with the same result.

A pass before compilation (`narrow_int64`, `src/ptx/narrow.cpp`) works this out
for each 64-bit register, going backwards from its uses:

1. **The upper half cannot matter**: the register and its instructions become
   32-bit. `add.s64` becomes `add.s32`, `mul.wide.s32` becomes `mul.lo.s32`,
   and `ld.param.u64` reads the low word.
2. **It can matter** (comparisons, right shifts, 64-bit stores, texture
   objects): the register stays 64-bit. With `shaderInt64` it is a native
   integer, otherwise two 32-bit registers with explicit carries.

Of the 22 debris kernels, seven keep a 64-bit value: one compares a pointer
with null (`ApplyDeltas`), and six fetch through texture objects.
Without `shaderInt64`, a kernel fails to compile if it needs the upper half of
a 64-bit `min`, `max`, `div`, `rem` or conversion to or from float. No FleX,
APEX Particles or PhysX 3 GPU kernel does.

32-bit kernels on devices with `shaderInt64` do not go through the pass.
`PXVK_NO_INT64` turns `shaderInt64` off in the runtime, `pxvk-replay` and
`pxvk-opcheck`, and `pxvk-ptxc` and `pxvk-opcheck` take `--no-int64`, so both
paths are tested on one GPU.

### Texture objects

A texture object on linear memory is a 64-bit value the kernel can decode by
itself: element address, element count and components
(`texture_object` in `src/ptx/compiler.h`). Fetches need no table, and the
kernel does not have to know which objects exist. The runtime's
`cuTexObjectCreate` returns such values. Captures contain native handles
instead, which `pxvk-replay` replaces. Native handles are small integers (1,
2, ...), so it only replaces values the kernel loads as 64-bit integers from
its parameters or a module global (FleX's `gParams`).

### CUDA arrays

An array (`cuArray3DCreate`) is an allocation in the heap holding its rows
without padding, not a Vulkan image. Every sampler the game sets up reads the
element that contains the point and gives zero outside the array, so a fetch is
a bounds check and a load, and a surface access is the same with the x
coordinate in bytes. Elements are written by one instruction type and read by
the other without a conversion (`TurbulenceFS` stores four packed half floats
as `.b64`), which images would need format reinterpretation for.

A texture or surface object on an array is a 64-bit value again
(`array_object` in `src/ptx/compiler.h`): address, format, components, width,
height and depth, so that a fetch looks nothing up. That limits arrays to
2047x2047x1023 elements; the game's largest is 128x128x64. `.texref`s bound to
an array pass the same value in the launch block.

Supported are 32-bit integers, floats and half floats with one, two or four
components, `tex.2d` and `tex.3d` with float coordinates, and `suld.b` and
`sust.b` in 2D and 3D, of 32 bits or more. Anything else returns
`CUDA_ERROR_NOT_SUPPORTED` with a log line, or fails to compile: filtering,
other address modes, normalized coordinates, layers, mipmaps, 8-bit and
16-bit integer formats, and surface references. `cuMemcpy3D` and `cuMemcpy2D`
copy between arrays, device and host memory.

Native behaviour that `pxvk-opcheck` checks: missing components read as 0, a
NaN coordinate is 0, and `sust.b...zero` outside the array is dropped. Halves
are converted by `UnpackHalf2x16`, exact on both GPUs, and `cvt.rn.f16.f32` on
the bits, as Vulkan leaves the rounding of `PackHalf2x16` to the driver.

### Threads that return before a barrier

FleX's `CalculateBounds` returns at once on threads past the last particle,
while the rest of the block synchronizes with `bar.sync`. CUDA's barrier does
not wait for threads that have exited; Vulkan requires every invocation to
reach it. NVIDIA's hardware copes, but on the Intel iGPU the launch hung until
Windows reset the GPU. A compiler pass (`keep_exited_threads`,
`src/ptx/early_exit.cpp`) keeps such threads running, without memory accesses,
until the last barrier. It applies to every 32-bit and 64-bit kernel of that
shape; of the 32-bit corpus those are only APEX's rigid-body (GRB) kernels.
`pxvk-ptxc` prints `early-exit` for a kernel it changed and
`early-exit-unhandled` where a thread may exit before a barrier in a way the
pass does not support, which leaves the kernel as it was. On the RTX 5070 the
change costs `CalculateBounds` nothing measurable (8 µs either way).

### Runtime

The 32-bit and 64-bit `nvcuda.dll` are one source. Allocations, copies and
launches work as before, with `CUdeviceptr` as wide as the process's pointers
and its upper half always zero. What Arkham Knight needs beyond 32-bit PhysX:

- **The primary context.** CUDART 5.5 asks for it through its private table
  and works in it on a thread that has no context. FleX creates none: it makes
  no driver calls of its own. Whether PhysX's context is current on FleX's
  thread in the game is not known. pxvk used to return a dummy, which was
  enough for PhysX 2.x and 3.x because they create a context before CUDART
  needs one. The same table sets the primary context's creation parameters
  and flags (ignored) and resets it (`cudaDeviceReset`), which unloads its
  modules but keeps the context, since CUDART asks for it only once. This also
  fixed 32-bit programs that use CUDART alone: every `cudaMalloc` failed.
- **Attribute `0x20080402`**, undocumented: the NVAPI id of the device's GPU.
  `PhysXDevice64.dll` looks for the CUDA device whose id is that of the GPU
  NVAPI names for PhysX, and takes device 0 if none matches. pxvk's NVAPI calls
  its GPU 1, and so does this.
- **`cuD3D11GetDevice`**: the CUDA device of a display adapter. The game asks
  PhysX 3 for Direct3D 11 interop, so PhysX 3 must create its context on the
  GPU the game renders with, and has no GPU PhysX if this call fails. It skips
  the call, and interop, if `PhysXDevice64.dll` reports a dedicated PhysX GPU
  or SLI. pxvk's only device is the answer for every adapter, so PhysX 3
  believes it can share. That stays: sharing goes through host memory, so it
  works whichever GPU renders.
- **Direct3D 11 sharing**, one-way, as the smoke uses it.
  `cuGraphicsD3D11RegisterResource` takes a 2D texture with one mip level,
  one layer and one sample, in a 32-bit float, half float or 32-bit integer
  format of one, two or four components, and makes it an array of the same
  shape in the heap. Anything else, and a map other than write-discard,
  returns `CUDA_ERROR_NOT_SUPPORTED` with a log line. While mapped, the
  runtime notes which rows copies write into the array; on unmap it reads
  those rows back to host memory, waits for the GPU once, and writes them to
  the texture with `UpdateSubresource` in the game's immediate context,
  inside Direct3D's multithread lock. The texture's old contents are never
  read back, so rows no copy wrote keep them, as on native. Map and unmap
  errors (mapping twice, unmapping or asking for the array when not mapped)
  return native's codes. The log's `stats` line counts the uploads
  (`d3d11=uploads/KiB`).
- **`cuTexObjectCreate`/`Destroy`** on linear memory with 32-bit elements.
  Other resource types return `CUDA_ERROR_NOT_SUPPORTED` and are logged.
- **Every entry point the DLLs look up must exist**, or they give up on the
  GPU. The 64-bit DLL has all the names in the game's DLLs and in the trace.
  Unsupported ones log their name and fail when called.

### How it was checked

The game, in December 2026, with its built-in benchmark on the RTX 5070 Laptop,
the paper debris on and the smoke and rain options off, started with the
64-bit `pxvk-launch.exe`:

- It ran to the end with no error or unsupported call in pxvk's log, and the
  game exited normally.
- By eye nothing looked wrong: characters kick the paper around as they run
  through it. It seemed to move a little more than natively, so this was
  measured: two benchmark runs each on pxvk and native (RTX 5070), with the
  positions and speeds FleX's `Finalize` writes captured at 70 points. Over the
  62 points where all four runs had the same number of particles:

  | | pxvk | native |
  |---|---|---|
  | mean speed (units/s) | 5.9, 6.6 | 6.0, 6.7 |
  | particles moving (over 0.1) | 13.0%, 13.0% | 12.2%, 12.4% |
  | flying (over 50) | 3.4%, 3.2% | 3.3%, 3.5% |
- It launched the same 22 debris kernels as the captured native session, and
  335,888 launches in all. Two native sessions with the same benchmark had
  333,609 and 326,450. The launches end part of the way through: in the
  native trace with both effects on, the smoke's continue to the end of the
  benchmark and the paper's do not.
- The benchmark reported 119.6 fps on average (80 at least),
  and 119.0 (84 at least) natively, without the tracer. No run went above
  about 120, so something limits it and this does not show which is faster:
  V-sync was on.
- Uncapped, on December 15, 2026: V-sync off in both settings files,
  `MaxFPS=1000` in `BmSystemSettings.ini` (the menu stops at 90),
  1280×800 in a window, paper debris on, the other effects off, the RTX 5070
  plugged in. Native and pxvk alternated, without the tracer:

  | Run | average | minimum | maximum | average at about 25 s |
  |---|---|---|---|---|
  | native 1 | 250 | 163 | 330 | 308 |
  | pxvk 1 | 241 | 159 | 318 | 283 |
  | native 2 | 245 | 159 | 328 | 295 |
  | pxvk 2 | 239 | 160 | 322 | 284 |

  pxvk is about 3% slower over the whole benchmark, and about 6% (0.2 ms a
  frame) at the start, while the paper moves; the minimums are the same. In
  that stretch pxvk's log shows the game waiting for the GPU about 1 s in
  every 5, in about 1.5 syncs a frame. Each sync pays the delay of about
  0.35 ms between `vkQueueSubmit` and the GPU starting, measured with
  FluidMark, so that delay is the likely cost. After FleX's launches stop,
  the game still copies about 2 MB each way per frame (`up=` and `down=` in
  the stats lines).
- Each kernel's own GPU time, on December 15, 2026, on the RTX 5070 Laptop:
  native from the tracer's `PXVK_CAPTURE_TIME=5` ([`testing.md`](testing.md))
  in the running benchmark, pxvk from `pxvk-replay --time` on the same
  captures, the best of 10 runs in a process per capture and 100 in one process
  for all. Per kernel, the average of its captures:

  | | captures | native | pxvk | ratio |
  |---|---|---|---|---|
  | paper debris, all 22 kernels | 132 | 1,140 µs | 1,091 µs | 0.96 |
  | `CollideConvexes` | 6 | 20.6 µs | 34.3 µs | 1.66 |
  | `CollideParticles` | 6 | 21.6 µs | 22.9 µs | 1.06 |
  | the 20 others | 120 | 4–12 µs each | 0.63–1.05 of native | |
  | smoke, all 64 kernels | 239 | 2,460 µs | 2,705 µs | 1.10 |
  | 17 grid kernels | 68 | 10–48 µs each | 1.25–1.67 of native | |
  | the 47 others | 171 | | 0.52–1.14 of native | |

  So the debris kernels are as fast as native, and the smoke kernels 10%
  slower. Short kernels are faster on pxvk. `CollideConvexes` is the one slow
  debris kernel. The slow smoke kernels are TurbulenceFS's on the finest grid,
  which read 13 to 26 texels a thread: pxvk loads them from CUDA arrays kept
  as plain rows in the heap, where native reads through the texture units and
  their cache from a tiled layout, in which neighbours in all three directions
  sit close together. The same kernels on the coarser grids are as fast as native.
  13 of the 239 smoke captures differ from native. 11 are of the kinds
  above: the two racy kernels, and copies from pinned host memory. One is
  `CreateParticleShapesIncremental_MultiStage_3` with two 8-byte entries in
  the other order. The last is a
  `TurbulenceFS_dynamicGridCollisionFastKernel` launch with 202 of 417,792
  words wrong. That kernel lists the collision shapes over each block with a
  shared atomic counter and applies them in list order, so the result likely
  depends on thread order. This has not been checked with native reruns.
- With pxvk on the Intel iGPU instead (`PXVK_DEVICE=intel`), the same benchmark
  ran without errors, with the same kernels, 335,635 launches and 119.6 fps.
  While the paper moved, the game waited about 4 ms per frame for the GPU,
  against 1.2 ms on the RTX 5070.

The runtime, in December 2026, with a small program that loads the game's own
`cudart64_55.dll`, registers FleX's fat binary, and copies, launches
`NormalizeNormals` and reads back. It was started with the 64-bit
`pxvk-launch.exe`:

- Every CUDART call returns what it returns natively, including `cudaFree` of a
  garbage address, and the kernel's output is bit-exact on the RTX 5070
  and within 2 ULP on the Intel iGPU.
- `PhysXDevice64.dll` gets pxvk's NVAPI and selects CUDA device 0.
- Issuing a launch takes about 1 µs of CPU time, against 6.3 µs natively
  (3,000 launches in a row, both including CUDART).
- The same program in 32-bit, with `cudart32_65.dll` and Arkham City's
  `KernelFluidCalcHash`, is bit-exact on both GPUs.

`pxvk-cudatest` ([`testing.md`](testing.md)) has since replaced that program,
with kernels of its own. It returns the same codes and results as native on both
GPUs, with the game's runtime and the PhysX System Software's four, and is part
of the regression check.

CUDA arrays, in December 2026, on the RTX 5070 Laptop and Intel iGPU:

- `pxvk-opcheck` runs 28 variants with 2D and 3D arrays and compares the results
  and the arrays afterwards with the native driver: all are exact on both
  GPUs, with and without `shaderInt64`.
- All 36 TurbulenceFS kernels the trace launched compile and pass `spirv-val`
  with and without `shaderInt64`. Of the module's 105, two do not compile, for
  `.f64` copies; the trace launched neither.
- 248 launches captured from the game with only the smoke on, covering all 68
  kernels it uses, at four points of the benchmark:

  | | EXACT | ok | BAD |
  |---|---|---|---|
  | RTX 5070 | 219 | 17 | 12 |
  | Intel iGPU | 211 | 25 | 12 |
  | Radeon 8060S | 212 | 24 | 12 |

  The 17 on NVIDIA differ by at most 4 ULP or 2e-6 in kernels with
  `div.rn`, `rcp.rn` or `sqrt.rn`; [`accuracy.md`](accuracy.md) explains these
  and Intel's. The 12 are the same
  launches on both GPUs: four each of the two racy kernels in
  [`accuracy.md`](accuracy.md), and four of PhysX 3's `MemCopyAsync` and
  `MemCopyBatchedAsync`, which read pinned host memory that captures do not have.
- `pxvk-cudatest` copies into a 3D array, samples it, changes it through a
  surface object and copies it back, with the game's `cudart64_55.dll`: the same
  codes and results as native.
- `pxvk-cudatest` also registers a Direct3D 11 texture, maps it twice as the
  game does, copies rows into it and reads it back through Direct3D, with
  the error cases on the way: the same codes, and the same rows written and
  kept, as native, with pxvk on the RTX 5070 and on the Intel iGPU.

The smoke in the game, on December 16, 2026, on the RTX 5070 Laptop: only
the smoke on, V-sync off, `MaxFPS=1000`, 1280×800 in a window, plugged in,
native and pxvk back to back, without the tracer:

- The smoke renders, as natively: steam from the pipes and vents at the
  same points of the benchmark, by eye.
- The game registers its 45 textures (256x118 and 256x254, RGBA32F) on its
  render thread, as natively. In one benchmark pxvk made about 60,000
  uploads, 480 KB each on average.
- The benchmark averaged 186 fps natively, and 179 and 178 on pxvk (the
  second with both shader caches empty), so pxvk is about 4% slower, 0.2 ms
  a frame. That includes the 10% slower smoke kernels and the wait for the
  GPU on every unmap, so the sharing costs less than one 0.35 ms submit delay
  a frame. With `PXVK_API_LOG` it was 162 and 164.
- The first run lost the Vulkan device on the first frame of the larger grid,
  just after the first `TurbulenceFS_dynamicGridApplyForcesKernel` launch: a
  fence wait of 6 s ended in `VK_ERROR_DEVICE_LOST`, and the NVIDIA driver
  logged an error (event 153). The game went on to the end of the benchmark.
  It was the run that compiled pxvk's shaders for the first time. Five more
  runs, one with both shader caches empty and one with `PXVK_SYNC=1`, did not
  repeat it. The cause is not known.

The compiler, in December 2026, on the RTX 5070 Laptop and Intel iGPU:

- All 22 debris kernels, and the 32 of PhysX 3 GPU and APEX Particles the
  trace launched, compile and pass `spirv-val` with and without `shaderInt64`;
  without it, none declares the `Int64` capability.
- A 64-bit `pxvk-opcheck`, with 64-bit integers, addresses, texture objects,
  votes and the `.f64` `max`, is exact against the native driver except for
  the differences in [`accuracy.md`](accuracy.md), with and without
  `shaderInt64`.
- The code generated for 2,631 32-bit kernels did not change, apart from an
  unused `Int64` declaration that is gone.

- With `PXVK_NO_INT64`, the regression check's replays give the same results as
  without it on both GPUs. They include six launches of PhysX 2.8's
  `PxgCudaFluidCollisionTrianglesBatch` (Arkham City), a 32-bit kernel that
  keeps bit masks in 64-bit integers: exact against native on NVIDIA.

- 132 launches captured from the game, three of each of the 22 debris kernels
  at two moments with paper moving, replayed with and without `shaderInt64`:

  | | EXACT | ok | BAD |
  |---|---|---|---|
  | RTX 5070 | 114 | 18 | 0 |
  | Intel iGPU | 90 | 42 | 0 |
  | Radeon 8060S | 90 | 40 | 2 |

  The 18 on NVIDIA are `SolveSprings`, `UpdateTriangles` and `UpdateNormals`,
  which sum floats with atomics: native's own repeats of each launch differ
  from each other too. The largest differences on Intel are in the last digits
  (0.0001 on a value of 79). The 2 BAD on the Radeon are `SolveSprings`, with one
  word each, at the same address: a sum that cancels to almost zero, -2.97e-10
  natively and -2.93e-10 on the Radeon (-5.95e-11 and -5.86e-11 in the other
  launch). `pxvk-replay` grades nonzero values below 2^-31 strictly, as they
  may be the halves of pointers, so the replay calls them wrong.
- `RasterizeConvexGrid` appends to a list per grid cell in the order threads
  arrive, so `pxvk-replay` compares the members of each list, not their order.
  They match exactly on both GPUs.

Replays run one launch at a time from native's memory. Errors that build up
over many launches, and everything the runtime does, only show in the game.

### Order of work

1. Compiler: the pass above, texture objects, `vote.all` and the `.f64`
   `max`. Done.
2. 64-bit captures in `pxvk-replay`: whole FleX launches compared with native,
   before any runtime work. Done.
3. zlib-compressed PTX in `src/ptx/fatbin.cpp`. Done.
4. 64-bit runtime: `nvcuda.dll`, the NVAPI replacement and `pxvk-launch.exe`,
   and what `cudart64_55.dll` asks of the driver. Done.
5. The paper debris in the game, on NVIDIA and then Intel and AMD.
6. The smoke: 3D arrays and surfaces in the compiler and runtime (done), then
   its launches captured natively and compared in `pxvk-replay` (done).
7. Direct3D 11 sharing, which only the smoke uses, last. Done, through host
   memory; `cuD3D11GetDevice` keeps answering for every adapter.

## Tracing a 64-bit game

`testing.md` covers building the 64-bit tracer, its log and its captures. For
Arkham Knight, from the repository root:

```powershell
& .\build\nvcuda-trace-x64\pxvk-trace.exe --output "$PWD\test-output\bak-trace" -- "C:\GOG Games\Batman Arkham Knight\Binaries\Win64\BatmanAK.exe"
```

Turn the effects on in the configuration file first (see "Running it").

To capture the paper debris, set these before the command above, play until
paper is moving, and press F8 (it beeps, and the game pauses while it
writes). Each press captures three launches of each of the 22 kernels, about
2 GB:

```powershell
$env:PXVK_CAPTURE_KERNEL = "_Z"; $env:PXVK_CAPTURE_KEY = "F8"
$env:PXVK_CAPTURE_COUNT = "3"; $env:PXVK_CAPTURE_RERUNS = "3"
```

Only FleX's kernel names contain `_Z`.

For the smoke, turn on only that effect and run the benchmark; no key is needed.
It captures each kernel once in four stages of the run, 16 GB:

```powershell
$env:PXVK_CAPTURE_KERNEL = "*"; $env:PXVK_CAPTURE_COUNT = "1"; $env:PXVK_CAPTURE_RERUNS = "3"
$env:PXVK_CAPTURE_LAUNCHES = "1-8000,120000-160000,500000-501000,900000-901000"
```

With this effect PhysX 3 and APEX launch in both of `cuLaunchKernel`'s forms. Where
they pass a packed buffer, its size is an unsigned int in place of a `size_t`
and the upper half is garbage, which the driver accepts.
