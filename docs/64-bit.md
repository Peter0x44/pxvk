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
| 64-bit `nvcuda.dll`, NVAPI replacement and `pxvk-launch` | not started |
| Paper debris in the game | not started |
| 3D textures and surfaces (smoke) | not started |
| Direct3D 11 sharing (smoke) | not started, last |

pxvk does not run any 64-bit game yet: the runtime only builds for 32-bit.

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
- pxvk's drop-in does not apply: it replaces a game's `PhysXLoader.dll`, which
  PhysX 3 games like this one do not ship. The game will start through a
  64-bit `pxvk-launch.exe`, which also has to redirect NVAPI
  (`PhysXDevice64.dll` loads `nvapi64.dll`).
- Copying `nvcuda.dll` next to `BatmanAK.exe` might work without the launcher.
  PhysX 3 GPU, APEX, `PhysXDevice64.dll` and both of the game's CUDA runtimes
  (`cudart64_55.dll` for the debris, `cudart64_42_9.dll` for texture
  compression) load it by plain name, which searches the game's folder first.
  Unlike the 32-bit CUDART, they import no function that gives the System32
  path. NVAPI would still need redirecting. Not tried.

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
launches), so the rest belongs to the smoke, or to the rain option, which was
on only in the first run.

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
  back, so a copy through host memory should do.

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
`cuTexObjectCreate` will return such values. Captures contain native handles
instead, which `pxvk-replay` replaces. Native handles are small integers (1,
2, ...), so it only replaces values the kernel loads as 64-bit integers from
its parameters or a module global (FleX's `gParams`).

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

### How it was checked

December 2026, RTX 5070 Laptop and Intel iGPU:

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

  The 18 on NVIDIA are `SolveSprings`, `UpdateTriangles` and `UpdateNormals`,
  which sum floats with atomics: native's own repeats of each launch differ
  from each other too. The largest differences on Intel are in the last digits
  (0.0001 on a value of 79).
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
   and what `cudart64_55.dll` asks of the driver.
5. The paper debris in the game, on NVIDIA and then Intel and AMD.
6. The smoke: 3D arrays and surfaces.
7. Direct3D 11 sharing, which only the smoke uses, last.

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
