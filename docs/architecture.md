# pxvk architecture

pxvk replaces the NVIDIA CUDA driver (`nvcuda.dll`) inside a PhysX
application. Like ZLUDA it implements the driver API and the private CUDART
export tables and compiles PTX at runtime; unlike ZLUDA it targets Vulkan
compute directly and runs entirely inside the application's process. There is
a 32-bit and a 64-bit build, each for applications of its own bitness.

```text
application ── PhysX, FleX ── cudartNN_xx.dll ── nvcuda.dll (pxvk)
                                                 │
                    src/runtime   CUDA driver API, private export tables,
                                  contexts, memory, modules, launches
                    src/ptx       fatbin → PTX → AST → CFG → structured SPIR-V
                    src/vk        Vulkan device, heap, batching, pipelines
```

## Compiler (`src/ptx`)

A self-contained library (no Windows, CUDA or Vulkan dependencies).

- `fatbin.cpp` decodes classic fatbin containers (raw, LZ4 or zlib PTX payloads).
- `parser.cpp` parses PTX into an AST. Parsing is permissive about which
  instructions appear; checks happen when an entry is compiled, so
  unsupported instructions in unlaunched kernels do not block module
  loading. Syntax the parser does not know (function calls with
  parenthesised arguments, body-level `.param`) still fails the whole
  module; classic PhysX PTX uses none of it. Registers and labels declared
  in a nested block (`{ .reg .u32 tmp; ... }`, from inline assembly in
  PhysX 3, APEX and GRB) are private to it, so the parser gives each its own
  unique name; PhysX 3.3's `simulateCloths` repeats one such block, labels
  and all.
- `cfg.cpp` builds basic blocks and structurizes the CFG with the dominator
  tree algorithm from Ramsey's "Beyond Relooper": loop headers become loop
  constructs, merge nodes become the continuation of a block construct.
  Conditionals are SPIR-V selections. A block construct that some branch
  must break out of is emitted as a run-once SPIR-V loop; one whose branches
  are all in tail position (typical if/else joins) is emitted inline, since
  drivers compile plain selections better. Branches that leave several
  constructs at once use a small "pending target" dispatch at each merge.
  Barriers therefore stay in structured, uniform control flow. One
  departure from the paper: code a loop header dominates but that lies
  outside the loop (where its exits lead) is emitted after the loop
  construct, not inside its body. The paper's placement runs the same,
  but SPIR-V reconverges invocations at a construct's merge, so code
  nested in a loop body runs once per exit iteration with only the
  invocations that left in it. That split warp-synchronous code after a
  loop with per-lane trip counts (below).
- `compiler.cpp` lowers each instruction. Notable semantics:
  - PTX registers are function variables (drivers promote them to SSA).
  - Generic loads/stores are resolved to global/shared/local by register
    provenance (PhysX only forms generic pointers to global memory).
  - FMA contraction mirrors ptxas: a `mul` without rounding modifier is fused
    into every `add`/`sub` (optionally through a `neg`) when all its uses are
    such adds in the mul's own basic block, preferring the first source
    operand; everything else is `NoContraction`. Blocks are counted after
    dead code is removed, so a branch over only dead instructions does not
    split one. This was verified against the NVIDIA JIT with `pxvk-opcheck`
    (including branch variants) and the UberCollision captures, and is what
    makes results bit-exact with native.
  - `div.approx` is `a * rcp(b)`, and `div.full` adds the hardware's
    operand scaling for |b| > 2^126; `min`/`max` use `NMin`/`NMax`; `cvt`
    to integer saturates and maps NaN to 0; `SignedZeroInfNanPreserve` is
    requested so unordered comparisons work on all drivers.
  - Denormals follow PTX per instruction: `.ftz` flushes them, everything
    else keeps them. A kernel whose float instructions are all `.ftz`
    (integer-to-float conversions do not count; they never see a denormal)
    uses the Vulkan `DenormFlushToZero` execution mode where available
    (Intel, AMD). Every other kernel requests `DenormPreserve` where
    available (Intel; AMD not yet checked) and emulates `.ftz` by flushing
    results and inputs. NVIDIA's Vulkan driver supports neither mode; by
    default it flushes add, sub, mul and fma but not abs, neg, min, max or
    floor (opcheck, RTX 5070), so `.ftz` is emulated there and plain
    (non-`.ftz`) arithmetic, used by APEX, flushes where CUDA keeps
    denormals. A dataflow pass skips input flushes for
    registers that can never hold a denormal (results of other `.ftz`
    instructions, int-to-float conversions, normal immediates, and moves or
    selects of those), which removes most of them. `PXVK_NO_FTZ_EMULATION`
    skips the emulation for speed at the cost of exactness (FluidMark 720 on
    the RTX 5070: 521 against 475 steps/s, mean of three runs each).
    Requesting `DenormFlushToZero` anyway on NVIDIA (unsupported, so
    undefined) changes nothing measurable: the same four operations flush.
    NVIDIA's D3D12 driver honours `-denorm ftz` for all of these except neg,
    and `-denorm preserve` for all; the hardware can do both, only the Vulkan
    driver does not expose them.
  - Memory operands keep their constant offset separate: an aligned access
    indexes as `(base >> k) + offset / size`, so drivers share the base
    computation between neighbouring accesses.
  - Warp-synchronous code relies on lockstep execution. NVIDIA GPUs before
    Volta ran the 32 threads of a warp on one instruction stream: every
    lane finished an instruction before any lane started the next, and
    lanes that skipped a branch waited, masked, until the warp rejoined.
    So a value one lane stored to shared memory was there for every other
    lane's next load, and PhysX and APEX exchange data within a warp
    through `volatile` shared memory with no barrier. CUDA never specified
    this (Volta and later need `__syncwarp()` for new code; NVIDIA's driver
    keeps old PTX working), and Vulkan does not provide it: a subgroup need
    not run in lockstep, and under the Vulkan memory model a lane is only
    guaranteed to see another lane's store if it synchronizes itself (a
    release by the writer, an acquire by the reader). pxvk recreates the
    guarantee with barriers.
  - Warp-synchronous code (volatile shared memory) runs in full 32-wide
    subgroups and is often divergent: APEX 1.3's `BasicIOS_compactKernel`
    stores under a branch only some lanes take, then every lane reads
    those values. Where the device has `VK_KHR_shader_maximal_reconvergence`
    (current NVIDIA, AMD, Intel, Arm, Qualcomm and Imagination drivers),
    such kernels declare `MaximallyReconvergesKHR` and get subgroup control
    barriers (`OpControlBarrier`, acquire-release) around each volatile
    shared store and at the merge of every `if` or loop containing one, plus
    an acquire before each volatile shared load. A subgroup-scope control
    barrier synchronizes the invocations executing it together (its
    tangle; SPIR-V leaves it undefined only for workgroup scope and
    wider), and maximal reconvergence makes the tangles follow the
    structured control flow, so after a merge every lane that skipped a
    store is synchronized with the lanes that made it. This is defined
    by the Vulkan memory model.
  - Without the extension (or with `PXVK_NO_MAXIMAL_RECONVERGENCE`), the
    stores get memory-only subgroup barriers (`OpMemoryBarrier`) instead,
    valid anywhere but relying on the hardware to keep a warp's lanes
    together, as NVIDIA, Intel and AMD do (`pxvk-warptest`,
    `testing.md`). The load acquire matters there: without it, lanes that
    skipped the branch read stale shared memory on Intel (particles
    vanished).
  - Before the structurizer placed loop-exit code after loops, control
    barriers broke a warp scan whose lanes spin a lane-dependent number of
    iterations before each step: the step's store sat inside the spin
    loop, so lanes finishing in different iterations were in different
    tangles (582 million of 671 million checks wrong, identically on NVIDIA
    and Intel). This was pxvk's SPIR-V, not the drivers.
  - Cost in Arkham Origins, back to back: NVIDIA 201.6 fps with maximal
    reconvergence against 204.2 with fences; Intel 116.9 against 108.7.
    Both are within run-to-run noise. In `pxvk-warptest` the scan, whose
    lanes spin a lane-dependent number of iterations, is about 35% slower
    on Intel with maximal reconvergence and unchanged on NVIDIA. The cost
    is the `MaximallyReconvergesKHR` execution mode, not the barriers:
    control barriers at the stores and merges without the mode cost 0–3%,
    and the mode with plain fences costs as much as everything together.
    With the mode, Intel compiles the scan to fewer instructions but more
    basic blocks (244 against 306, 23 against 21), which suggests its
    compiler keeps branches it would otherwise flatten. The divergent test
    is unaffected (`testing.md`). How each driver implements the mode is in
    `maximal-reconvergence-drivers.md`. Wider
    subgroups hold whole warps and work too (64 lanes, as on AMD GCN:
    `PXVK_SUBGROUP_SIZE=64` requests them on RDNA for testing). Devices that
    cannot guarantee subgroups of at least 32 lanes use warp emulation
    instead (below).
  - `shfl` (`.up`, `.down`, `.bfly`, `.idx`, with the optional `d|p`
    predicate destination) is `OpGroupNonUniformShuffle`. A warp is a
    32-wide subgroup or half of a 64-wide one (AMD GCN), so the PTX lane is
    the subgroup invocation id modulo 32, and the shuffle reads from the
    same warp's ids. This relies on invocation ids following `%tid.x`;
    opcheck confirms that against the native driver on NVIDIA and Intel,
    and against its CPU reference on the Radeon 8060S with 32- and 64-wide
    subgroups. No PhysX 2.x kernel uses `shfl`. Warp emulation does not
    cover it: such kernels fail to compile on those devices.
  - `vote.ballot.b32` (APEX 1.3 IOFX) is `OpGroupNonUniformBallot`; the
    warp's word of the 128-bit ballot is the subgroup invocation id / 32,
    as for `shfl`. Lanes not executing it contribute 0. `vote.all.pred`
    and `vote.any.pred` (CUB's radix sort in FleX) test that word. Not
    under warp emulation either.
  - `cvt.sat.f32.f32` clamps on the bits (negative values and -0 give +0,
    NaN gives +0), so no driver flushes a denormal on the way.
  - `.f64` registers fail to compile, except for two patterns. APEX 1.3
    writes `x < 1e-7` without an `f`: a float widened by `cvt.f64.f32`
    and only compared, with `setp.f64`, against a double constant of
    normal float magnitude. A pass before compilation
    (`demote_f64`) rewrites such a kernel to f32: widening is
    exact, so `x < c` and `x <= c` become `x < hi` (the smallest float
    above c), `x > c` and `x >= c` become `x > lo`, `ne`/`equ` become NaN
    tests, and float constants stay. Zero or denormal constants and two
    widened registers are not rewritten: NVIDIA's Vulkan driver flushes
    denormal comparison operands, which only gives the native result
    against a normal constant. FleX widens a float, takes its `max.f64`
    with a constant and rounds back, which is the f32 `max`.
  - 64-bit modules (`.address_size 64`) use 32-bit device pointers too. A
    pass before compilation (`narrow_int64`, `src/ptx/narrow.cpp`) turns
    64-bit integers whose upper half cannot matter into 32-bit ones, and the
    rest into register pairs on devices without `shaderInt64`
    ([`64-bit.md`](64-bit.md)).
  - Threads that return before a `bar.sync` the others wait at keep running,
    without memory accesses, until the last barrier (`keep_exited_threads`,
    `src/ptx/early_exit.cpp`): CUDA's barrier does not wait for exited
    threads, Vulkan's must be reached by all ([`64-bit.md`](64-bit.md)).
  - A texture object on linear memory is a 64-bit value holding the address,
    element count and components, so fetches through one read no table
    (`cuTexObjectCreate` in `runtime.cpp`).
  - CUDA arrays are plain rows in the heap, and texture and surface objects on
    them are 64-bit values holding address, format and size (`array_object`
    in `src/ptx/compiler.h`), so `tex.2d`, `tex.3d`, `suld.b` and `sust.b` are
    bounds checks and heap accesses ([`64-bit.md`](64-bit.md)).
  - `.surfref` declarations parse (APEX's IOFX declares four and never uses
    them); surface instructions work only through surface objects.

### Fallbacks for limited devices

Two code-generation modes exist only for devices that need them (lavapipe,
and most mobile drivers for the split heap). Desktop GPUs never use them; the
first log line reports both (`heap_windows=`, `warp_emulation=`).

- **Warp emulation** (`CompileOptions::emulate_warps`), when compute may run
  with subgroups narrower than 32 lanes that cannot be forced to 32
  (lavapipe: 8). Every volatile shared store is bracketed by *workgroup*
  barriers instead of subgroup barriers. All warps then advance store by
  store together, and since every load of a phase completes before any
  store of the next, this is exactly warp lockstep. Workgroup barriers must
  be reached by every invocation, so an `if` whose arms contain such stores
  (`if (tid < 32) { warp scan }`) is emitted predicated: both arms run for
  all invocations, each instruction guarded by its arm's condition and the
  barriers unconditional. Arms must be straight-line code, and every other
  warp-synchronous store must be reached by all invocations: not after a
  return, break, continue or multi-level exit that some invocations may
  take, and not in a loop without `bar.sync` (whose trip count may differ
  between invocations; CUDA already requires loops with `bar.sync` to be
  uniform). Kernels that break these rules fail to compile with an error
  rather than risk a hang. Emulated kernels are logged as `warp_emulated`.
- **Split heap** (`CompileOptions::heap_window_shift`), when
  `maxStorageBufferRange` is below 512 MiB. The heap is still one buffer,
  so copies and transfers are unchanged, but shaders see it through an
  array of storage-buffer descriptors ("windows") of the largest power of
  two that fits the range, selected per access by the address's high bits
  with non-uniform descriptor indexing. Vector heap accesses become scalar
  ones. One extra window at the end of the array is bound to a small dummy
  buffer, as are windows past the end of the current heap; window indices
  are clamped to it, so a garbage address never reaches live data. Requires `shaderStorageBufferArrayNonUniformIndexing`;
  up to 32 windows, also bounded by `maxPerStageDescriptorStorageBuffers`
  and `maxMemoryAllocationSize`.

### Shader interface

All kernels share one descriptor-set layout so the runtime needs a single
pipeline layout and descriptor set:

| binding | resource |
|---|---|
| 0, 1, 2 | the CUDA heap as `uint[]`, `uvec2[]`, `uvec4[]` (vector loads) |
| 3 | uniform launch block (dynamic offset): kernel parameters, a table of texture bindings, then the addresses of the module globals the kernel uses |
| 4 | scratch buffer for storage-backed shared memory |

Specialization constants carry the block size (`%ntid`), the shared-memory
size and the heap base address. Module-global addresses are per-launch data,
so a kernel's SPIR-V and pipelines do not depend on which module instance
launched it. Shared-memory sizes are rounded up to powers of two to bound the
number of pipelines when applications vary them per launch (PhysX cloth
does).

Shared memory is Workgroup memory when it fits the device; otherwise (Intel
iGPUs have 32 KiB, PhysX cloth needs 42 KiB) a variant places it in a
per-workgroup slice of the scratch buffer.

Texture references are mostly PhysX's `tex1Dfetch` on linear memory: the fetch
is a bounds checked heap load using the binding table in the launch block. A
reference bound to a CUDA array has the array's object value there instead.

## Vulkan backend (`src/vk`)

- CUDA device memory is one device-local storage buffer. Device pointers are
  byte offsets into it (the first 64 KiB are reserved so null stays invalid).
  A Vulkan buffer cannot be resized, so growing means a new buffer and a
  copy. PhysX allocates one pool per context and later pools reuse the
  freed space, so the heap grows once at startup, to the size needed in
  64 KiB pages (FluidMark: 258 MiB for its 256 MiB pool). Small growth
  steps add at least a quarter so piecemeal allocators do not copy every
  time; if that extra does not fit beside the old buffer during the copy,
  growth retries with exactly what is needed. The log records each growth
  and the Vulkan memory type used.
- The heap is device-local memory, up to three quarters of it, except on
  integrated GPUs whose driver calls under 1 GiB device-local and offers a
  larger system heap: AMD's 2020 driver for the Ryzen 7 4800H reports only
  the 256 MiB carve-out, so the heap limit was 192 MiB, and 3518 MiB of
  system memory. There the heap comes from the largest heap that is not
  device-local, up to half of it (`PXVK_HEAP_MEMORY=system` forces this on
  any integrated GPU). It may use only that heap's memory types, uncached
  ones first: the heap is never mapped, and the GPU then does not snoop CPU
  caches. Only types the driver allows for the heap buffer are used, checked
  once the device exists; if the system heap has none, the heap stays
  device-local with device-local limits. AMD's device-coherent types (a
  feature pxvk does not enable) are not allowed on the 8060S's driver, and
  both AMD drivers seen list them after the plain types. The Radeon 8060S's
  driver reports 68 GiB device-local even with a 512 MiB carve-out, so it
  never takes this path by itself; forced, it runs FluidMark as fast as
  from device-local memory, and Batman: Arkham Origins' benchmark
  (2880×1800, PhysX High) at 91.6 against 93.3 fps with the same 317 MiB
  heap. On Windows, AMD's driver backs host-visible memory
  with pages in the process, mapped or not, so this heap takes 32-bit
  address space: in that benchmark the game's largest free region fell to
  964 MiB, against 1789 MiB with the heap in device-local memory. In
  32-bit processes the heap limit on this path is therefore also capped
  at half the largest free region of address space once the device exists
  (after 128 MiB for pinned memory and staging), since growth needs the
  old and the new heap at once; FluidMark, which is not large-address-
  aware, starts with 1376 MiB free and gets 624 MiB. The application keeps
  allocating afterwards (FluidMark's largest free region is 228 MiB once
  its heap has grown), so a growth can still fail: the limit then drops
  below the size that failed, and `cuMemGetInfo` stops offering it. The
  log shows the region at startup (`heap address space`), with each
  `heap grow`, and on such a failure (`heap limit lowered`).
  [`integrated-gpu-heap.md`](integrated-gpu-heap.md) has the background
  and measurements.
- Every operation (upload, fill, copy, dispatch) is recorded into one command
  batch, serialized with full memory barriers, which reproduces CUDA
  default-stream ordering. The batch is submitted only when the host must see
  results: synchronous device-to-host copies and synchronize calls. PhysX
  needs about one submission per simulation step.
- Host-to-device copies snapshot their source at call time through a staging
  ring (PhysX reuses pinned staging memory relying on prompt DMA).
- Synchronous device-to-host copies go through a readback buffer in
  host-cached memory: coherent where the driver has such a type, otherwise
  non-coherent and invalidated before each read (`Device::download`). CPU
  reads from uncached, write-combined memory are slow: about 120 MB/s on
  ANV (Arrow Lake), which offers cached or coherent host memory but never
  both, so a 1 MB readback took about 8 ms. `pxvk-warptest`'s readback check
  catches a missing invalidate (`testing.md`).
- Pinned host memory (`cuMemHostAlloc`) is host-cached Vulkan memory, as
  for the readback buffer: coherent where the driver has such a type,
  otherwise non-coherent (ANV, Arrow Lake). Asynchronous device-to-host
  copies into it are recorded GPU copies with no extra memcpy; in
  non-coherent memory each destination range is flushed before the copy, so
  no dirty CPU cache line is written back over it later, and invalidated
  once the batch's fence signals (`Device::copy_to_host`). Both act on whole
  `nonCoherentAtomSize` units (64 bytes on ANV), so CPU writes to the same
  64 bytes while a copy is in flight could be lost; Arkham City's copies
  were all 256-byte aligned. Uncached pinned memory had cost Arkham City's
  benchmark on ANV a third of its frame rate (40 against 62 fps): PhysX
  read about 4 GiB of results and pxvk 3 GiB of uploads through it.
- Pipelines are created per (kernel, block size, shared-memory bucket).

## Compilation caches

Driver pipeline compilation dominates startup: the cloth solver alone takes
~300 ms per pipeline on NVIDIA. PhysX also unloads and re-registers all of its
modules on every scene change. Two caches remove this:

- Compiled kernels and their Vulkan shaders are cached for the process, keyed
  by PTX content hash, entry name and shared-memory variant. Re-registered
  modules reuse them, and their pipelines too.
- The `VkPipelineCache` persists in `%LOCALAPPDATA%\pxvk\pipelines-<driver
  cache UUID>.bin` (`PXVK_CACHE_DIR` overrides it, `off` disables it). It is
  written atomically about a second after new pipelines appear, so later runs
  start with no compilation at all.

With a warm cache, SampleCloth starts and switches scenes faster than native
CUDA (0.7 s vs 1.7 s at startup, 107–215 ms vs 146–260 ms per switch).

## Runtime (`src/runtime`)

- `loader.cpp`: CUDART builds an absolute System32 path for `nvcuda.dll`, so
  pxvk is injected by `pxvk-launch.exe` and patches CUDART's
  `LoadLibraryW/ExW` imports to return itself. It also patches the
  `LoadLibraryA/W/ExW` imports of `PhysXDevice.dll` and `PhysXCore.dll` so
  that their `nvapi.dll` loads return `pxvk-nvapi.dll` from the same folder
  (in 64-bit processes `PhysXDevice64.dll`, `PhysXCore64.dll` and
  `nvapi64.dll`).
  `PhysXDevice` loads NVAPI with `LOAD_LIBRARY_SEARCH_SYSTEM32`, so an
  application-local `nvapi.dll` is not found. The redirect is the default on
  every machine, NVIDIA included, so hardware selection does not depend on
  the installed driver or on whether its GPU is enabled. `PXVK_NVAPI=system`
  keeps the driver's NVAPI. The redirect also does not apply if
  `pxvk-nvapi.dll` is absent. It also follows child processes, so that a
  game launcher (a Steam launch option starts the launcher, not the game)
  passes pxvk on: every module's `CreateProcessA/W` imports are patched
  (kernel32's and shell32's too, which covers `ShellExecute`), and a
  child of the same bitness is created suspended, gets pxvk through
  `inject.h` as `pxvk-launch.exe` does, and is resumed (`PXVK_CHILDREN=0` disables this).
  The original `CreateProcess` is read from kernelbase's export table, not
  with `GetProcAddress`: in a process started suspended, the compatibility
  shim engine can answer `GetProcAddress` with a stub that calls back
  through a patched slot.
- `src/proxy/physxloader.c` (`game-folder/PhysXLoader.dll`): the drop-in
  way to load pxvk without `pxvk-launch.exe`, replacing a PhysX 2.x game's
  own loader. Games load the loader before `PhysXCore.dll` and CUDART
  (Borderlands 2 and Mirror's Edge delay-load it, at the first PhysX call),
  so its `DllMain` loading `nvcuda.dll` from its own folder is early
  enough. It does nothing if an `nvcuda.dll` is already loaded (started
  through `pxvk-launch`), and sets no log path: there is a log only with
  `PXVK_LOG` in a `pxvk.ini` or the environment. Its ten exports
  (`physxloader.def`, the 2.8.4 loaders' names; 2.8.0 and 2.8.1 loaders
  lack `NxCreateModule`) are assembly thunks
  that jump to the same function of the System Software's shared loader,
  `Common\PhysXLoader.dll`, found from `PhysXCore Path` under
  `HKLM\SOFTWARE\AGEIA Technologies` (its `Engine` folder's sibling). The
  first call of each loads it and looks the name up; arguments and return
  values pass through, so no signatures are needed. The shared loader picks
  the core for the SDK version or update GUID the game passes, so the game's
  own loader is not needed: the 2.8.0 SampleCloth ran on `Engine\v2.8.0`
  through it, and Borderlands 2 on its GUID's 2.8.4 core. A missing loader
  or function makes the call return NULL, which games take as "no PhysX".
  The exception is Batman: Arkham Origins, whose exe, 2.8.4.9 loader and
  System Software core agree on a variant `NxCreatePhysicsSDK`: seven
  arguments, the module ID string `BE9042F0-ADC4-4b12-A93E-DB8A731FDBD5`
  second and the update GUID last, and a core `NpCreatePhysicsSDK` that
  takes six, that string among them. The shared loader takes the string for
  an allocator and falls back to the game folder's cubin-only core, which
  crashes. `NxCreatePhysicsSDK` is therefore a C function that recognises
  the string and does what the game's loader does: it finds the core with
  the shared loader's `NxCreateModule("PhysXCore", guid, version)`, creates
  the SDK the six-argument way, and points the `NxGet*` and
  `NxReleasePhysicsSDK` thunks at the core's `Np*` functions. Cooking is
  found the same way by both loaders and still goes to the shared one.
- `nvapi.cpp` (`pxvk-nvapi.dll`): PhysX picks hardware PhysX only if NVAPI
  reports a PhysX-capable GPU. This exports `nvapi_QueryInterface` with the
  eight interfaces ZLUDA implements (initialize/unload, driver version,
  compute-capable GPU enumeration including the private V2 id `0x36e39e6b`,
  GPU id ↔ handle) and reports one GPU. Other ids return null ("no
  implementation").
- `runtime.cpp`: the driver API plus the six private export tables CUDART
  uses instead of most public entry points (module registration from the
  fatbin wrapper, context creation, context-local storage, ...; GUIDs and
  slots are in the "private export tables" section). One of them gives CUDART
  the device's primary context, which it works in where the application has
  created no context (FleX; PhysX creates its own). The device presents an
  sm_52 persona whose
  attributes mirror a real NVIDIA driver (CUDART validates against them; e.g.
  texture bindings fail if limits read as zero). The multiprocessor count
  is the device's real SM count where Vulkan reports it, as native CUDA
  does (36 on the RTX 5070 laptop, from `VK_NV_shader_sm_builtins`), on
  AMD the compute-unit count (`VK_AMD_shader_core_properties2`'s active
  units, else engines × arrays × CUs per array; not yet tried on AMD
  hardware), and on Intel, which reports neither, the persona's 16 (the
  first log line's `sms=`). APEX 1.3 sizes grid-stride launches by it,
  and with 16 its field samplers ran on half the native workgroups (5%
  slower over Batman: Arkham Origins' benchmark). `PXVK_SM_COUNT`
  overrides it. Total memory (`cuDeviceTotalMem`) is the size of the
  memory the heap comes from (device-local, or the system heap on the
  system-memory path) up to 3840 MiB, not the heap limit: Intel's
  `maxStorageBufferRange` is 4 bytes short of 1 GiB, and Arkham Origins
  enables GPU APEX only from 1 GiB (`BatmanOrigins.exe`, 0xf46320). The
  log's `init` line shows it as `total_memory=`. Free memory
  (`cuMemGetInfo`) follows the heap limit. Allocations follow the native
  driver's alignment (4 KiB, 2 MiB for large blocks): PhysX sub-allocates
  inside a pool and CUDART rejects texture bindings that are not 512-byte
  aligned. New allocations are zeroed, as the native driver's are in
  practice: SampleParticleFluid reallocates its pool on scene changes and
  diverged from native when a reused block kept the previous scene's data.
- Modules: PTX is parsed at registration, globals are allocated and
  initialized immediately, kernels compile on first use (or on the first
  attribute query) and are cached per module.
- `stubs.cpp` (generated by `tools/gen-stubs.py` from
  `unsupported-exports.txt` and the CUDA toolkit headers): unsupported
  exports that log their name and return `CUDA_ERROR_NOT_SUPPORTED`. Like
  the real entry points they are `__stdcall` and declare parameters of the
  real 32-bit sizes, so they pop exactly the caller's arguments (in 64-bit
  code the caller does that, and the sizes do not matter).

## Vulkan requirements

Required: Vulkan 1.1 with a compute queue, `robustBufferAccess` and
768-invocation workgroups. The CUDA heap (PhysX cloth alone allocates a
128 MiB pool, FluidMark a 256 MB one) needs either a `maxStorageBufferRange`
that covers it or non-uniform storage-buffer descriptor indexing for the
split heap. No buffer device address or 8/16-bit storage is used. Float
atomics are optional: where the device has `VK_EXT_shader_atomic_float`'s
`shaderBufferFloat32AtomicAdd` (NVIDIA, AMD, newer Intel iGPUs, lavapipe), global
float atomic adds use it; otherwise, and always in shared memory, they are a
compare-and-swap loop on 32-bit integer atomics. Native shared float atomics would need
`VK_KHR_workgroup_memory_explicit_layout` and were measured not to be worth
it (at most 1 µs per cloth normal launch on the RTX 3070; `docs/testing.md`).

Optional, with fallbacks:

| Feature | Core in | Used for | Without it |
|---|---|---|---|
| float controls: fp32 `DenormFlushToZero` | 1.2 | native `.ftz` | emulated (slower on small launches; NVIDIA today) |
| float controls: `SignedZeroInfNanPreserve` | 1.2 | correct unordered comparisons | NaN comparisons may be wrong on some drivers |
| `subgroupSizeControl` + `computeFullSubgroups` | 1.3 | 32-wide subgroups for warp-synchronous kernels | fine if compute never runs narrower than 32 lanes; otherwise warp emulation |
| `VK_KHR_shader_maximal_reconvergence` | ext | defined synchronization of warp-synchronous code | memory-only barriers; relies on the hardware keeping lanes together |
| `maxStorageBufferRange` ≥ 512 MiB | limit | the whole heap in one descriptor | split heap (needs `shaderStorageBufferArrayNonUniformIndexing`, 1.2) |
| `shaderInt64` | 1.0 feature | PTX using 64-bit integers | pairs of 32-bit integers ([`64-bit.md`](64-bit.md)); a few operations fail to compile |
| ≥ 42 KiB shared memory | limit | cloth solver shared memory as Workgroup memory | storage-buffer fallback (slower) |
| `VK_KHR_pipeline_executable_properties` | ext | `PXVK_PIPELINE_STATS` | — |

Per-vendor behaviour and data on untested GPUs are collected in `gpus.md`.
In practice this is any GPU with a current Windows Vulkan driver: NVIDIA
Kepler and later, AMD GCN and later, Intel Gen9 (Skylake) and later. With
the fallbacks above it also runs on Mesa's lavapipe (software Vulkan), which
behaves like a mobile driver: a 128 MiB storage range and 8-lane subgroups.

## Known limitations

- Results that differ from native CUDA (denormals on NVIDIA, `.rn`
  rounding, NVIDIA's `rem.s32`, approximation units, float atomics,
  racy kernels, unfused products in SampleCloth) are listed in
  [`accuracy.md`](accuracy.md), with their causes and why each is accepted.
- `%clock` reads the subgroup clock of `VK_KHR_shader_clock` and is 0 on
  devices without it. Only PhysX 2.7.5 uses it, to seed the random numbers
  of fluid force fields, which differ between runs natively too.
- 64-wide subgroups are tested only on RDNA with `PXVK_SUBGROUP_SIZE=64`,
  not on GCN hardware. The captured warp-synchronous launches (radix sort
  and scan, blocks of 128 and 256 threads) fill whole subgroups; blocks
  that leave one half-filled (32 or 96 threads) are covered only by
  opcheck's `shfl` variants.
- Warp emulation and the split heap are slower than the normal paths (two
  workgroup barriers per warp-synchronous store; scalar heap accesses).
  Only devices that need them pay for that.
- 64-thread `UberSolver` launches (SampleCloth scenes 5 and 9) still pay
  30-80% of their GPU time for `.ftz` emulation on NVIDIA; frame rates are
  above native regardless.
- Streams and events are serialized on one queue; no host-mapped memory.
  Graphics interop is Direct3D 11 2D textures only, written by CUDA copies
  and passed to Direct3D through host memory on unmap (of the games traced,
  only Arkham Knight's smoke uses interop). CUDA arrays are point-sampled with a zero border, without filtering,
  layers or mipmaps. `cuD3D11GetDevice` still names pxvk's device for any adapter, since
  PhysX 3 has no GPU PhysX otherwise ([`64-bit.md`](64-bit.md)). The device
  reports `CAN_MAP_HOST_MEMORY` as 0, so PhysX 3 GPU (Batman: Arkham
  Origins) copies with `cuMemcpy*Async` instead of having its
  `MemCopyBatchedAsync` kernel write mapped pinned memory;
  `cuMemHostAlloc` still accepts `DEVICEMAP` without providing a device
  pointer.
- Events are timestamped when `cuEventRecord` is called, not when the GPU
  reaches them, because work is batched until a synchronization:
  `cuEventElapsedTime` measures host time. Use `PXVK_PROFILE` for GPU times.
- Contexts are simplified to what PhysX does (one context per thread at a
  time): `cuCtxCreate` replaces the current context instead of pushing it,
  destroying a context clears it only from the calling thread's stack, and
  `cuCtxSetCurrent(NULL)` clears rather than pops. The primary context
  ignores its flags and creation parameters. Neither destroying nor resetting
  a context frees the memory allocated in it.
- One process-wide lock covers every driver call, including GPU waits. A
  thread killed by `ExitProcess` while inside a call leaves it held, so a
  CUDA call from DLL detach in that state would hang.
