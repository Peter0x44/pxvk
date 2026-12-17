# Roadmap

Open work in priority order. Known differences from native results are
listed in `docs/accuracy.md`, other limitations of the current design at
the end of `docs/architecture.md`.

## Current stage: 64-bit (charter stage 4)

Chosen in December 2026, after stage 3, and announced with pxvk 2.0.0 for
the next release. As the charter says, it starts with traces, not code:

- a 64-bit build of `tools/nvcuda-trace` (done, December 2026; `testing.md`);
- a native trace of Batman: Arkham Knight, to see its PTX (64-bit
  pointers), the runtimes it loads and any graphics interop (done, December
  2026);
- then the design for 64-bit device pointers (done: they stay 32-bit offsets
  into one buffer, with a zero upper half).

[`64-bit.md`](64-bit.md) has the trace's findings, the design and the order
of work: Arkham Knight's paper debris first, then its smoke, and Direct3D 11
sharing last. Its debris kernels match native in replays on NVIDIA and Intel,
and the debris runs in the game on both. The smoke's 3D textures and surfaces
are implemented, and its kernels match native in replays. Direct3D 11
sharing works through host memory, and the smoke runs in the game on NVIDIA.
Next: both effects on AMD, and a device loss seen once in the smoke's first
frames ([`64-bit.md`](64-bit.md)).

nanofuxion's experimental `x64` branch (a 64-bit build tried with the FleX
demo, not merged) is a reference, not a starting point to merge.

## Correctness

### 1. Rare nondeterminism in SampleCloth scene 2 (not reproduced)

Seen once: one 9-scene pxvk sweep on the RTX 3070 differed from native by 22%
of the pixels at frame 599 (scene 2), while other runs of the same build
matched native exactly. That run came during hours of heavy GPU load that
ended, minutes later, in a hard GPU/display lock of the laptop.

It did not reproduce in about 50 further runs of scenes 1–2 (alone, two
instances at once, and with an empty pipeline cache), nor in 640 replays of
the native scene 2 captures on NVIDIA (all bit-exact) and 240 on Intel (the
same result every time). The sample takes its time step from the harness's
virtual clock and waits for PhysX every frame, PhysX issues CUDA calls from
one thread per scene, and no PhysX kernel uses atomics. Treat it as a
hardware/driver glitch unless it recurs; then compare `PXVK_API_LOG` logs
(which record the calling thread) and pxvk captures of a diverging and a
matching run with `tools/capture-diff.py`.

### 2. Mirror's Edge against native

Done for the charter's first stage: a tester ran the game on pxvk and on
native GPU PhysX on an NVIDIA card (October 2026). The effects looked the
same and frame rates matched, about 72 FPS on pxvk against 70 natively in a
GPU-bound path-traced scene with cloth, where most of the cost is rendering.
The game's kernels are the 2.8.0 runtime's, which replay bit-exact.

Still useful later: native launch captures from the glass (server room) and
cloth (subway) scenes with `tools/nvcuda-trace`, for regression replays of
the game itself. Confirm which `Escape_p` checkpoint starts at the RPA glass
lobby (`docs/mirrors-edge.md`).

### 3. AMD bit-level validation

Done on the Radeon 8060S (AMD driver 26.8.1, no NVIDIA driver), using
`pxvk-nvapi.dll` for PhysX's NVAPI check: all 70 kernels compile and pass
`spirv-val`; SampleCloth and SampleParticleFluid run with no errors and
repeated runs are pixel-identical (the cloth solver uses storage-backed shared
memory, 32 KiB device limit); Mirror's Edge selects hardware PhysX and holds
its 62 fps cap.

The native RTX 3070 captures were then replayed on the Radeon (driver
26.9.1): SampleCloth, SampleParticleFluid and FluidMark give exactly the
Intel UHD results, and `check.py` passes. All 7 tolerated BAD launches are
the iterative cloth `UberSolver`, drifting through the approximation units.
Sweeps compared with native frames end every cloth and fluid scene the
same way as native, including cloth scenes 6 and 9, which differ from CPU
PhysX on native NVIDIA too. Details in `docs/testing.md`.

`pxvk-replay --mismatches` and `wrong_int=` then checked every wrong word:
the two integer-looking ones trace, through probes, to a single particle
flag decided by a float threshold test that the approximation units flip
(`docs/testing.md`).

## Usability

### 4. Starting games from store launchers

Two ways work (`docs/install.md`), both tested with Borderlands 2 started
from Steam (the `PhysXLoader.dll` proxy only to the main menu):

- A proxy `PhysXLoader.dll` copied into the game folder with `nvcuda.dll`
  and `pxvk-nvapi.dll`, replacing the game's own loader and handing calls
  to the System Software's shared loader, loads pxvk in PhysX 2.x games
  from any store or shortcut.
- The Steam launch option `"C:\pxvk\pxvk-launch.exe" %command%`; pxvk
  follows child processes of its own bitness, so game launchers pass it on.

Settings, the log included, can go in a `pxvk.ini` next to the game or
next to `pxvk-launch.exe` (December 2026), since launch options cannot set
environment variables on Windows.

Remaining:

- Games that do not ship `PhysXLoader.dll` (PhysX 3 games), started from
  GOG Galaxy or the EA app. A proxy for another DLL they import
  (`version.dll`, `winmm.dll`, `xinput1_3.dll`, ...) would cover them;
  check each game's imports.
- The `PhysXLoader.dll` proxy in Unreal Tournament 3 (2.7.3), Mirror's
  Edge and Batman: Arkham City.
- Automating the Mirror's Edge PhysX runtime renames documented in
  `docs/install.md`.

### 5. Tester feedback

A tester with an NVIDIA GPU received an early build (before
`pxvk-nvapi.dll` and CUDA 4.x fatbin support). Send a current build and
`docs/install.md`, and fold the results back in.

## Nice to have

### 6. Exactness on NVIDIA

Two of 90 replayed SampleCloth launches (`UberSolver`, scene 5) differ from
native by ≤ 4 ULP, and SampleCloth scene 5 ends with under 0.1% of its
pixels different; every other SampleCloth and SampleParticleFluid scene is
pixel-identical to native. The cause is ptxas leaving some products unfused
without a structural reason found so far (`docs/accuracy.md`).

### 7. Performance

Frame rates match or beat native on the RTX 3070. Remaining: the cloth
`UberSolver` kernel is ~19% slower per launch than native in scene 7, and
64-thread launches pay 30–80% for `.ftz` emulation on NVIDIA. NVIDIA's Vulkan
driver does not expose compiled machine code, which limits further analysis.

On Intel UHD, PhysX 2.8.4's cloth normal kernel spends up to three quarters
of its time in the shared-memory float atomic add loop (180 µs for a
1024-vertex cloth against a 43 µs floor; `docs/testing.md`). Intel has no
native shared float atomic add. Neighbouring triangles, which sit in the
same subgroup, add to the same vertices, so the loop's retries are likely
the cost; combining equal addresses within a subgroup before the atomic
might help. Worth measuring once a 2.8.4 cloth game shows how many such
launches a frame has.

In Arkham Knight on the RTX 5070 Laptop (`64-bit.md`), the paper debris
kernels together run as fast as native, and the smoke kernels 10% slower.
FleX's `CollideConvexes` takes 1.66 times native's time. TurbulenceFS's
kernels on its finest grid take 1.25 to 1.67 times: they read 13 to 26
texels a thread, from CUDA arrays kept as plain rows in the heap, where
native reads through the texture units from a tiled layout. Arrays as Vulkan
images read with `OpImageFetch`, or a tiled layout in the heap, might close
part of that. One launch of
each smoke kernel takes about 710 µs on pxvk against 658 µs natively, so the
gap is about 50 µs a step, less than the 0.35 ms submit delay paid at each
sync (`64-bit.md`).

### 8. NVAPI coverage

`pxvk-nvapi.dll` implements the eight NVAPI interfaces that ZLUDA implements.
The native Mirror's Edge trace also calls `NvAPI_EnumLogicalGPUs`,
`NvAPI_EnumPhysicalGPUs`, `NvAPI_Stereo_IsEnabled` and two private ids
(`docs/mirrors-edge.md`). These return "no implementation", which has been
enough for the samples, Mirror's Edge and FluidMark. Add them only if another
application needs them.

## Later

### 9. Winlator on Qualcomm Adreno

Running Windows games through Winlator (Wine + Box64) on Android would use
the Adreno Vulkan driver (Qualcomm's or Mesa Turnip). Known obstacles:

- Most Android drivers, including Adreno ones, report a 128 MiB
  `maxStorageBufferRange`. The split heap (`docs/architecture.md`) handles
  this when the driver supports non-uniform storage-buffer indexing (Turnip
  does; Qualcomm's driver is unverified). Tested on lavapipe, which has the
  same limit.
- Adreno subgroups are 64 or 128 lanes, which contain whole warps, so warp
  emulation should not be needed; not verified on hardware.
- 32 KiB shared memory (storage fallback), and unknown float-controls support
  (FTZ emulation and possible NaN-comparison issues).
- The x86 runtime itself runs under emulation, so first-use compilation is
  slow; the persistent pipeline cache helps afterwards.

lavapipe already reproduces the storage-range limit on a PC
(`docs/testing.md`); the Khronos Vulkan Profiles layer could simulate the
remaining Adreno limits before testing on a phone.

### 10. More games

Alice: Madness Returns and Mafia II Classic. Trace them natively first: new
PTX modules or API usage would show up there. `docs/compatibility.md` lists
the 32-bit GPU PhysX games and runtimes; every 2.7.x/2.8.x runtime now
compiles, so what is left is tracing games that use them. Unreal Tournament
3 (2.7.3, PhysX Mod Pack maps) runs but has no native captures yet; capturing
its fluid and cloth kernels with `tools/nvcuda-trace` would check them
bit-exact on NVIDIA, if the 32-bit driver still runs it.

Batman: Arkham Origins (APEX 1.3, charter stage 3) runs on NVIDIA, Intel
and AMD, and 97 native captures of its APEX kernels replay EXACT or ok apart
from the racy multigrid solver (`compatibility.md`); they are part of the
regression check (`testing.md`). It needs neither graphics interop nor
GRB: the game leaves APEX destruction's GRB disabled, so the GRB runtime's
missing instructions (`bfind`, `.f64`) have no target
(`compatibility.md`). Stage 3 is closed (December 2026); what it left
out, for a game that turns out to need it: GRB (a possible test bed is
UDK from February 2011 on, which ships APEX 1.1 with `GRB_1_x86.dll` and
can enable GRB in its config, untested), Arkham Origins' three
non-compiling kernels (IOFX mesh output, two double-to-float grid
copies; never launched natively), and the other 32-bit PhysX 3.3 runtime
(`atom.global.inc.u32` in `simulateCloths`). Assassin's Creed IV, the other stage 3
title, is not planned: its only GPU PhysX effect is smoke from APEX
Particles and Turbulence, the modules Arkham Origins already exercises,
and no copy is available for testing. On AMD pxvk reports the
compute-unit count as the SM count (`architecture.md`), 40 on the Radeon
8060S as expected. An RDNA workgroup processor (two compute units, 20 on
the 8060S) matches an SM more closely: four 32-lane SIMDs, one pool of
shared memory and about 2048 resident threads. Run the benchmark there
with `PXVK_SM_COUNT` at 16, 20 and 40 to see which count suits APEX.

Integrated GPUs whose driver calls only a small carve-out device-local now
get a system-memory heap, capped to the 32-bit address space
(`architecture.md`). It has run only forced (`PXVK_HEAP_MEMORY=system`)
on the Radeon 8060S, whose driver reports 68 GiB device-local. Still to
do on the Ryzen 7 4800H laptop that needs it (AMD's 2020 driver, 256 MiB
device-local): an Arkham Origins benchmark, whose log should show
`total_memory=3518MiB`, the heap growing in system memory and the free
address space, with GPU APEX on; and `pxvk-heapprobe` at the largest
carve-out its BIOS offers, to see how that driver splits it, since a
carve-out of 1 GiB or more avoids the address-space cost only if one
device-local heap reaches 1 GiB.

pxvk's occupancy answer assumes 2048 threads per SM where the RTX 5070's
driver reports 1536, but it does not change Arkham Origins' launches: in
a native benchmark (5.5 million launches) and a minute on pxvk (1.6
million), APEX's grid-stride kernels never exceed 32 blocks at any block
size, and every APEX launch shape pxvk made also occurs natively.

### 11. Smaller launch captures

Every capture stores sparse before and after images of the whole heap: about
23 MB per FluidMark launch (1.9 GB for 82), and replay needs several copies
of the image in memory (it is linked large-address-aware for that). A kernel
changes a small part of the heap, so storing the after image as a diff,
chaining consecutive captures (the next launch's before image is this one's
after image plus host copies), compressing, and comparing only written pages
in replay would cut this to a small fraction.
