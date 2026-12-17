# Developing pxvk

pxvk takes the place of the NVIDIA CUDA driver (`nvcuda.dll`) inside a GPU
PhysX application. It compiles PhysX's GPU kernels from PTX to SPIR-V at
runtime and runs them with Vulkan compute. It is not a general CUDA
implementation ([`charter.md`](charter.md)).

## Building

Requires CMake, Ninja, Python 3 and a 32-bit (i686) MinGW-w64 toolchain
(w64devkit, or a distribution's `i686-w64-mingw32` cross compiler). MSVC is
not supported: it cannot undecorate the `__stdcall` driver exports the way
MinGW's `--kill-at` does. Dependencies are fetched during configuration.

```powershell
cmake -S . -B build/x86 -G Ninja -DCMAKE_C_COMPILER=i686-w64-mingw32-gcc `
      -DCMAKE_CXX_COMPILER=i686-w64-mingw32-g++ -DCMAKE_BUILD_TYPE=Release
cmake --build build/x86
```

The runtime and developer tools also build for 64-bit games, with the same
w64devkit. Batman: Arkham Knight's paper debris and smoke run on it
([`64-bit.md`](64-bit.md)):

```powershell
cmake -S . -B build/x64 -G Ninja -DCMAKE_C_COMPILER=x86_64-w64-mingw32-gcc `
      -DCMAKE_CXX_COMPILER=x86_64-w64-mingw32-g++ -DCMAKE_BUILD_TYPE=Release
cmake --build build/x64
```

On Linux, add `-DCMAKE_SYSTEM_NAME=Windows -DCMAKE_SYSTEM_PROCESSOR=x86`
(as CI does); [`linux.md`](linux.md) covers that and running under Wine.

`build/x86` then contains the three runtime files (`pxvk-launch.exe`,
`nvcuda.dll`, `pxvk-nvapi.dll`), which depend only on Windows system DLLs,
the drop-in proxy `game-folder/PhysXLoader.dll` (`src/proxy`), and the
developer tools below. `build/x64` has the same without the proxy. The files
have the same names, so keep the two apart; `pxvk-launch.exe` refuses a
program of the other bitness. The release package is 32-bit only so far.

`python tools/package.py` turns a build into the release package
(`dist/pxvk-<commit>/` and `.zip`): the runtime files, `game-folder`, the
user guide (`docs/install.md` as `README.md`), whose links to other
documents point to GitHub. Developer tools and documents stay out of it. It refuses binaries that import
non-system DLLs.

CI (`.github/workflows/build.yml`) builds every push and pull request in a
Fedora container with its `i686-w64-mingw32` cross compiler (GCC 16, posix
threads and `msvcrt.dll`, as in w64devkit) and uploads that package as the
`pxvk-<commit>` artifact on the run's page. CI has no GPU, so it does not
run the GPU tests.

## Documentation

| Document | Contents |
|---|---|
| [`architecture.md`](architecture.md) | design, Vulkan requirements, known limitations |
| [`accuracy.md`](accuracy.md) | known differences from native CUDA results, their causes, and why they are accepted |
| [`testing.md`](testing.md) | differential testing, profiling, regression check |
| [`environment.md`](environment.md) | every environment variable |
| [`mirrors-edge.md`](mirrors-edge.md) | Mirror's Edge setup, scenes and workloads |
| [`install.md`](install.md) | installing, running and reporting (for testers) |
| [`linux.md`](linux.md) | building on Linux and running under Wine |
| [`compatibility.md`](compatibility.md) | PhysX runtimes, games and what pxvk runs |
| [`64-bit.md`](64-bit.md) | 64-bit games: status, what Batman: Arkham Knight needs, and the design |
| [`gpus.md`](gpus.md) | tested GPUs, vendor quirks, subgroup sizes and extension support |
| [`nvidia-32bit-physx.md`](nvidia-32bit-physx.md) | how NVIDIA's driver restores 32-bit PhysX on RTX 50 |
| [`integrated-gpu-heap.md`](integrated-gpu-heap.md) | why the CUDA heap can come from system memory on integrated GPUs, its 32-bit address-space cost, and the measurements |
| [`maximal-reconvergence-drivers.md`](maximal-reconvergence-drivers.md) | how Intel's and NVIDIA's compilers implement maximal reconvergence, and why only Intel's is slow |
| [`roadmap.md`](roadmap.md) | open work |
| [`charter.md`](charter.md) | goal and scope |

## Development tools

| Tool | Purpose |
|---|---|
| `pxvk-ptxc` | compile PTX kernels to SPIR-V |
| `pxvk-opcheck` | compare every PTX instruction variant with the native driver |
| `pxvk-cudatest` | test `nvcuda.dll` through NVIDIA's CUDA runtimes, as PhysX 2.x and FleX use it |
| `pxvk-warptest` | stress warp-synchronous shared memory with skewed lanes, per barrier strategy |
| `pxvk-replay` | replay captured native kernel launches on Vulkan and grade the results |
| `pxvk-nativeinfo` | native kernel attributes and compiled code, for comparison |
| `pxvk-heapprobe` | a device's heaps and memory types, and how much of one type a 32-bit process can allocate against its address space (`--2gb` for a process without `/LARGEADDRESSAWARE`) |
| `pxvk-run`, `pxvk-harness.dll` | deterministic runs of the GLUT SDK samples (used by `bench.py`) |
| `tools/nvcuda-trace` | native CUDA proxy that logs calls and captures launches, for 32- and 64-bit programs (separate CMake project) |
| `tools/check.py` | regression check: corpus, opcheck, CUDA runtime test, replays |
| `tools/package.py` | build the release package (`dist/pxvk-<commit>.zip`) |
| `tools/bench.py` | native/pxvk sample runs, frame rates and image comparison |
| `pxvk-framelog.dll`, `tools/game-bench.py` | native/pxvk frame-time runs of Direct3D 9 games (Borderlands 2's PhysX benchmark) |
| `tools/synth-cloth-normals.py` | synthetic captures of PhysX 2.8.4's cloth normal kernel (float atomics) for replay and timing |
| `tools/capture-diff.py` | find the first diverging launch between native and pxvk captures |
| `tools/extract-physx-ptx.py` | extract the PTX corpus from a PhysX DLL |
| `tools/gen-stubs.py` | regenerate `src/runtime/stubs.cpp` from `unsupported-exports.txt` (needs the CUDA toolkit headers) |

PhysX PTX, captures, samples and game files are proprietary: keep them in
`tmp/` or `test-output/`, which git ignores.

## Technical status

Tested on an RTX 3070 laptop (with its Intel UHD iGPU) and on a Radeon 8060S
laptop with no NVIDIA driver.

- All 70 PhysX 2.8 kernels (17 modules, the same in the SDK samples and
  Mirror's Edge) compile and pass `spirv-val`. FluidMark's PhysX 2.8.4
  brings 17 different modules, which also run without errors.
- On NVIDIA, every PTX instruction variant PhysX uses is bit-exact against
  the native driver, including ptxas-style FMA contraction, except the
  accepted differences in [`accuracy.md`](accuracy.md) (denormals without
  `.ftz`, `.rn` division and square roots, `rem.s32`). Replaying native
  kernel captures: 84 of 90 SampleCloth launches and all 112
  SampleParticleFluid launches are bit-exact; the other six are within 4 ULP
  (see [`accuracy.md`](accuracy.md)).
- Other GPUs differ from NVIDIA by 1–2 ULP in the hardware `rcp`, `rsqrt`
  and `sqrt` approximations.
- Mesa's lavapipe (software Vulkan) runs everything through the fallbacks
  for limited devices, with the same replay results as the Intel UHD. It is
  a test device, not a speedup: on the i7-11800H, FluidMark runs at 28
  simulation steps/s against 39 with CPU PhysX.

FluidMark 1.5.4, 720 preset, mean of 10 interleaved runs on the RTX 3070
laptop:

| PhysX on | Simulation steps/s |
|---|---|
| RTX 3070, pxvk | 283 |
| RTX 3070, native CUDA | 269 |
| Intel UHD iGPU, pxvk | 132 |
| CPU PhysX (i7-11800H, 16 threads) | 39 |

The same preset on the RTX 5070 laptop (November 2026, NVIDIA driver
R621.01; three runs on the 5070, one each otherwise). Native CUDA is not an
option there: the driver has no 32-bit CUDA for FluidMark, so without pxvk
it finds no PhysX GPU and uses CPU PhysX.

| PhysX on | Simulation steps/s |
|---|---|
| RTX 5070 Laptop GPU, pxvk | 473–476 |
| Intel Graphics iGPU (Core Ultra 9 275HX), pxvk | 266 |
| CPU PhysX (Core Ultra 9 275HX, 24 threads) | 70 |

On the 3070 the SampleCloth scenes run as fast as native CUDA or faster. On
the Radeon 8060S the heavy cloth scenes run 2–3.6× faster than CPU PhysX,
and Mirror's Edge holds its 62 fps cap.
