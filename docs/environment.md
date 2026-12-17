# Settings and environment variables

This is every setting read by pxvk and its tools. Each is an environment
variable; set it in the shell that starts `pxvk-launch.exe` (PowerShell:
`$env:NAME = "value"`, `cmd.exe`: `set NAME=value`), and the launched
application inherits it.

The runtime's settings (the two runtime tables below and the capture
variables pxvk reads) can also go in a `pxvk.ini`, one `NAME = value` per
line, in two places:

- next to `nvcuda.dll` (with `pxvk-launch.exe`, its folder): for every
  application pxvk runs in;
- next to the application's executable: for that application only, over
  the first.

An environment variable overrides both files. In a `pxvk.ini`, lines
starting with `;` or `#` are comments, a comment may also follow a value
after a space, values may be quoted, and relative paths (`PXVK_LOG`,
`PXVK_CACHE_DIR`, `PXVK_CAPTURE_DIR`, `PXVK_DUMP_SPIRV`) are relative to the
file's folder. The file is UTF-8. Sections (`[...]`) are not supported, and
an unknown name is ignored with a warning in the log. The log's first lines
name the files read and every setting in use with its source. The tools
(`pxvk-replay`, `pxvk-opcheck`, ...), the harness, the frame logger and the
tracer read environment variables only.

Conventions:

- **Switches** are on for any value except empty, `0`, `off`, `false` and
  `no` (case-insensitive). `PXVK_SYNC=1` and `PXVK_SYNC=yes` enable it, and
  `PXVK_SYNC=0` disables it.
- **Folders** named by a runtime or tracer variable are created if missing,
  including parent folders. For `PXVK_LOG` this is the folder containing the
  log file.
- The runtime ignores environment values longer than 1023 characters.

## Runtime (`nvcuda.dll`): for users and testers

| Variable | Values | Default | Effect |
|---|---|---|---|
| `PXVK_LOG` | file path (empty in a `pxvk.ini`: no log) | no log | Writes the log. The file is **replaced** on each run. It starts with the `pxvk.ini` files read and the settings in use (`setting NAME=value (source)`). The `init` line names the device and its capabilities (`sms=` is the SM count reported to CUDA: NVIDIA's SMs, AMD's compute units, or 0 on Intel, where the persona's 16 is used) and ends with `nvapi=` (see `PXVK_NVAPI`). The log then records context creation, module loads, kernel compiles and first launches, errors, unsupported calls, and a `stats` line about every 5 s. |
| `PXVK_DEVICE` | device-name fragment (case-insensitive, e.g. `radeon`, `nvidia`, `intel`) or index (`0`, `1`, ...) | the first discrete GPU, otherwise device 0 | Selects the Vulkan device. If nothing matches, CUDA initialization fails and PhysX uses the CPU. The log then shows `init failed: ...; available devices: "0: ..." "1: ..."`, listing the names and indices to use. |
| `PXVK_NVAPI` | `system` (case-insensitive) | pxvk's NVAPI | `system` makes PhysX's hardware-PhysX check use the NVIDIA driver's `nvapi.dll` (`nvapi64.dll` in 64-bit games) instead of `pxvk-nvapi.dll`. Only useful on NVIDIA machines. Without an NVIDIA driver it leads to CPU PhysX. Other values keep the default. The log's first line shows the result: `nvapi=pxvk`, `nvapi=system`, or `nvapi=missing` (no `pxvk-nvapi.dll` next to `nvcuda.dll`, so PhysX uses the driver's NVAPI or none). |
| `PXVK_CHILDREN` | switch | on | pxvk loads itself into every program of the same bitness (32- or 64-bit) started by a process it runs in, so a game launcher started through `pxvk-launch` (for example by a Steam launch option) passes it on to the game. `0` turns this off. |
| `PXVK_CACHE_DIR` | folder path, or `off` (case-insensitive) | `%LOCALAPPDATA%\pxvk` | Where the Vulkan pipeline cache (`pipelines-<driver cache UUID>.bin`) is kept, so later runs skip compilation. `off` disables the cache. |

## Runtime: debugging and profiling

The log output of these needs `PXVK_LOG`.

| Variable | Values | Effect |
|---|---|---|
| `PXVK_API_LOG` | switch | Also logs every memory copy, synchronization, texture binding and launch, tagged with the harness frame number (`f=`) and the calling thread (`t=`). The log grows quickly. |
| `PXVK_PROFILE` | switch | Measures GPU time per kernel with timestamp queries. Every 500 launches (as well as every 5 s) it logs a `stats` line plus a `profile` line per kernel with launch count and total/average time. Transfers get lines of their own: `[upload]`, `[download]`, `[copy]`, `[fill]`, `[pinned to device]` and `[device to pinned]`. Each timed operation waits for the previous one first, so it is not charged for earlier work (`testing.md`). |
| `PXVK_SYNC` | switch | Waits for the GPU after every operation instead of batching. Very slow. Use it to tell a synchronization bug from a computation bug. |
| `PXVK_DUMP_SPIRV` | folder path | Writes every compiled kernel as `<module hash>_<kernel name hash>_<variant>.spv`. Does not need `PXVK_LOG`. |
| `PXVK_NO_FTZ_EMULATION` | switch | Ignores `.ftz` where pxvk would emulate it (NVIDIA, whose Vulkan driver has no fp32 flush-to-zero): faster, but subnormals then survive where native CUDA flushes them, so results are no longer bit-exact. The log's `init` line shows `ftz_emulation=`. No effect on devices with native flush-to-zero (Intel). |
| `PXVK_NO_FLOAT_ATOMICS` | switch | Compiles global float atomic adds as a compare-and-swap loop even where the device has native float atomics (`VK_EXT_shader_atomic_float`), for comparing the two. The log's `init` line shows `float_atomics=`. |
| `PXVK_NO_MAXIMAL_RECONVERGENCE` | switch | Compiles warp-synchronous code with memory-only barriers even where the device has `VK_KHR_shader_maximal_reconvergence` (which gives subgroup control barriers at reconvergence points; `architecture.md`), for comparing the two. The log's `init` line shows `maximal_reconvergence=`. `pxvk-replay` and `pxvk-opcheck` read it too. |
| `PXVK_NO_INT64` | switch | Runs as on a device without `shaderInt64`, even where it has it: the feature is not enabled, and kernels use pairs of 32-bit integers for 64-bit ones (`64-bit.md`). For testing; results should not change. The log's `init` line shows `shader_int64=`, `pxvk-replay`'s first line `int64`. |
| `PXVK_SUBGROUP_SIZE` | a power of two | Runs every kernel in subgroups of that many lanes, if the device can require that size; for testing. 64 puts two warps in each subgroup, as AMD GCN always does (on AMD RDNA); below 32 (Intel offers 8 and 16) warp-synchronous code uses warp emulation, so kernels with `shfl`, `vote` or warp-synchronous code under nested branches fail to compile. Unset, or a size the device cannot require, warp-synchronous kernels run 32 wide and the rest at the driver's choice. The log's `init` line shows `warp_subgroup=`. `pxvk-replay`, `pxvk-opcheck` and `pxvk-warptest` read it too. |
| `PXVK_SM_COUNT` | number | The multiprocessor count reported to CUDA, instead of the real SM count (NVIDIA) or the persona's 16 (`0`). For comparing launch sizes; APEX sizes its grid-stride launches by it. |
| `PXVK_HEAP_MEMORY` | `system` (case-insensitive) | On an integrated GPU, takes the CUDA heap from system memory (the largest Vulkan heap that is not device-local, up to half of it) even where the driver reports 1 GiB or more of device-local memory. That is the automatic choice only below 1 GiB (`architecture.md`); this forces it for testing. Other values, and discrete GPUs, keep the default. The log's `init` line shows `heap_memory=system` or `device` and the `total_memory=` reported to CUDA, and each `heap grow` line the Vulkan memory type and the largest free region of address space. In 32-bit processes the system-memory heap is capped to fit the free address space (`heap address space` line). |
| `PXVK_MAX_SHARED` | bytes | Lowers the shared memory pxvk assumes per workgroup, so that larger kernels take the storage-backed variant, e.g. `32768` on NVIDIA to behave like Intel. |
| `PXVK_PIPELINE_STATS` | switch | Prints the driver's statistics for each pipeline (register count, binary size, ...) to **stderr**, if the driver supports `VK_KHR_pipeline_executable_properties`. GUI applications have no visible stderr, so use it with `pxvk-replay` or redirect the output. Does not need `PXVK_LOG`. |
| `PXVK_VALIDATION` | switch | Enables the Khronos validation layer (`VK_LAYER_KHRONOS_validation`) with synchronization validation and writes its warnings and errors to the log as `vulkan warning ...` / `vulkan error ...` lines (the tools print them to stderr). pxvk is 32-bit, so the layer must be 32-bit (`testing.md`); pxvk finds it next to `nvcuda.dll` (or a tool's executable) or through `VK_ADD_LAYER_PATH`. The log's `validation` line says whether it is on. Slow: Batman: Arkham Origins' benchmark runs at about 130 instead of 207 fps. |

## Launch capture (differential testing)

See [`testing.md`](testing.md). pxvk and the native tracer
(`tools/nvcuda-trace`) write captures in the same format.

| Variable | Read by | Values | Effect |
|---|---|---|---|
| `PXVK_CAPTURE_DIR` | pxvk | folder path | Destination for pxvk's captures. Capturing requires this and one of `PXVK_CAPTURE_KERNEL`, `PXVK_CAPTURE_LAUNCHES` or `PXVK_CAPTURE_FRAMES`. pxvk's captures name no fatbin (`fatbin 0`), so replay them with `pxvk-replay --ptx-dir` (`testing.md`). |
| `PXVK_CAPTURE_FRAMES` | pxvk, tracer | frame numbers and ranges, e.g. `150,450,750` | Snapshots device memory around every launch in these frames, as numbered by the harness (`PXVK_FRAME`). Only works under the harness; ignored when `PXVK_CAPTURE_KERNEL` or `PXVK_CAPTURE_LAUNCHES` is set. |
| `PXVK_CAPTURE_LAUNCHES` | pxvk, tracer | launch ordinals and ranges, e.g. `100-120,500` | Snapshots these launches by ordinal. Use it for applications without the harness, such as games. |
| `PXVK_CAPTURE_KERNEL` | pxvk, tracer | part of a kernel's (mangled) name, e.g. `HybridUberSolverILj1024ELb1`, or several separated by `\|` | Snapshots the first `PXVK_CAPTURE_COUNT` launches of each matching kernel, for kernels whose ordinals vary from run to run. With `PXVK_CAPTURE_LAUNCHES` also set, only matches inside those ordinal ranges count. |
| `PXVK_CAPTURE_COUNT` | pxvk, tracer | number | How many launches of each matching kernel `PXVK_CAPTURE_KERNEL` captures. Default `4`. |
| `PXVK_TRACE_DIR` | tracer | folder path | Tracer output folder. Defaults to `%TEMP%\pxvk-nvcuda-trace`. `pxvk-trace.exe --output DIR` sets it. |
| `PXVK_TRACE_TIMING` | tracer | switch | Logs native per-kernel GPU times, the counterpart of `PXVK_PROFILE`. |
| `PXVK_API_LOG` | tracer | switch | Per-call log in the trace folder with the same `api f=<frame> t=<thread>` prefix as pxvk's, for sequence comparison. Individual messages are close but not identical (the tracer logs what native CUDA was asked, pxvk what it did). |

## Benchmark harness (`pxvk-harness.dll`)

`tools/bench.py` sets these. Set them by hand only when running
`pxvk-run.exe` directly. The harness is a test tool for the GLUT SDK samples,
not part of what testers use.

| Variable | Values | Effect |
|---|---|---|
| `PXVK_HARNESS_OUT` | folder path | Output folder for `frames.csv`, `summary.txt`, `harness.log`, `watchdog.log` and frame captures. Default: the current folder. Only the last folder level is created. |
| `PXVK_HARNESS_FRAMES` | number | Exits the application after this many frames. `0` or unset runs until closed. |
| `PXVK_HARNESS_DT_US` | microseconds | Virtual time step per frame (bench.py uses `20000`), which makes runs deterministic. `0` or unset uses real time. |
| `PXVK_HARNESS_KEYS` | `frame:keys,...`, e.g. `300:2,600:3` | Presses the given keys at the given frames (bench.py's scene sweeps). |
| `PXVK_HARNESS_CAPTURE` | comma-separated frame numbers | Saves the framebuffer as `frame_NNNNN.bmp` at these frames. |
| `PXVK_HARNESS_VSYNC` | switch | Keeps vsync on. By default the harness turns it off to measure throughput. |
| `PXVK_FRAME` | (set by the harness) | The current frame number, which the harness publishes for capture selection and API-log tagging. Do not set it yourself. |

## Game frame-time logger (`pxvk-framelog.dll`)

`tools/game-bench.py` sets these.

| Variable | Values | Effect |
|---|---|---|
| `PXVK_FRAMELOG_OUT` | file path | Where the injected logger writes one `IDirect3DDevice9::Present` time per line, in microseconds. |
| `PXVK_FRAMELOG_FPS` | number | Caps the frame rate at each `Present`, so that native and pxvk step a game's physics at the same pace when compared by eye. |
| `PXVK_FRAMELOG_LOAD` | DLL path | A DLL the logger loads first; pxvk's `nvcuda.dll` for pxvk runs, because `pxvk-launch --inject-dll` injects the logger instead of pxvk. |

`bench.py` also sets `SHIM_MCCOMPAT=0x800000001` for native runs. This is a
Windows/NVIDIA Optimus setting, not a pxvk variable. It forces OpenGL onto
the NVIDIA GPU, so native and pxvk images come from the same GPU.
