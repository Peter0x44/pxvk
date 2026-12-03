# The CUDA heap on integrated GPUs with a small carve-out

Why the CUDA heap can come from system memory, what that costs a 32-bit
process, and how pxvk keeps it within bounds. Jordan Miller found the
problem on his Ryzen laptop and wrote the first fix, which this
reimplements. The measurements were made in December 2026 on two AMD
laptops.

| Laptop | GPU | AMD driver | Memory reported to Vulkan |
|---|---|---|---|
| Lenovo 82EY (Jordan Miller's) | Ryzen 7 4800H iGPU (Renoir), with a GTX 1650 | 20.10.28.10 (2020, Vulkan 1.2.133) | two 256 MiB device-local heaps (the 512 MiB carve-out) and 3518 MiB of system memory |
| HP ZBook Ultra G1a (the AMD test laptop) | Radeon 8060S (Strix Halo) | 26.11.2 | 68–72 GiB device-local and 34–36 GiB of system memory, whatever the carve-out |

## The problem

pxvk keeps all CUDA device memory in one Vulkan buffer, the heap
(`architecture.md`). It came from device-local memory, at most three
quarters of the largest device-local heap. Total memory (`cuDeviceTotalMem`)
was the larger of that limit and device-local memory.

AMD's 2020 driver for the 4800H calls only the BIOS carve-out device-local.
The heap limit was 192 MiB and the total 256 MiB. Batman: Arkham Origins
enables GPU APEX only from 1 GiB of total memory (`compatibility.md`), so
it quietly stayed on CPU PhysX. Its benchmark needs a 317 MiB heap (it
grows 0 → 130 → 162 → 203 → 254 → 317 MiB) plus about 60 MiB of pinned
memory.

The rest of RAM is a separate Vulkan heap that the GPU reaches just as
well. The first fix took the heap from there: no required flags,
host-visible preferred, up to half of that heap. That worked on the
4800H, with three flaws:

1. `find_memory` took the first host-visible type. On a driver that lists
   a device-local, host-visible type (on the carve-out) first, the heap
   would land back in the carve-out. Both drivers above happen to list the
   system type first.
2. A first probe of a 32-bit process on the 4800H could allocate far
   less of that memory than advertised. pxvk would promise memory that is not
   there.
3. Total memory passed the 1 GiB check only as a side effect of the
   larger heap limit.

## Measurements: `pxvk-heapprobe`

`pxvk-heapprobe` (in the tester package, `development.md`) lists the heaps
and memory types, then allocates one type in growing single blocks, in
64 MiB blocks until failure, and as heap growth (hold X, allocate X + X/4
beside it). It reports the process's largest free region of address space
after each. `--2gb` reserves everything above 2 GiB, as for a process
without `/LARGEADDRESSAWARE`.

On AMD's Windows driver every host-visible allocation takes its full size
in process address space and private commit at `vkAllocateMemory`,
mapped or not, filled by the GPU or not. That includes device-local,
host-visible memory. Plain device-local memory takes none: the 8060S held
4 GiB of it with the address space unchanged. Both laptops behave the same
way. Creating the Vulkan device alone takes 450 MiB (8060S) to 627 MiB
(4800H) of a 2 GiB process's address space.

| System-heap memory, 32-bit process | 4800H, 2 GiB | 4800H, large-address-aware | 8060S, 2 GiB | 8060S, large-address-aware |
|---|---|---|---|---|
| Largest single block | 1152 MiB | 1984 MiB | 1280–1408 MiB | 1984 MiB |
| Held in 64 MiB blocks | 1536 MiB | 3392 MiB | 1472 MiB | 3456 MiB |
| Largest heap X that can grow to X + X/4 | 512 MiB | 1088 MiB | 576 MiB | 1344 MiB |

The largest block always follows the largest free region. That first
probe's figures (448 MiB, 1280 MiB large-address-aware) were not
reproduced. `BatmanOrigins.exe` is large-address-aware.

The 8060S reports 68 GiB device-local even at its minimum 512 MiB
carve-out (Windows then sees 512 MiB of dedicated memory), and that memory
works and costs no address space. That driver never needs the
system-memory path; it can only be forced there.

## The solution

All four parts apply only to integrated GPUs.

1. **Choose the system heap.** If device-local memory is under 1 GiB and
   half of the largest heap that is not device-local is more than three
   quarters of it, the heap comes from that heap, up to half of it.
   `create_buffer` takes a memory-type mask; `ensure_heap` tries that
   heap's types the host does not cache first (the heap is never mapped,
   and the GPU then does not snoop CPU caches), then any of its types.
   Only types the driver allows for the heap buffer are used, which leaves
   out AMD's device-coherent types (they need a feature pxvk does not
   enable). This is checked with a throwaway buffer once the device exists:
   if no type of the system heap is allowed, the heap stays device-local,
   with device-local limits and total memory, instead of promising memory
   it cannot allocate.
   On both laptops this is type 1, plain host-visible coherent memory.
2. **Report the heap's memory as total memory.** `cuDeviceTotalMem` is the
   size of the memory the heap comes from: the system heap on this path
   (3518 MiB on the 4800H), device-local memory otherwise, up to 3840 MiB.
   Free memory (`cuMemGetInfo`) still follows the heap limit, so a lower
   limit never turns GPU APEX off.
3. **Fit the address space** (32-bit processes, this path only). Once the
   device exists, the heap limit is at most half the largest free region,
   after 128 MiB for pinned memory and staging: growth needs the old and
   the new heap at once. The application keeps allocating, so a growth can
   still fail; the limit then drops below the size that failed, and
   `cuMemGetInfo` stops offering it.
4. **`PXVK_HEAP_MEMORY=system`** forces this path on any integrated GPU,
   for testing (`environment.md`).

The log shows all of it (lines from the squeezed-address-space tests
below):

```
init ... heap_limit=952MiB total_memory=3840MiB heap_memory=system ...
heap address space: largest free 2032MiB, heap limit capped to fit
heap grow 806336KiB -> 975226KiB type=1 largest_free=1388MiB
heap limit lowered to 428031KiB (largest free address space 399MiB)
```

## Results

On the 8060S, forced to system memory:

- **FluidMark:** 358–360 SPS against 343–352 from device-local memory
  (three interleaved pairs). Not large-address-aware, it starts with
  1376 MiB free and gets a 624 MiB limit for its 258 MiB heap; once that
  has grown, its largest free region is 228 MiB.
- **Batman: Arkham Origins benchmark** (2880×1800, PhysX High, V-Sync on;
  address space sampled every 0.5 s from outside the process):

  | | System memory | Device-local (control) |
  |---|---|---|
  | Average fps | 91.6 | 93.3 |
  | Heap | 317 MiB, type 1 | 317 MiB, type 0 |
  | Lowest largest free region | 964 MiB | 1789 MiB |
  | Peak private memory | 2138 MiB | 1654 MiB |

  The heap costs more largest-free region than its size: each copy lands
  inside the large free region and splits it. The last growth needed
  317 MiB contiguous with 964 MiB available.
- **Squeezed address space** (a 32-bit test program driving `nvcuda.dll`):
  with 2032 MiB free the limit is 952 MiB and is filled exactly; squeezed
  to 598 MiB before startup it is 235 MiB; squeezed to 399 MiB afterwards,
  the growth to 418 MiB fails, the limit drops to 418 MiB, and smaller
  allocations still work.
- The regression check passes with and without `PXVK_HEAP_MEMORY=system`.

## Workaround without the code path

Device-local memory takes no address space, so a larger carve-out avoids
the cost entirely. On the 4800H's driver the carve-out is split into two
device-local heaps and pxvk uses the larger one, so a carve-out helps only
once one heap reaches 1 GiB (Arkham Origins' check) or what the
application needs. A 512 MiB carve-out is not enough. How that driver
splits a larger carve-out is not yet measured.

## Alternatives considered

- **Growing less often, or allocating the heap at its limit up front.**
  The peak is the last growth (old and new heap together) however many
  came before; allocating up front costs the whole limit in address space
  for the whole run.
- **Sparse binding:** one large buffer whose memory is added as it grows,
  with no copy and no second block. It needs sparse support for
  system-memory types on these drivers and changes the heap's design; not
  justified while the cap suffices.
- **Memory outside the 32-bit process:** GPU-only system memory created
  through Direct3D 12 and imported into Vulkan, or a 64-bit helper process
  owning the Vulkan device, with the 32-bit runtime forwarding calls. The
  helper would also save the ~450 MiB the driver itself takes, but changes
  the runtime's architecture.
- **`VK_EXT_map_memory_placed`** chooses where a mapping goes, not whether
  an allocation takes address space, and neither AMD driver has it. Wine
  uses it to place 32-bit applications' mappings below 4 GiB on Linux
  hosts; there the host driver, not AMD's Windows driver, decides what
  takes address space, and the heap is never mapped.
- **A newer driver** for the 4800H may report memory as the 8060S's does;
  not yet tried.

## Open

- An Arkham Origins benchmark on the 4800H laptop. Its log should show
  `total_memory=3518MiB`, the heap growing as type 1, the free address
  space, and GPU APEX on.
- `pxvk-heapprobe` on that laptop at the largest carve-out its BIOS offers.
- The regression check on NVIDIA and Intel (their path is unchanged).
- Arkham Origins against CPU PhysX on the 8060S.
