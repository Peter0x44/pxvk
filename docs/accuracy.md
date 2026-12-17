# Accuracy against native CUDA

pxvk aims to give the same bits as native CUDA on NVIDIA, and results within
the approximation units' error elsewhere. This document lists the known
exceptions: each with its cause, which PhysX and APEX code it reaches, how
it was measured, and why it is accepted rather than fixed. Add new entries
here.

Most of them only change results by an ULP or two, or around 10^-38
(denormals). Games show no visible difference; what they cost is EXACT
grades in opcheck and in capture replays (`testing.md`).

## opcheck differences

Expected `pxvk-opcheck` results against native CUDA (December 2026, run
through the renamed copy on the RTX 50 card, `testing.md`). `check.py`
allows these and fails on any other.

| Variant | RTX 5070 (621.01) | Intel iGPU | Cause |
|---|---|---|---|
| `add.f32`, `mul.f32` (no `.ftz`) | differ | exact | [denormals on NVIDIA](#denormals-on-nvidia) |
| `div.rn.f32` | differs | differs | [`.rn` rounding](#divrn-rcprn-and-sqrtrn-are-not-correctly-rounded), plus denormals on NVIDIA |
| `rcp.rn.f32`, `sqrt.rn.f32` | differ | ≤ 1 ULP | the same |
| `rem.s32` | differs | exact | [NVIDIA's `OpSRem`](#rems32-on-nvidia) |
| `div.full`, `div.approx`, `rcp`/`rsqrt`/`sqrt.approx` | exact | ≤ 2 ULP | [approximation units](#approximation-units-outside-nvidia) |
| `ex2.approx.ftz`, `lg2.approx.ftz` | exact | ≤ 2 ULP, `lg2` more near 1 | the same |
| `ex2.approx`, `lg2.approx` (no `.ftz`) | differ | as with `.ftz` | the same, plus denormals on NVIDIA |
| `atom.global.add.f32`, `red.global.add.f32` (64-bit) | exact | differs | [float atomics](#float-atomics-and-subnormals) |
| the two `red.add.f32` variants (32-bit) | native JIT failed | native JIT failed | not a pxvk difference: driver 621.01 cannot compile 32-bit `red.add.f32` for sm_120 (PhysX uses only the `atom` forms); `check.py` only runs opcheck on older NVIDIA cards, where they compile |

## Denormals on NVIDIA

**What differs.** f32 instructions without `.ftz` flush denormal (subnormal)
inputs and results to zero, where CUDA keeps them. On the RTX 5070 opcheck
shows it in `add`, `mul`, `div.rn`, `rcp.rn`, `sqrt.rn`, `ex2` and `lg2`. Against a GTX
1650 (driver 581.29), PR #2 also reported `sub`, `fma`, `neg`, `abs`,
`setp.eq`/`setp.lt`, and `rcp`/`sqrt`/`rsqrt.approx`. The effect is
largest where a denormal changes the result's magnitude:
`sqrt.rn(0x0000002b)` is about 10^-20 natively and 0 on pxvk, and the
reciprocal of the largest denormal is `0x7e800001` natively and infinity on
pxvk.

**Cause.** NVIDIA's Vulkan driver reports neither
`shaderDenormPreserveFloat32` nor `shaderDenormFlushToZeroFloat32`, and
flushes by default. pxvk cannot ask it to keep denormals. (`.ftz` is
emulated on NVIDIA for the opposite reason; see `architecture.md`.) Intel
has `DenormPreserve`, which pxvk enables, and is exact there.

**Where PhysX meets it.** PhysX 2.x and 3.x use instructions without
`.ftz` only for integer-to-float conversions, which never produce
denormals. APEX Particles and Turbulence use them throughout, so their
results can differ from native for values around 10^-38.

**Why accepted.** Values that small do not change what a game shows.
Keeping them means emulating every such instruction where the driver lacks
the mode: work on the bits for `neg`, `abs` and comparisons; a test and a
branch per `add`, `sub`, `mul` and `fma`, with an f64 path for the denormal
cases; scaling around `rcp`, `sqrt` and `rsqrt`. PR #2 (commits 7954337,
1ddde1a, 22b619e, 2171ff6) does this and matches a GTX 1650 in opcheck, at
an untimed cost in the APEX kernels on the GPUs pxvk targets most, and only
with `shaderFloat64`. Revisit if a game turns out to depend on denormals.

## `div.rn`, `rcp.rn` and `sqrt.rn` are not correctly rounded

**What differs.** These are correctly rounded in CUDA. pxvk compiles them to
Vulkan's `OpFDiv` and `Sqrt`, which are not. On Intel `rcp.rn` and
`sqrt.rn` differ in about 7% of opcheck's inputs, by at most 1 ULP. `div.rn`
also differs by 1 ULP, and gives ±infinity where the divisor is a denormal
(on both GPUs: drivers compute `a * (1/b)`, and the reciprocal overflows).
On NVIDIA the denormal flushing above comes on top.

**Cause.** GPUs have no exact divide instruction, only a fast approximate
reciprocal, and the two APIs promise different things about what is built on
it. CUDA follows IEEE 754, as scientific code expects: the compiler expands
each `.rn` division or square root into the approximation, correction steps
with `fma`, and a slow path for extreme values. Vulkan comes from graphics
and allows f32 division 2.5 ULP of error, and only for divisors between
2^-126 and 2^126; square root is specified as an inverted inverse square
root. Drivers use the fast hardware paths, `a * (1/b)`, without corrections.
Addition and multiplication are correctly rounded in both, so kernels without
these instructions can match bit for bit.

**Where PhysX meets it.** nvcc emits `div.rn.f32` for every float `a / b`
and `sqrt.rn.f32` for `sqrtf` unless code is built with `-use_fast_math`.
The PhysX 2.x and 3.x cores contain none, but Batman: Arkham Origins' APEX
1.3 modules (Particles, TurbulenceFS) contain about 1,200, and 16 of the
kernels it launches use them, most in the field samplers:
`BasicFS_fieldSamplerPointsKernel` (56), `BasicFS_fieldSamplerGridKernel`
(49), `IOFX_spriteTextureModifiersKernel` (38),
`BasicIOS_gridDensityGridLowPassKernel` (24),
`BasicIOS_simulateApplyFieldKernel` (21) and
`TurbulenceFS_fieldSamplerPointsKernel` (18). These account for some of
the Arkham Origins captures graded "ok" rather than EXACT.

In Batman: Arkham Knight's smoke, these kernels contain them and differ from
native on the RTX 5070 and the Intel iGPU (largest captured launch, words that
differ out of those the kernel changes):

| Kernel | RTX 5070 | Intel iGPU | Largest difference |
|---|---|---|---|
| `ParticleIOS_simulateApplyFieldKernel` | 17,118 of 672,051 | 16,962 | 2 ULP |
| `IOFX_spriteTextureModifiersKernel` | 5,024 of 545,547 | 5,024 | 4 ULP, or 4e-7 relative |
| `TurbulenceFS_dynamicGridGenVorticityKernel` | 4 of 363,193 | 1 | 1 ULP (half float) |
| `TurbulenceFS_dynamicGridCollisionApplyKernel` | 3 of 103,383 | 7,132 | 1 ULP (half float) |
| `TurbulenceFS_dynamicGridVorticityConfinementKernel` | exact | 5 of 202,858 | 1 ULP (half float) |

`IOFX_spriteModifiersKernel` and two `ParticleIOS_gridDensityGrid` kernels
(`LowPass`, `ApplyFrustum`) have them too, and differ in at most 30 words, by up to
4 ULP or 2e-6 relative. These causes were found from the instructions each kernel uses, not by
isolating every word; `GenVorticity` is the clearest case, as a `sqrt.rn` is
its only inexact instruction.

On Intel nearly all of `CollisionApply`'s differences are -0 where native has
+0 (all but one in the two launches examined). In solid cells it normalizes a vector as `x * rcp(sqrt(x * x))` and removes
the velocity along it. Where the vector lies on one axis the factor is exactly
±1 natively and the velocity cancels to 0. On Intel the rounding of the root
or its reciprocal leaves about -4e-10, which as a half float is -0.

**Why accepted.** The game cannot tell a 1-ULP difference in a particle
position. Correct rounding would cost every such instruction:
- in f64, as PR #2 (commit b06881b) does, which consumer NVIDIA GPUs run at
  about 1/64 of the f32 rate, and which the Intel iGPU lacks
  (`shaderFloat64 = false`);
- in f32, with two or three `fma` correction steps after the hardware
  result: cheaper and portable, but still extra work in each of those
  kernels, and nothing yet needs it.

Dividing by a denormal could be fixed separately by scaling both operands
(PR #2, commit 2171ff6).

## `rem.s32` on NVIDIA

**What differs.** With a negative operand, `rem.s32` gives the unsigned
remainder: -7 rem 3 is 0 (4294967289 mod 3), 7 rem -3 is 7.

**Cause.** A driver bug. NVIDIA's Vulkan driver computes `OpSRem` as
`OpUMod` whenever an operand is negative, whatever the integer type's
signedness (RTX 5070 with 621.01, 32- and 64-bit processes; also seen on a
GTX 1650 with 581.29). `OpSDiv` is right, and Intel's driver is right. A
standalone reproducer (plain Vulkan and SPIR-V, nothing from pxvk) was
prepared for NVIDIA in December 2026.

**Where PhysX meets it.** The only PhysX kernel with `rem.s32` is APEX
1.3's `TurbulenceFS_MultigridFreeSolve` (14 uses, on index arithmetic,
where operands are not negative). Batman: Arkham Origins does not launch
it.

**Why accepted.** The workaround, `a - (a / b) * b` (PR #2, commit
6689046), costs every GPU a multiply and a subtract for a case no target
reaches. opcheck's `rem.s32` variant shows when NVIDIA fixes it.

## Approximation units outside NVIDIA

On non-NVIDIA GPUs `rcp`/`rsqrt`/`sqrt.approx` and `div.full`/`div.approx`
(built on `rcp`) differ from NVIDIA hardware by 1–2 ULP; iterative solvers
amplify this into small numerical drift. `ex2.approx` and `lg2.approx`, which
become Vulkan's `Exp2` and `Log2`, also differ by up to 2 ULP on Intel. Near
`lg2(1) = 0` the difference is many ULP of a tiny result (3,373 in one opcheck
run), but at most 1.8e-7 in absolute terms. These are the hardware's own
approximations: matching NVIDIA's bit for bit would mean emulating its
units. `check.py` tolerates them in opcheck and grades replays on other
vendors with a tolerance.

On NVIDIA `ex2.approx.ftz` and `lg2.approx.ftz` are exact. Without `.ftz`
they differ only in [denormals](#denormals-on-nvidia): `lg2` of one is -infinity
instead of between -126 and -149, and an `ex2` result below 2^-126 is 0.

Arkham Knight's smoke meets this in
`TurbulenceFS_dynamicGridParticleDensityToParticlesKernel`, which raises the
density at each particle to a power (`powf`, with `rcp.approx` and
`ex2.approx`). On Intel about 60% of its results differ in the largest
captured launch (15,948 of 26,245), by at most 2 ULP. It is exact on the RTX 5070.

## Float atomics and subnormals

Float atomic add (`atom`/`red .add.f32`) rounds to nearest and, in global
memory, flushes subnormals as NVIDIA does, both with the native Vulkan
float atomic (where available, global memory only) and with the
compare-and-swap loop (opcheck exact on NVIDIA and Intel, with
`PXVK_NO_FLOAT_ATOMICS` forcing the loop). The exception is the native
atomic on newer Intel iGPUs: it keeps a subnormal already in memory, where
the native driver flushes it, so one opcheck variant differs there. This is
accepted: only a stored value of about 10^-38 is affected, and the next
`.ftz` instruction reading it flushes it anyway. The `DenormFlushToZero`
execution mode pxvk sets on Intel does not reach the atomic. AMD's native
atomic (Radeon 8060S) flushes it like NVIDIA, and the compare-and-swap loop
is exact there too (opcheck's CPU reference).

In shared memory NVIDIA keeps subnormal inputs and pxvk flushes them
(NVIDIA's Vulkan driver cannot preserve subnormals). PhysX 2.8.4's cloth
normal kernels start shared sums at 0 and add only flushed values, and
opcheck shows that pattern bit-exact; they could differ only if a partial
sum cancelled to a subnormal and a later addend were near 10^-38, which
would need triangle edges around 10^-15. Accumulation order follows thread
scheduling, natively too, so these kernels are not bit-exact against
native in practice.

## Racy kernels

APEX 1.3's `TurbulenceFS_Multigrid8x8x8Solve` updates cells in shared
memory and reads neighbouring ones without a barrier between (a red/black
Gauss-Seidel step without one between the colours), so its results depend
on thread timing and differ between replays of the same capture; it cannot
be bit-exact. `check.py` reports it but does not grade it (`RACY_KERNELS`).

Two kernels of Batman: Arkham Knight's smoke are like it:

- `TurbulenceFS_dynamicGridCoupleFromParticlesKernel` (APEX): every particle
  reads its cell's velocity, pulls it towards its own and stores it back
  without atomics, so of several particles in a cell the last one wins.
  Native's fourth run of a launch, graded against its first three
  (`pxvk-replay --native-rerun`), has as many wrong words as pxvk on the RTX 5070:
  9, 162, 212 and 92 in the four captured launches, against 3, 165, 278 and 89.
- `CreateParticleShapesIncremental_MultiStage_1` (PhysX 3) numbers new grid
  cells with an atomic counter and refers to them by number. In four launches
  of 123 to 26,245 particles, every particle was in the same cell as natively, and
  every cell had the same count, on the RTX 5070 and the Intel iGPU. Only the
  numbers differed.

`TurbulenceFS_dynamicGridCrudeAlloc*` (block numbers) and
`CreateParticleShapesIncremental_MultiStage_4` (lists per cell) also depend on the
order, in ways `pxvk-replay` can undo before comparing. They are exact.

`ParticleIOS_gridDensityGridFillFrustumKernel` sums floats with
`atom.global.add.f32`, so the last digits depend on the order of the additions.
Native differs from itself in 5 of the 12 words it changes in the captured
launch, and pxvk in 5 (RTX 5070) and 3 (Intel).

## Unfused products in SampleCloth

Even where every instruction PhysX uses is bit-exact on its own, 2 of 90
replayed SampleCloth launches (`UberSolver`, scene 5) differ from native on
NVIDIA by ≤ 4 ULP in some words. These kernels use no atomics;
the cause is ptxas leaving some products unfused for reasons no structural
rule found so far explains (in one x/y/z triple of identical `sub`s it
fuses x and y but not z, which accounts for about a fifth of the
difference). In a full sweep only SampleCloth scene 5 differs from native
(under 0.1% of the pixels); every other cloth scene and all
SampleParticleFluid scenes are pixel-identical. Starting point: replay the
"ok" cloth captures (launches 6643 and 6646). Unlike the entries above,
this one is not accepted, only unsolved.
