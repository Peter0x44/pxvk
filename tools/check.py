#!/usr/bin/env python3
"""pxvk regression checks.

  check.py [--build DIR] [--build64 DIR] [--ptx DIR] [--captures DIR ...] [--device NAME ...]
           [--no-opcheck] [--cudart DLL ...]

Steps (each skipped when its inputs are absent):
  1. build the 32-bit tree with CMake/Ninja (i686 MinGW by default), and the
     64-bit one (--build64, build/x64) if it has been configured
  2. compile every kernel entry of every module in --ptx with pxvk-ptxc and
     validate the SPIR-V with spirv-val (when on PATH): first with maximal
     reconvergence, as on desktop drivers, then with the memory-fence
     fallback for devices without it, then as for a device without
     shaderInt64
  3. pxvk-opcheck: every PhysX instruction variant against native CUDA
     (needs the NVIDIA driver; on RTX 50 cards it runs a copy renamed to a
     game the driver allows). The accepted differences in docs/accuracy.md
     are expected; any other fails the check. The 64-bit build's opcheck
     runs too, with and without shaderInt64
  4. pxvk-cudatest, a small CUDA application, on pxvk's nvcuda.dll through
     NVIDIA's CUDA runtimes (--cudart, by default those of the PhysX System
     Software), compared with the native driver if there is one
  5. pxvk-replay of every capture directory on every --device; any launch
     graded BAD or FAIL fails the check, except kernels in RACY_KERNELS

Captures and PTX come from proprietary PhysX binaries and stay local; see
docs/testing.md for how to produce them.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Kernels whose result depends on thread scheduling, so a replay cannot match
# native even on NVIDIA (docs/accuracy.md), and those that read pinned host
# memory, which captures do not have. pxvk-replay prints the first 48
# characters of a name.
RACY_KERNELS = tuple(name[:48] for name in (
    "TurbulenceFS_Multigrid8x8x8Solve",  # reads neighbours' shared memory with no barrier after an update
    "TurbulenceFS_dynamicGridCoupleFromParticlesKernel",  # particles in one cell overwrite each other's update
    "CreateParticleShapesIncremental_MultiStage_1",  # numbers new grid cells in the order threads arrive
    "MemCopyAsync",  # reads host memory
    "MemCopyBatchedAsync",  # reads host memory
))


def step(title):
    print(f"\n== {title}", flush=True)


def run_opcheck(opcheck, flags, label, devices, failures):
    """Runs one build's pxvk-opcheck on every device and grades the result."""
    original = opcheck
    renamed = None  # temporary folder holding the renamed copy (RTX 50)
    for device in devices:
        arguments = flags + (["--device", device] if device else [])
        where = f"{label}, {device or 'default'}"
        r = subprocess.run([str(opcheck)] + arguments, capture_output=True, text=True)
        if "native CUDA unavailable" in r.stderr and renamed is None:
            # On RTX 50 cards the driver gives 32-bit CUDA only to the
            # executable names of games it allows (docs/nvidia-32bit-physx.md):
            # run a copy named like one of them instead.
            renamed = tempfile.TemporaryDirectory()
            opcheck = Path(renamed.name) / "borderlands2.exe"
            shutil.copy2(original, opcheck)
            print(f"  native CUDA refused for pxvk-opcheck.exe; running a copy as {opcheck.name}")
            r = subprocess.run([str(opcheck)] + arguments, capture_output=True, text=True)
        if "native CUDA unavailable" in r.stderr:
            print(f"  {label}: skipped: no native CUDA driver")
            break
        # 0: all exact, 1: some variants differ (graded below); anything
        # else is a setup error (e.g. no such Vulkan device) or a crash.
        if r.returncode not in (0, 1) or not r.stdout:
            reason = r.stderr.strip() or f"exit code {r.returncode}"
            print(f"  {where}: pxvk-opcheck failed: {reason}")
            failures.append(f"opcheck {where}: {reason}")
            continue
        differing = [l for l in r.stdout.splitlines() if "mismatches" in l or "failed" in l]
        # The accepted differences in docs/accuracy.md: .rn division and
        # square roots are not correctly rounded in Vulkan; on NVIDIA,
        # instructions without .ftz flush denormals and the driver's
        # OpSRem is wrong for negative operands. On other hardware the
        # approximation units (rcp/rsqrt/sqrt/ex2/lg2 and div.full/div.approx
        # built on rcp) differ by a few ULP (lg2 by more near log2(1) = 0), and the native float atomic
        # of newer Intel iGPUs keeps a subnormal in memory.
        nvidia = "NVIDIA" in r.stdout.splitlines()[0]
        rounding = ("div.rn.f32", "rcp.rn.f32", "sqrt.rn.f32")
        allowed = rounding + (("add.f32", "mul.f32", "ex2.approx.f32", "lg2.approx.f32", "rem.s32") if nvidia else (
            "div.full", "div.approx", "rcp.approx", "rsqrt.approx", "sqrt.approx", "ex2.approx", "lg2.approx",
            "st.global.f32 [%r8+12], {a}; atom.global.add.f32",
            "st.global.f32 [%r8+12], {a}; red.global.add.f32"))
        # The driver for RTX 50 cards cannot compile 32-bit red.*.add.f32
        # for sm_90 and later (ptxas: "32-Bit ABI ... is not supported");
        # PhysX uses only the atom forms. Such a variant is not compared.
        def native_unsupported(line):
            return "native JIT failed" in line and "32-Bit ABI" in line and "red." in line
        unexpected = [l for l in differing
                      if not native_unsupported(l) and (not l.startswith(allowed) or "failed" in l)]
        print(f"  {where}: {len(differing)} differing variant(s), {len(unexpected)} unexpected")
        failures += [f"opcheck {where}: {l}" for l in unexpected]
    if renamed is not None:
        renamed.cleanup()


def run_cudatest(build, cudart, devices, failures):
    """Runs pxvk-cudatest with one CUDA runtime, natively and on pxvk."""
    program = build / "pxvk-cudatest.exe"
    runtime = build / "nvcuda.dll"

    def run(command, output, environment=None):
        """Returns the exit code, the driver's path and the output's other lines."""
        try:
            code = subprocess.run([str(c) for c in command] + [str(cudart), str(output)],
                                  env={**os.environ, **(environment or {})}, timeout=120).returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
        lines = output.read_text(errors="replace").splitlines() if output.exists() else []
        driver = next((l[8:] for l in lines if l.startswith("driver: ")), "")
        return code, driver, [l for l in lines if not l.startswith("driver: ")]

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        # Named like a game the driver allows 32-bit CUDA on RTX 50 cards.
        renamed = folder / "borderlands2.exe"
        shutil.copy2(program, renamed)
        code, _, native = run([renamed], folder / "native.txt")
        if code == 3:
            native = None
            print(f"  {cudart.name}: no native CUDA driver, checking only the expected results")
        elif code != 0:
            # The test itself is wrong, or this driver cannot run it.
            failures.append(f"cudatest {cudart.name}, native: exit code {code}")
            print(f"  {cudart.name}, native: failed (exit code {code})")
            native = None
        for index, device in enumerate(devices):
            log = folder / f"pxvk{index}.log"
            environment = {"PXVK_LOG": str(log), "PXVK_CACHE_DIR": "off"}
            if device:
                environment["PXVK_DEVICE"] = device
            code, driver, lines = run([build / "pxvk-launch.exe", program], folder / f"pxvk{index}.txt", environment)
            problems = [l for l in lines if l.startswith("FAIL ")]
            if code != 0 and not problems:
                problems.append(f"exit code {code} after: {lines[-1] if lines else 'nothing'}")
            if driver and not os.path.samefile(driver, runtime):
                problems.append(f"ran on {driver}")
            if native is not None and not problems and lines != native:
                first = next((i for i, (a, b) in enumerate(zip(native, lines)) if a != b), min(len(native), len(lines)))
                problems.append("differs from native: " + " / ".join(
                    side[first] if first < len(side) else "(end)" for side in (native, lines)))
            if log.exists():
                problems += [l for l in log.read_text(errors="replace").splitlines() if l.startswith("unsupported call")]
            where = f"{cudart.name}, {device or 'default'}"
            print(f"  {where}: " + ("ok" if not problems else f"{len(problems)} problem(s), first: {problems[0]}"))
            failures += [f"cudatest {where}: {l}" for l in problems]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build", default=str(ROOT / "build" / "x86"))
    parser.add_argument("--build64", default=str(ROOT / "build" / "x64"))
    parser.add_argument("--ptx", help="directory of extracted .ptx modules")
    parser.add_argument("--captures", nargs="*", default=[], help="capture directories (nvcuda-trace output)")
    parser.add_argument("--device", nargs="*", default=[""], help="Vulkan device name fragments to test")
    parser.add_argument("--no-opcheck", action="store_true")
    parser.add_argument("--cudart", nargs="*", help="cudart32_NN.dll and cudart64_NN.dll files to test nvcuda.dll with")
    parser.add_argument("--no-build", action="store_true")
    args = parser.parse_args()
    if not args.device:
        args.device = [""]  # a bare --device means the default device, not none
    build = Path(args.build)
    build64 = Path(args.build64)
    has_64_bit = (build64 / "build.ninja").exists()
    failures = []

    if not args.no_build:
        step("build")
        if not (build / "build.ninja").exists():
            subprocess.run(["cmake", "-S", str(ROOT), "-B", str(build), "-G", "Ninja",
                            "-DCMAKE_C_COMPILER=i686-w64-mingw32-gcc",
                            "-DCMAKE_CXX_COMPILER=i686-w64-mingw32-g++",
                            "-DCMAKE_BUILD_TYPE=Release"], check=True)
        if subprocess.run(["cmake", "--build", str(build)]).returncode != 0:
            print("build failed")
            return 1
        if has_64_bit:
            step("build (64-bit)")
            if subprocess.run(["cmake", "--build", str(build64)]).returncode != 0:
                print("64-bit build failed")
                return 1

    if args.ptx and not any(Path(args.ptx).glob("*.ptx")):
        step(f"compile corpus {args.ptx}")
        print(f"  no .ptx files in {args.ptx}. Extract them with tools/extract-physx-ptx.py (docs/testing.md).")
        failures.append(f"missing PTX corpus {args.ptx}")
    elif args.ptx:
        spirv_val = shutil.which("spirv-val")
        # Maximal reconvergence is what every desktop driver gets; the
        # memory-fence fallback is for devices without the extension.
        for mode, flags in (("maximal reconvergence", []),
                            ("fence fallback", ["--no-maximal-reconvergence"]),
                            ("no shaderInt64", ["--no-int64"])):
            step(f"compile corpus {args.ptx} ({mode})")
            with tempfile.TemporaryDirectory() as out:
                compiled = invalid = 0
                for module in sorted(Path(args.ptx).glob("*.ptx")):
                    target = Path(out) / module.stem
                    target.mkdir()
                    r = subprocess.run([str(build / "pxvk-ptxc.exe"), *flags, "-o", str(target), str(module)],
                                       capture_output=True, text=True)
                    fail_lines = [line for line in r.stdout.splitlines() if line.startswith("FAIL")]
                    for line in fail_lines:
                        failures.append(f"{module.name} ({mode}): {line}")
                        print(f"  {module.name}: {line}")
                    # pxvk-ptxc returns 1 when an entry failed (reported
                    # above); anything else non-zero, or 1 without a FAIL
                    # line, is a parse error or a crash.
                    if r.returncode not in (0, 1) or (r.returncode == 1 and not fail_lines):
                        reason = r.stderr.strip() or f"exit code {r.returncode}"
                        failures.append(f"{module.name} ({mode}): pxvk-ptxc failed: {reason}")
                        print(f"  {module.name}: pxvk-ptxc failed: {reason}")
                    for spv in target.glob("*.spv"):
                        compiled += 1
                        if spirv_val and subprocess.run([spirv_val, "--target-env", "vulkan1.1", str(spv)],
                                                        capture_output=True).returncode != 0:
                            invalid += 1
                            failures.append(f"{module.name}/{spv.name} ({mode}): spirv-val failed")
                print(f"  {compiled} kernels compiled, {invalid} failed validation"
                      + ("" if spirv_val else " (spirv-val not found)"))

    if not args.no_opcheck:
        step("instruction semantics vs native CUDA")
        run_opcheck(build / "pxvk-opcheck.exe", [], "32-bit", args.device, failures)
        if has_64_bit:
            for flags, label in (([], "64-bit"), (["--no-int64"], "64-bit without shaderInt64")):
                run_opcheck(build64 / "pxvk-opcheck.exe", flags, label, args.device, failures)
        else:
            print(f"  64-bit skipped: no build in {build64} (docs/development.md)")

    step("nvcuda.dll through the CUDA runtime")
    if args.cudart is not None:
        runtimes = [Path(c).resolve() for c in args.cudart]
    else:
        common = Path(os.environ.get("ProgramFiles(x86)", "")) / "NVIDIA Corporation" / "PhysX" / "Common"
        runtimes = sorted(common.glob("cudart??_*.dll"))
        if not runtimes:
            print(f"  skipped: no CUDA runtime in {common}")
    for cudart in runtimes:
        if not cudart.name.lower().startswith("cudart64"):
            run_cudatest(build, cudart, args.device, failures)
        elif has_64_bit:
            run_cudatest(build64, cudart, args.device, failures)
        else:
            print(f"  {cudart.name}: skipped: no build in {build64}")

    for capture in args.captures:
        for device in args.device:
            step(f"replay {capture} on {device or 'default device'}")
            command = [str(build / "pxvk-replay.exe")] + (["--device", device] if device else []) + [capture]
            r = subprocess.run(command, capture_output=True, text=True)
            lines = r.stdout.splitlines()
            if r.returncode == 2 or not lines:
                # Missing or empty capture folder, or no such device.
                for l in (r.stderr.strip() or "pxvk-replay produced no output").splitlines():
                    print("  " + l)
                failures.append(f"replay {capture} {device}: could not run")
                continue
            # A replay that stops early (crash, uncaught exception) has graded
            # only part of the captures: require its final summary line.
            if r.returncode not in (0, 1) or not lines[-1].endswith("captures failed"):
                print(f"  replay ended early (exit code {r.returncode}): {r.stderr.strip()}")
                failures.append(f"replay {capture} {device}: ended early (exit code {r.returncode})")
            graded = [l.split()[2] for l in lines if len(l.split()) > 2 and l.split()[2] in ("EXACT", "ok", "BAD", "FAIL")]
            print("  " + (lines[0] if lines else "no output"))
            print("  " + ", ".join(f"{g}={graded.count(g)}" for g in ("EXACT", "ok", "BAD", "FAIL")))
            nvidia = bool(lines) and "NVIDIA" in lines[0]
            wrong_int_total = 0
            racy = 0
            for l in lines:
                if " FAIL " in l:
                    failures.append(f"replay {capture} {device}: {l}")
                elif " BAD " in l and len(l.split()) > 1 and l.split()[1] in RACY_KERNELS:
                    racy += 1
                elif " BAD " in l:
                    # Exact semantics are expected on NVIDIA hardware. Elsewhere
                    # iterative solvers amplify approximation-unit differences
                    # into a few out-of-tolerance words; flag only gross errors.
                    fields = dict(f.split("=", 1) for f in l.split() if "=" in f)
                    changed = max(1, int(fields.get("changed", "1")))
                    wrong = int(fields.get("wrong", "0"))
                    # Integer-looking mismatches are tolerated with the rest:
                    # solver flags follow float tests that the approximation
                    # units can flip (docs/testing.md). Report their count.
                    wrong_int_total += int(fields.get("wrong_int", "0"))
                    if nvidia or wrong > changed * 0.005:
                        failures.append(f"replay {capture} {device}: {l}")
            if racy:
                print(f"  racy kernels and host memory copies (not graded): {racy} BAD")
            if wrong_int_total:
                print(f"  integer-looking wrong words: {wrong_int_total} (pxvk-replay --mismatches lists them)")

    step("result")
    for f in failures:
        print("  " + f)
    print("PASS" if not failures else f"FAIL ({len(failures)})")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
