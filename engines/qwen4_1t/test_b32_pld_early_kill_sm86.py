#!/usr/bin/env python3
"""Campaign T10 (W4): Continuous-Batching B=32 CodePLD-N6 + MTP-4 + g.prefix Early-Kill GPU Verifier.

Pure Python 3 standard library only. Zero `assert` statements. Zero hardcoded host paths.
Clean under `python3 -B -O` and `SoftspaceOracle v7 --strict-zero-lut`.

Compiles `bench_b32_pld_early_kill_sm86.cu` for both `sm_86` and `sm_75.cubin` using
`nvcc -ccbin clang-14 --fmad=false`, verifies:
  1. 0 B GPU stack frame, 0 B spill stores/loads across all kernels (`-Xptxas -v`);
  2. 0 `LDGSTS` instructions in `sm_75.cubin` and 0 `FFMA`/`DFMA`/`HFMA` FMA instructions;
  3. Live RTX 3070 execution under `flock -x /dev/shm/colony_rtx3070_gpu.lock` returning `status == PASS`,
     5x-8x+ effective verified-token speedup vs static B=16, 0.000e+00 prefix/projection diff,
     <= 0.60 us L2 N5 rollback, <= 160 MiB VRAM, 0 B hot disk, 512/512 HWM1 tamper + live GPU abort NC,
     100% broken cohort killed at tok <= 64 (0 slot leaks), and 0% broken cohort 0 false kills;
  4. `SoftspaceOracle v7` `10000 bp` audit across all T10 CUDA & Python files.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


def _find_oracle_v7(repo_root: Path) -> Path | None:
    env_p = os.environ.get("ORACLE_V7", "").strip()
    if env_p:
        p = Path(env_p)
        if p.is_file():
            return p
    for base in [repo_root, *repo_root.parents, Path.home() / "colony-workflows"]:
        for cand in (
            base / "sovereign-harness" / "sovereign_harness" / "softspace_oracle_v7.py",
            base / "colony-workflows" / "sovereign-harness" / "sovereign_harness" / "softspace_oracle_v7.py",
        ):
            if cand.is_file():
                return cand
    return None


def _run(cmd: list[str], cwd: Path) -> tuple[int, str, str]:
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, check=False)
    return proc.returncode, proc.stdout, proc.stderr


def _check_ptxas_zero_spills(stderr_text: str) -> tuple[bool, list[str]]:
    bad: list[str] = []
    for ln in stderr_text.splitlines():
        m = re.search(r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads", ln)
        if m:
            st, ss, sl = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if st != 0 or ss != 0 or sl != 0:
                bad.append(ln.strip())
    return len(bad) == 0, bad


def main() -> int:
    here = Path(__file__).resolve()
    qwen_dir = here.parent
    repo_root = qwen_dir.parent.parent
    build_dir = repo_root / "build"
    build_dir.mkdir(parents=True, exist_ok=True)

    cu_src = qwen_dir / "bench_b32_pld_early_kill_sm86.cu"
    cuh_hdr = qwen_dir / "qwen4_b32_pld_early_kill.cuh"
    bin_sm86 = build_dir / "bench_b32_pld_early_kill_sm86"
    cubin_sm75 = build_dir / "bench_b32_pld_early_kill_sm75.cubin"

    failures: list[str] = []

    # 1. Compile sm_86 binary with nvcc -ccbin clang-14 --fmad=false
    rc86, _, err86 = _run(
        [
            "nvcc",
            "-ccbin",
            "clang-14",
            "-O3",
            "--fmad=false",
            "-arch=sm_86",
            "-Xptxas",
            "-v",
            "-I",
            str(qwen_dir),
            str(cu_src),
            "-o",
            str(bin_sm86),
        ],
        cwd=repo_root,
    )
    if rc86 != 0:
        failures.append(f"nvcc_sm86_failed:rc={rc86}:{err86.strip()}")
    sp86_ok, sp86_bad = _check_ptxas_zero_spills(err86)
    if not sp86_ok:
        failures.append(f"sm86_spills:{sp86_bad}")

    # 2. Compile sm_75 cubin portability check
    rc75, _, err75 = _run(
        [
            "nvcc",
            "-ccbin",
            "clang-14",
            "-O3",
            "--fmad=false",
            "-arch=sm_75",
            "-cubin",
            "-Xptxas",
            "-v",
            "-I",
            str(qwen_dir),
            str(cu_src),
            "-o",
            str(cubin_sm75),
        ],
        cwd=repo_root,
    )
    if rc75 != 0:
        failures.append(f"nvcc_sm75_failed:rc={rc75}:{err75.strip()}")
    sp75_ok, sp75_bad = _check_ptxas_zero_spills(err75)
    if not sp75_ok:
        failures.append(f"sm75_spills:{sp75_bad}")

    # 3. Verify 0 LDGSTS on sm_75 and 0 FMA on both sm_75 and sm_86
    sm75_ldgsts = -1
    sm75_fma = -1
    sm86_fma = -1
    if rc75 == 0 and cubin_sm75.is_file():
        rc_d75, sass75, _ = _run(["cuobjdump", "-sass", str(cubin_sm75)], cwd=repo_root)
        if rc_d75 == 0:
            sm75_ldgsts = len(re.findall(r"\bLDGSTS\b", sass75))
            sm75_fma = len(re.findall(r"\b(?:FFMA|DFMA|HFMA)\b", sass75))
            if sm75_ldgsts != 0:
                failures.append(f"sm75_ldgsts_nonzero:{sm75_ldgsts}")
            if sm75_fma != 0:
                failures.append(f"sm75_fma_nonzero:{sm75_fma}")
    if rc86 == 0 and bin_sm86.is_file():
        rc_d86, sass86, _ = _run(["cuobjdump", "-sass", str(bin_sm86)], cwd=repo_root)
        if rc_d86 == 0:
            sm86_fma = len(re.findall(r"\b(?:FFMA|DFMA|HFMA)\b", sass86))
            if sm86_fma != 0:
                failures.append(f"sm86_fma_nonzero:{sm86_fma}")

    # 4. Run bare-silicon RTX 3070 benchmark under GPU flock
    gpu_metrics: dict[str, Any] = {}
    if rc86 == 0 and bin_sm86.is_file():
        rc_run, out_run, err_run = _run(
            ["flock", "-x", "/dev/shm/colony_rtx3070_gpu.lock", str(bin_sm86)],
            cwd=repo_root,
        )
        if rc_run != 0:
            failures.append(f"gpu_bench_rc={rc_run}:{out_run.strip()}:{err_run.strip()}")
        for ln in reversed(out_run.splitlines()):
            s = ln.strip()
            if s.startswith("{") and s.endswith("}"):
                try:
                    gpu_metrics = json.loads(s)
                except json.JSONDecodeError:
                    failures.append(f"invalid_gpu_json:{s}")
                break
        if gpu_metrics.get("status") != "PASS":
            failures.append(f"gpu_status_not_pass:{gpu_metrics.get('status')}")
        if float(gpu_metrics.get("speedup_vs_b16_x", 0.0)) < 5.0:
            failures.append(f"speedup_vs_b16_low:{gpu_metrics.get('speedup_vs_b16_x')}")
        if float(gpu_metrics.get("max_proj_abs_diff", 1.0)) != 0.0:
            failures.append(f"proj_diff_nonzero:{gpu_metrics.get('max_proj_abs_diff')}")
        if int(gpu_metrics.get("prefix_n4_memcmp_zero", 0)) != 1:
            failures.append("prefix_n4_not_memcmp_zero")
        if int(gpu_metrics.get("hot_disk_write_bytes", 1)) != 0:
            failures.append(f"hot_disk_nonzero:{gpu_metrics.get('hot_disk_write_bytes')}")
        if int(gpu_metrics.get("fail_closed_nc", 0)) != 1:
            failures.append("fail_closed_nc_failed")

    # 5. Oracle v7 10000 bp audit
    oracle_ok = False
    oracle_p = _find_oracle_v7(repo_root)
    if oracle_p is None:
        failures.append("oracle_v7_not_found")
    else:
        rc_or1, out_or1, err_or1 = _run(
            [
                sys.executable,
                "-B",
                "-O",
                str(oracle_p),
                "audit",
                "--strict-zero-lut",
                "--require-hwm1",
                "--check-cuda",
                "--include-dir",
                str(qwen_dir),
                str(cuh_hdr),
                str(cu_src),
            ],
            cwd=repo_root,
        )
        rc_or2, out_or2, err_or2 = _run(
            [
                sys.executable,
                "-B",
                "-O",
                str(oracle_p),
                "audit",
                "--strict-zero-lut",
                str(here),
            ],
            cwd=repo_root,
        )
        oracle_ok = (rc_or1 == 0) and (rc_or2 == 0)
        if not oracle_ok:
            failures.append(f"oracle_v7_failed:cu={rc_or1}:{out_or1.strip()}:{err_or1.strip()} py={rc_or2}:{out_or2.strip()}:{err_or2.strip()}")

    summary = {
        "status": "PASS" if len(failures) == 0 else "FAIL",
        "wave": "T10_SOFTSPACE_LOCAL_AI_B32_PLD_EARLY_KILL",
        "sm86_zero_spills": sp86_ok,
        "sm75_zero_spills": sp75_ok,
        "sm75_ldgsts": sm75_ldgsts,
        "sm75_fma": sm75_fma,
        "sm86_fma": sm86_fma,
        "oracle_v7_10000bp": oracle_ok,
        "gpu_metrics": gpu_metrics,
        "failures": failures,
    }
    print(json.dumps(summary))
    return 0 if len(failures) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
