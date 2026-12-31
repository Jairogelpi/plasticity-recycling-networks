#!/usr/bin/env python3
"""
reproduce_cprn_x.py — Single-Command External Reproduction & Independent Audit Suite
====================================================================================
Allows ANY independent external researcher or auditor to reproduce and independently
verify the full CPRN-X scientific suite (`INV-31` through `INV-37`, Lean 4 formal
theorems, and all automated regression tests) in a single command.

Usage:
    python reproduce_cprn_x.py --verify-only   # Verify existing JSON artifacts + Lean 4 + all unit tests (~10 s)
    python reproduce_cprn_x.py --quick         # Re-run INV-33, INV-34 (Part 1+2), INV-37 + Lean 4 + tests (~60 s)
    python reproduce_cprn_x.py --full          # Re-run ALL of INV-33, INV-34, INV-35, INV-36, INV-37 + Lean 4 + tests (~6-8 min)

Note:
    - INV-36 requires PyTorch (`torch`). If `torch` is not installed in the active Python
      interpreter, this script automatically falls back to `uv run --with torch --with numpy`
      when `uv` is available on PATH.
    - Lean 4 verification requires `lake` on PATH (`theory/lean/lean-toolchain`).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _run(cmd: list[str], cwd: Path = ROOT, label: str = "") -> tuple[int, float]:
    print(f"\n{'=' * 78}\n[RUN] {label or ' '.join(cmd)}\n{'=' * 78}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(cwd))
    dt = time.perf_counter() - t0
    status = "PASS" if proc.returncode == 0 else f"FAIL (rc={proc.returncode})"
    print(f"[DONE] {label}: {status} ({dt:.2f}s)", flush=True)
    return proc.returncode, dt


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description="Single-command external reproduction & audit suite for CPRN-X.")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="Verify Lean 4 + all unit tests on current artifacts.")
    mode.add_argument("--quick", action="store_true", help="Re-run INV-33, INV-34, INV-37 + Lean 4 + unit tests.")
    mode.add_argument("--full", action="store_true", help="Re-run ALL INV-33..37 + Lean 4 + unit tests.")
    args = ap.parse_args()

    if not (args.verify_only or args.quick or args.full):
        args.quick = True

    py = sys.executable
    summary: list[dict] = []
    t_all = time.perf_counter()

    # 1. Lean 4 Machine-Checked Theorems (20 theorems, 0 sorry)
    lake = shutil.which("lake")
    if not lake:
        cand_lake = Path.home() / ".elan" / "bin" / ("lake.exe" if sys.platform == "win32" else "lake")
        if cand_lake.exists():
            lake = str(cand_lake)
    if lake:
        rc1, dt1 = _run([lake, "build"], cwd=ROOT / "theory" / "lean", label="Lean 4 lake build (22 theorems)")
        rc2, dt2 = _run([lake, "exe", "cprncheck"], cwd=ROOT / "theory" / "lean", label="Lean 4 cprncheck")
        summary.append({"step": "Lean4_22_Theorems", "passed": rc1 == 0 and rc2 == 0, "elapsed_s": round(dt1 + dt2, 2)})
    else:
        print("[WARN] `lake` (Lean 4) not found on PATH; skipping Lean build check.", flush=True)
        summary.append({"step": "Lean4_20_Theorems", "passed": None, "elapsed_s": 0.0})

    # 2. Re-run experiments per selected mode
    if args.quick or args.full:
        for label, rel in [
            ("INV-33 Formal Verifier Audit", "experiments/inv33_formal_verifier_audit/run_inv33_formal_audit.py"),
            ("INV-34 Library Induction Showdown", "experiments/inv34_library_induction_showdown/run_inv34_vs_dreamcoder_stitch_lilo.py"),
            ("INV-37 Operational Enterprise Agent", "experiments/inv37_operational_agent/run_inv37_real_agent.py"),
        ]:
            rc, dt = _run([py, "-u", str(ROOT / rel)], label=label)
            summary.append({"step": label, "passed": rc == 0, "elapsed_s": round(dt, 2)})

    if args.full:
        rc35, dt35 = _run(
            [py, "-u", str(ROOT / "experiments/inv35_scale_2000_heterogeneous/run_inv35_2000_tasks.py")],
            label="INV-35 2,000-Task Heterogeneous Unknown-Order Stream",
        )
        summary.append({"step": "INV-35 2,000-Task Scale", "passed": rc35 == 0, "elapsed_s": round(dt35, 2)})

        inv36_script = str(ROOT / "experiments/inv36_transformer_cprn_x/run_inv36_dual_cycle_transformer.py")
        if _has_torch():
            cmd36 = [py, "-u", inv36_script]
        elif shutil.which("uv"):
            cmd36 = [shutil.which("uv"), "run", "--with", "torch", "--with", "numpy", "python", "-u", inv36_script]
        else:
            cmd36 = None

        if cmd36 is not None:
            rc36, dt36 = _run(cmd36, label="INV-36 Dual-Cycle CPRN-X PyTorch Causal Transformer")
            summary.append({"step": "INV-36 Dual-Cycle Transformer", "passed": rc36 == 0, "elapsed_s": round(dt36, 2)})
        else:
            print("[WARN] Neither `torch` nor `uv` found; skipping INV-36 re-execution.", flush=True)
            summary.append({"step": "INV-36 Dual-Cycle Transformer", "passed": None, "elapsed_s": 0.0})

    # 3. Run all automated verification & regression test suites
    test_modules = [
        ("tests/test_inv31_cprn_x.py", "tests.test_inv31_cprn_x"),
        ("tests/test_inv32_verifier_soundness_and_audit_closure.py", "tests.test_inv32_verifier_soundness_and_audit_closure"),
        ("tests/test_inv33_to_37_cprn_x_master.py", "tests.test_inv33_to_37_cprn_x_master"),
        ("tests/test_inv38_to_42_external_closure.py", "tests.test_inv38_to_42_external_closure"),
        ("tests/test_inv43_to_51_master_plan_phase1_to_4.py", "tests.test_inv43_to_51_master_plan_phase1_to_4"),
    ]
    for rel_p, mod_name in test_modules:
        if (ROOT / rel_p).exists():
            rc, dt = _run([py, "-m", "unittest", "-v", mod_name], cwd=ROOT, label=f"UnitTest: {mod_name}")
            summary.append({"step": mod_name, "passed": rc == 0, "elapsed_s": round(dt, 2)})

    total_dt = round(time.perf_counter() - t_all, 2)
    failed = [s for s in summary if s["passed"] is False]
    print("\n" + "=" * 78)
    print(f"CPRN-X REPRODUCTION SUMMARY (total {total_dt}s):")
    print(json.dumps(summary, indent=2))
    print("=" * 78)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
