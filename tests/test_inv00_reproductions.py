"""Unit tests verifying INV-00.02 rival reproductions and byte accounting."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sota" / "REPRODUCTIONS"))

import run_rivals_benchmark as rb  # noqa: E402


def test_packnet_zero_forgetting_and_capacity_exhaustion() -> None:
    report = rb.run_benchmark(n_tasks=20, hidden_dim=48, seed=42)
    by_name = {r["method"]: r for r in report["results"]}

    packnet = by_name["PackNet_Frozen_Subnetworks"]
    # PackNet must exhibit strictly ~0 forgetting on its own frozen masks
    assert packnet["max_forgetting_r2"] < 1e-4
    # PackNet free weight fraction must monotonically decrease toward saturation
    curve = packnet["free_weight_fraction_by_task"]
    assert curve[0] == 1.0
    assert curve[-1] < 0.05
    assert all(curve[i] >= curve[i + 1] for i in range(len(curve) - 1))


def test_redo_preserves_plasticity_but_forgets_past() -> None:
    report = rb.run_benchmark(n_tasks=20, hidden_dim=48, seed=42)
    by_name = {r["method"]: r for r in report["results"]}
    redo = by_name["ReDo_Dormant_Recycling"]
    # High immediate learning on late tasks, substantial forgetting of early tasks
    assert redo["late_tasks_15_19_immediate_r2"] > 0.70
    assert redo["mean_forgetting_r2"] > 0.50


def test_byte_accounting_consistent() -> None:
    report = rb.run_benchmark(n_tasks=10, hidden_dim=32, seed=7)
    for r in report["results"]:
        sb = r["storage_bytes"]
        assert sb["total_bytes"] == sb["weights_bytes"] + sb["masks_bytes"] + sb["library_bytes"]
        assert sb["total_bytes"] > 0
