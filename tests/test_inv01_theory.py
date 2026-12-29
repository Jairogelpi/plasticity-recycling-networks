"""Unit tests for INV-01 machine-checked theorems and counterexamples (SymPy + Z3)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "theory" / "proofs"))

import verify_inv01_theorems as v  # noqa: E402


def test_all_inv01_theorems_and_counterexamples() -> None:
    report = v.run_all_proofs()
    assert report["all_verified"] is True
    assert len(report["proofs"]) == 6
    statuses = {p["theorem"]: p["status"] for p in report["proofs"]}
    assert statuses["Theorem 1 (Consolidation Dividend)"] == "PROVED_SYMBOLICALLY"
    assert statuses["Theorem 2 (Incompressible Counterexample)"] == "COUNTEREXAMPLE_VERIFIED_Z3"
    assert statuses["Theorem 3 (Exact Slot-Isolated Causal Non-Interference)"] == "PROVED_UNSAT_Z3"
    assert statuses["Theorem 4 (Siamese Weak-Coupling Bound)"] == "PROVED_UNSAT_Z3"
    assert statuses["Proposition 5 (Dense Superposition Failure Counterexample)"] == "COUNTEREXAMPLE_VERIFIED_Z3"
    assert statuses["Theorem 6 (Plasticity Conservation vs PackNet Decay)"] == "PROVED_SYMBOLICALLY"
