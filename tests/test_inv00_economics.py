"""Unit tests for INV-00.04 Amdahl & total-cost utility model."""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research" / "INV-00"))

import amdahl_cost_model as m  # noqa: E402


def test_amdahl_known_point() -> None:
    # 80% consolidable at 10x -> 1 / (0.2 + 0.08) = 3.5714...
    s = m.ideal_amdahl_speedup(0.80, 10.0)
    assert math.isclose(s, 1.0 / 0.28, rel_tol=1e-9)


def test_router_overhead_reduces_speedup() -> None:
    ideal = m.ideal_amdahl_speedup(0.80, 10.0)
    real = 1.0 / m.realistic_cprn_cost_per_call(0.80, 10.0, 0.05)
    assert real < ideal
    assert math.isclose(real, 1.0 / 0.33, rel_tol=1e-9)


def test_unbeatable_rival_returns_none_breakeven() -> None:
    # Rival is already 5x faster (cost 0.20), CPRN at f=0.4, Sc=10, r=0.05 has cost 0.69 -> impossible
    sc = m.Scenario(
        name="Impossible",
        domain="Test",
        consolidable_fraction_f=0.40,
        consolidated_speedup_Sc=10.0,
        routing_overhead_r=0.05,
        rival_existing_speedup=5.0,
        consolidation_cost_in_calls=1000.0,
        typical_horizon_calls=1_000_000.0,
        notes="Negative control",
    )
    res = m.evaluate_scenario(sc)
    assert res.breakeven_calls_vs_rival is None
    assert res.verdict.startswith("NO_VIABLE_COMPUTE")


def test_min_f_to_tie_exact_boundary() -> None:
    f_star = m.min_consolidable_fraction_to_tie(sc=10.0, r_route=0.03, rival_speedup=2.0)
    assert f_star is not None
    cost_at_f_star = m.realistic_cprn_cost_per_call(f_star, 10.0, 0.03)
    assert math.isclose(cost_at_f_star, 0.5, rel_tol=1e-9)


def test_default_scenarios_run_cleanly() -> None:
    report = m.run_all()
    assert len(report["scenarios"]) == 6
    # Frontier LLM conservative scenario must honestly flag non-viability on pure compute
    assert report["scenarios"][0]["breakeven_calls_vs_rival"] is None
