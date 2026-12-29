"""
Fase III & Fase IV Integration Tests (INV-09 through INV-19):
Verifies consolidation-oriented ablation, adversarial corner safety vs unverified
distillation, OOD domain guard, and Soft-WSN rival byte accounting.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.run_fase3_ablation import eval_variant  # noqa: E402
from experiments.run_fase4_sota_benchmark import (  # noqa: E402
    make_compositional_stream,
    run_adversarial_suite_inv18,
    run_cprn_eval,
    run_soft_wsn,
)
from sota.REPRODUCTIONS.run_rivals_benchmark import make_benchmark  # noqa: E402


def test_fase3_no_recycle_exhausts_at_n_slots_while_full_recycles() -> None:
    _, datasets, _ = make_benchmark(n_tasks=8, input_dim=12, n_train=240, n_test=100, seed=7)
    full = eval_variant("full", datasets, reg_enabled=True, recycling_enabled=True, seed=7)
    no_rec = eval_variant("no_rec", datasets, reg_enabled=True, recycling_enabled=False, seed=7)

    assert no_rec["capacity_exhausted"] == 4
    assert no_rec["tasks_solved_final_r2_ge_080"] <= 4
    assert full["capacity_exhausted"] == 0
    assert full["tasks_solved_final_r2_ge_080"] >= 7
    assert full["max_forgetting_after_full_core_wipe"] < 1e-8


def test_inv18_adversarial_certified_vs_unverified_and_ood_guard() -> None:
    adv = run_adversarial_suite_inv18(seed=99)
    assert adv["certified_status"] == "ACCEPTED"
    assert adv["certified_respects_eps_010"] is True
    assert adv["unverified_status_under_verifier"] == "REJECTED"
    assert adv["unverified_violates_eps_010"] is True
    assert adv["ood_input_correctly_blocked"] is True


def test_fase4_mini_stream_cprn_vs_soft_wsn_bytes_and_composition() -> None:
    datasets, is_comp = make_compositional_stream(n_tasks=15, seed=123)
    wsn = run_soft_wsn(datasets, hidden_dim=64, topk_frac=0.35, seed=123)
    cprn = run_cprn_eval(datasets, is_comp, seed=123, use_z3_every=5)

    assert cprn["tasks_solved_final"] >= 14
    assert cprn["mean_forgetting_r2"] < 1e-5
    assert cprn["modes"]["composed"] >= 2
    assert cprn["total_bytes"] < wsn["total_bytes"]
    assert cprn["consolidated_flops_speedup_vs_dense64"] > 3.0
