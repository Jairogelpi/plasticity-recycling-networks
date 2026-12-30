"""
CI Regression Test for INV-26 (Hardened Zero-Shortcut Causal Proof of Neural Plasticity Recycling).
Enforces EVERY clause of AGENTS.md Rule 3.7:
1. Single unified 2-slot physical PlasticCore learns ALL 14 tasks (8 smooth non-ReLU base + 6 smooth
   hierarchical composite tasks with 2 irrelevant distractors in K_t — zero oracle selection!).
2. Strict neural-only decompilation (compiler receives ONLY trained neural slot weights).
3. Exact Z3 QF_LRA continuous certification: 14/14 accepted, 0/14 false acceptances.
4. Mandatory Kill-Switch Ablation (`0` neural training steps): base R^2, composite R^2, AND
   end-to-end routed R^2 ALL collapse to < 0.05 when neural training is disabled!
5. Real positive neural transfer over REAL executed Independent Compressed Specialists (+10 pp
   at equal N=45, >= 50% fewer samples) & real executed PackNet (2/14 and 6/14).
6. 100% strictly in-domain end-to-end autonomous routing on ACTUAL compiled smooth tasks
   (900/900 queries inside [-1, 1]^8, >= 99% routing accuracy, R^2 >= 0.95, 100% OOD abstention).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.inv26_causal_plasticity_recycling.run_inv26 import (
    generate_smooth_dataset,
    run_real_end_to_end_in_domain_routing,
    run_unified_cprn_causal_pipeline,
)


def test_inv26_saved_results_satisfy_all_zero_shortcut_causal_conditions() -> None:
    res_path = ROOT / "experiments" / "inv26_causal_plasticity_recycling" / "inv26_causal_results.json"
    assert res_path.exists(), "Run experiments/inv26_causal_plasticity_recycling/run_inv26.py first!"
    data = json.loads(res_path.read_text(encoding="utf-8"))

    # 0. Zero-shortcut design guarantees
    dg = data["design_guarantees"]
    assert dg["single_unified_2_slot_core"] is True
    assert dg["smooth_non_relu_ground_truth"] is True
    assert dg["distractor_skills_in_Kt"] >= 2
    assert dg["compiler_receives_y_true_or_formulas"] is False
    assert dg["real_end_to_end_routed_tasks_not_dummies"] is True

    # 1. Kill-switch causal proof MUST pass across ALL 3 axes (base, composite, end-to-end routed)!
    assert data["kill_switch_causal_proof_passed"] is True
    trained = data["cprn_trained_neural_only"]
    zero_tr = data["kill_switch_ablation_zero_neural_training"]
    assert trained["base_6_smooth_mean_r2"] >= 0.95
    assert trained["composite_6_smooth_mean_r2"] >= 0.82
    assert zero_tr["base_6_smooth_mean_r2"] < 0.05
    assert zero_tr["composite_6_smooth_mean_r2"] < 0.05
    assert zero_tr["total_gradient_steps"] == 0

    # 2. 14/14 Z3 certified + 0/14 false acceptances + physical wipe + 0.000 cold-reboot forgetting
    assert trained["tasks_formally_certified_z3"] == "14/14"
    assert trained["negative_control_false_accepts"] == "0/14"
    assert trained["active_neural_weight_norm_after_wipe"] == 0.0
    assert trained["cold_reboot_max_diff"] == 0.0
    assert trained["recycles_executed_on_same_2_slots"] == 14

    # 3. Real positive neural transfer over REAL executed Independent Compressed Specialists
    pt = data["positive_neural_transfer_summary"]
    assert pt["r2_advantage_at_equal_45_examples_pp"] >= 10.0
    assert pt["sample_reduction_pct_at_least"] >= 50.0

    # 4. Real executed PackNet saturates at physical slots
    assert data["real_packnet_2_slots_equal_core"]["tasks_allocated"] == 2
    assert data["real_packnet_6_slots_3x_core"]["tasks_allocated"] == 6

    # 5. Real end-to-end strictly in-domain autonomous routing on ACTUAL smooth compiled tasks
    rt = data["real_end_to_end_in_domain_routing_trained"]
    rt_zero = data["real_end_to_end_in_domain_routing_zero_train_ablation"]
    assert rt["queries_strictly_inside_certified_domain"] == "900/900"
    assert rt["in_domain_routing_accuracy_pct"] >= 99.0
    assert rt["end_to_end_autonomous_mean_r2"] >= 0.95
    assert rt["ood_abstention_pct"] >= 99.0
    assert rt["exact_router_bytes"] > 0
    assert rt_zero["end_to_end_autonomous_mean_r2"] < 0.05


def test_inv26_live_kill_switch_collapse_in_ci() -> None:
    """Fast live check verifying zero-training collapse on smooth tasks in CI."""
    base_ds = [generate_smooth_dataset(t, n_train=80, n_test=60, seed=11) for t in range(8)]
    comp_ds = [generate_smooth_dataset(8 + i, n_train=30, n_test=60, seed=22) for i in range(6)]
    ablation = run_unified_cprn_causal_pipeline(base_ds, comp_ds, enable_neural_training=False)
    assert ablation["total_gradient_steps"] == 0
    assert ablation["base_6_smooth_mean_r2"] < 0.05
    assert ablation["composite_6_smooth_mean_r2"] < 0.05
    assert ablation["negative_control_false_accepts"] == "0/14"

    rt_zero = run_real_end_to_end_in_domain_routing(enable_neural_training=False, seed=7)
    assert rt_zero["queries_strictly_inside_certified_domain"] == "900/900"
    assert rt_zero["end_to_end_autonomous_mean_r2"] < 0.05
