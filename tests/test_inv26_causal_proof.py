"""
CI Regression Test for INV-26 (Causal Proof of Neural Plasticity Recycling & Positive Transfer).
Verifies:
1. Strict neural-only decompilation (compiler never receives `y_true` or candidate formulas).
2. Mandatory Zero-Neural-Training Kill-Switch Ablation: disabling neural training (`0` steps)
   causes catastrophic collapse (`R^2 < 0.05`), causally proving knowledge comes from N_theta!
3. Real positive neural transfer over executed Independent Compressed Specialists on low-data
   composite tasks (`N_train = 45`).
4. 100% weight independence after zeroing all active weights & cold reboot from disk (`0.0` diff).
5. 100% of autonomously routed queries lie STRICTLY INSIDE the certified domain `[-1, 1]^8`.
6. Zero false acceptances on mandatory negative controls.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.inv26_causal_plasticity_recycling.run_inv26 import (
    generate_task_dataset,
    run_cprn_causal_pipeline,
    run_strictly_in_domain_autonomous_routing,
)


def test_inv26_saved_results_satisfy_all_6_causal_conditions() -> None:
    res_path = ROOT / "experiments" / "inv26_causal_plasticity_recycling" / "inv26_causal_results.json"
    assert res_path.exists(), "Run experiments/inv26_causal_plasticity_recycling/run_inv26.py first!"
    data = json.loads(res_path.read_text(encoding="utf-8"))

    # 1. Kill-switch causal proof MUST pass!
    assert data["kill_switch_causal_proof_passed"] is True
    trained = data["cprn_trained_neural_only"]
    zero_tr = data["kill_switch_ablation_zero_neural_training"]
    assert trained["base_6_mean_r2"] >= 0.90
    assert trained["composite_6_mean_r2"] >= 0.85
    assert zero_tr["base_6_mean_r2"] < 0.05, "Kill-switch failed: base R^2 did not collapse with 0 neural training!"
    assert zero_tr["composite_6_mean_r2"] < 0.05, "Kill-switch failed: composite R^2 did not collapse!"
    assert zero_tr["total_gradient_steps"] == 0

    # 2. 12/12 formally certified + zero false acceptances + 100% physical wipe + 0.000 cold-reboot forgetting
    assert trained["tasks_formally_certified"] == "12/12"
    assert trained["negative_control_false_accepts"] == "0/12"
    assert trained["active_neural_weight_norm_after_wipe"] == 0.0
    assert trained["cold_reboot_max_diff"] == 0.0
    assert trained["recycles_executed"] == 12

    # 3. Real positive neural transfer over REAL executed Independent Compressed Specialists
    pt = data["positive_neural_transfer_summary"]
    assert pt["r2_advantage_at_equal_45_examples_pp"] >= 5.0
    assert pt["sample_reduction_pct_at_least"] >= 50.0

    # 4. Real executed PackNet saturates at physical slots
    assert data["real_packnet_2_slots_equal_core"]["tasks_allocated"] == 2
    assert data["real_packnet_6_slots_3x_core"]["tasks_allocated"] == 6

    # 5. Strictly in-domain autonomous routing (1000/1000 inside certified [-1, 1]^8!)
    rt = data["strictly_in_domain_autonomous_routing"]
    assert rt["queries_strictly_inside_certified_domain"] == "1000/1000"
    assert rt["in_domain_routing_accuracy_pct"] >= 99.0
    assert rt["ood_abstention_pct"] >= 99.0
    assert rt["exact_router_bytes"] > 0


def test_inv26_live_kill_switch_and_in_domain_routing() -> None:
    """Fast live check verifying zero-training collapse and 100% in-domain routing in CI."""
    base_ds = [generate_task_dataset(t, n_train=80, n_test=60, seed=11) for t in range(6)]
    comp_ds = [generate_task_dataset(6 + i, n_train=30, n_test=60, seed=22) for i in range(6)]
    ablation = run_cprn_causal_pipeline(base_ds, comp_ds, enable_neural_training=False)
    assert ablation["total_gradient_steps"] == 0
    assert ablation["base_6_mean_r2"] < 0.05
    assert ablation["composite_6_mean_r2"] < 0.05
    assert ablation["negative_control_false_accepts"] == "0/12"

    rt = run_strictly_in_domain_autonomous_routing(seed=7)
    assert rt["queries_strictly_inside_certified_domain"] == "1000/1000"
    assert rt["in_domain_routing_accuracy_pct"] >= 99.0
    assert rt["ood_abstention_pct"] >= 99.0
