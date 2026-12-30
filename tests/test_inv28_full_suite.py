"""
INV-28 & INV-28b Full Suite Verification Tests
==============================================
Verifies the complete adversarial refutation artifacts:
1. `inv28_adversarial_results.json`: 4 regimes, 8/16/32/64 KiB up to 4,096 tasks, all 12 executed methods,
   0 false acceptances, 0 Kill-Switch solved, clean OS subprocess cold reboot (0.0 diff & 0.0 forgetting),
   and Odoo cross-company transfer + Kill-Switch collapse.
2. `inv28b_depth_scaling_results.json`: compositional depth scaling law D in {1, 2, 4, 8, 16, 32},
   fair equal-budget `Equal_Budget_Frozen_NoRec` control, 0 false acceptances, and `D=4` frontier win.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INV28_JSON = ROOT / "experiments" / "inv28_adversarial_refutation" / "inv28_adversarial_results.json"
INV28B_JSON = ROOT / "experiments" / "inv28_adversarial_refutation" / "inv28b_depth_scaling_results.json"


def test_inv28_adversarial_refutation_results_integrity() -> None:
    assert INV28_JSON.exists(), f"Missing {INV28_JSON}"
    d = json.loads(INV28_JSON.read_text(encoding="utf-8"))

    # 1. Regime B across all 4 budgets (8, 16, 32, 64 KiB up to 4,096 tasks)
    reg_b = d["regime_B_recursive_nonlinear_depth4_budgets"]
    for k in ("8KiB", "16KiB", "32KiB", "64KiB"):
        row = reg_b[k]
        cprn = row["CPRN_INV28"]
        assert cprn["neg_false_accepts"].startswith("0/"), f"False accept in {k}: {cprn['neg_false_accepts']}"
        assert cprn["domain_inclusion_rejects"] == 0
        assert cprn["wipe_norm"] == 0.0
        assert row["kill_switch_zero_train_solved"] == 0
        # Beats Certified_INT8_Sparse_Ridge and MoCL_Modular consistently across all 4 budgets
        assert cprn["solved"] >= 1.8 * row["rivals_solved"]["Certified_INT8_Sparse_Ridge"]
        assert cprn["solved"] >= 1.7 * row["rivals_solved"]["MoCL_Modular"]
        assert cprn["solved"] > row["rivals_solved"]["INT8_Plus_Ridge"]

    # 2. Clean OS Subprocess Cold Reboot + Continued Post-Reboot Learning
    sub = d["regime_D_progressive_accel_and_clean_subprocess"]["clean_os_subprocess_reboot_and_post_learning"]
    assert sub["clean_os_subprocess_verified"] is True
    assert sub["active_weight_norm_on_load"] == 0.0
    assert sub["active_weight_norm_after_post_reboot_learning"] == 0.0
    assert sub["cold_reboot_max_diff"] == 0.0
    assert sub["post_reboot_forgetting_max_diff"] == 0.0
    assert sub["post_reboot_10_new_tasks_mean_r2"] >= 0.85

    # 3. Odoo Cross-Company Neural-Only Transfer + Kill-Switch collapse
    odoo = d["regime_D_odoo_cross_company_transfer"]
    assert odoo["company_A_to_B_trained"]["neg_false_accepts"].startswith("0/")
    assert odoo["company_A_to_B_trained"]["transfer_advantage_pp"] > 0.0
    assert odoo["kill_switch_zero_train"]["comp_b_cprn_transfer_mean_r2"] < 0.0


def test_inv28b_depth_scaling_and_fair_norec_integrity() -> None:
    assert INV28B_JSON.exists(), f"Missing {INV28B_JSON}"
    d = json.loads(INV28B_JSON.read_text(encoding="utf-8"))
    ds = d["depth_scaling"]
    for dk in ("D=1", "D=2", "D=4", "D=8", "D=16", "D=32"):
        row = ds[dk]
        cprn = row["CPRN_INV28"]
        assert cprn["neg_false_accepts"].startswith("0/")
        assert cprn["domain_inclusion_rejects"] == 0
        assert row["KillSwitch_ZeroTrain_solved"] == 0
        # Beats fair equal-budget frozen No-Recycling control at EVERY depth
        assert cprn["solved_total"] > row["Equal_Budget_Frozen_NoRec"]["solved_total"]

    # At D=4 sweet spot, CPRN solves frontier tasks while ALL flat/shallow rivals hit 0/60
    d4 = ds["D=4"]
    assert d4["CPRN_INV28"]["solved_frontier_at_D"] >= 20
    assert d4["INT8_Plus_Ridge"]["solved_frontier_at_D"] == 0
    assert d4["MoCL_Modular"]["solved_frontier_at_D"] == 0
    assert d4["Equal_Budget_Frozen_NoRec"]["solved_frontier_at_D"] == 0
