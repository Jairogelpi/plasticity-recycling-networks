"""
CI Tests for INV-27 (Bitmask Binary Codec + 16 KB Saturation Showdown + v7 124M Causal GPU).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from architecture.compiler.bitmask_binary_codec import (
    compile_and_certify_slot_adaptive_binary,
    compile_slot_to_bitmask_binary,
    deserialize_bitmask_binary,
    execute_bitmask_binary,
    verify_binary_artifact_independent,
)
from architecture.plastic_core.core import ConsolidationRegConfig, PlasticCore


def test_bitmask_binary_codec_soundness_linear_folding_and_zero_false_accepts() -> None:
    """
    Verifies:
    1. Exact neural-only binary compilation with residual skip (`use_skip=True`) & dead-channel pruning.
    2. Deserialized raw binary artifact matches `execute_bitmask_binary` identically (0.0 diff).
    3. Independent continuous-domain verifier proves `sup |f_slot(x) - p_binary(x)| <= eps`
       AND rejects corrupted binary negative controls (0 false acceptances!).
    """
    rng = np.random.default_rng(123)
    x_tr = rng.uniform(-1.0, 1.0, size=(200, 16)).astype(np.float32)
    x_tr[:, 8:] = 0.0  # Channels 8..15 always zero -> pruned by dead-channel mask!
    y_tr = (1.1 * x_tr[:, 0:1] - 0.8 * x_tr[:, 2:3] + 0.5 * np.maximum(0.0, x_tr[:, 1:2] - 0.2)).astype(np.float32)

    core = PlasticCore(in_dim=16, hidden_dim_per_slot=8, n_slots=1, seed=7, use_skip=True)
    slot = core.allocate_slot(task_id=0)
    assert slot is not None
    reg = ConsolidationRegConfig(enabled=True, lambda_exec_group_l1=2e-2, lambda_desc_weight_l1=8e-3, lambda_cons_smooth=1e-3)
    core.train_slot(slot, x_tr, y_tr, epochs=220, lr=0.025, reg=reg)

    art, cert, neg_ok = compile_and_certify_slot_adaptive_binary(
        core, slot, task_id=0, domain_low=-1.0, domain_high=1.0, eps_cert=0.20, active_channel_mask=(1 << 8) - 1, use_z3=True
    )
    assert art is not None and cert.status == "ACCEPTED"
    assert neg_ok is True, "Independent binary verifier MUST reject corrupted negative control!"
    assert art.total_artifact_bytes < 120, f"Bitmask binary artifact too large: {art.total_artifact_bytes} B"

    # Verify empirical worst-case error on 1,000 test points strictly <= certified upper bound!
    x_te = rng.uniform(-1.0, 1.0, size=(1000, 16)).astype(np.float32)
    x_te[:, 8:] = 0.0
    p_nn = slot.predict(x_te)
    p_bin = execute_bitmask_binary(art.raw_bytes, x_te)
    p_deser = deserialize_bitmask_binary(art.raw_bytes).execute(x_te)
    assert float(np.max(np.abs(p_bin - p_deser))) == 0.0
    max_emp = float(np.max(np.abs(p_nn - p_bin)))
    assert cert.certified_upper_bound is not None
    assert max_emp <= cert.certified_upper_bound + 1e-5, f"Soundness violation: {max_emp} > {cert.certified_upper_bound}"


def test_inv27_saturation_and_v7_124m_gpu_results_verified() -> None:
    # 1. Verify v7 124M FP16-QK Causal Prefix-Only GPU results
    v7_path = ROOT / "experiments" / "v6_gpu_native_shared" / "v7_124m_gpu_results.json"
    assert v7_path.exists()
    v7 = json.loads(v7_path.read_text(encoding="utf-8"))
    assert v7["zero_lookahead_leakage"] is True
    assert v7["causal_prefix_routing_tokens"] == 32
    assert v7["active_weights_wiped_norm"] == 0.0
    assert v7["autonomous_routing_accuracy_pct"] >= 99.0
    assert v7["ood_abstention_pct"] == 100.0
    assert v7["formal_certification"]["negative_control_false_accepts"] == "0/96"
    assert v7["formal_certification"]["attn_accepted"] == "42/48"
    assert v7["storage_accounting"]["total_4_domains_mb"] < v7["original_fp16_mb"]
    assert v7["cudagraph_benchmarks"]["batch32_e2e_with_lm_head"]["end_to_end_toks_speedup_x"] >= 1.50
    assert v7["cudagraph_benchmarks"]["batch32_e2e_with_lm_head"]["kv_cache_reduction_x"] >= 2.0

    # 2. Verify INV-27 16 KB Saturation Showdown across BOTH independent families
    inv27_path = ROOT / "experiments" / "inv27_saturation_showdown" / "inv27_saturation_results.json"
    assert inv27_path.exists()
    d = json.loads(inv27_path.read_text(encoding="utf-8"))
    for fam in ("scientific_physics", "enterprise_odoo"):
        fd = d["families"][fam]
        assert fd["kill_switch_zero_neural_training"]["passed"] is True
        assert fd["cprn_cold_reboot_max_diff"] == 0.0
        assert fd["cprn_active_weight_norm_after_wipe"] == 0.0
        for fa in fd["cprn_negative_control_false_accepts_all_5_seeds"]:
            assert fa.startswith("0/"), f"False acceptance detected in {fam}: {fa}"
        # CPRN beats Frozen_INT8_WithTransfer (strongest neural rival) by >= 2.5x across 5 seeds AND blind 9999!
        cprn_m = fd["aggregated_5_seeds"]["CPRN"]["solved_mean"]
        int8_tr_m = fd["aggregated_5_seeds"]["Frozen_INT8_WithTransfer"]["solved_mean"]
        assert cprn_m / int8_tr_m >= 2.5
        assert fd["blind_seed_9999"]["ratio_vs_frozen_int8_tr_x"] >= 2.5
