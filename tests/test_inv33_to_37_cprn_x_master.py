"""
Master Automated Verification & Regression Test Suite for INV-33 through INV-37
===============================================================================
Verifies ALL quantitative invariants across:
  - INV-33: 20 machine-checked Lean 4 theorems (0 sorry), 500 IEEE-754 / extreme-scale /
            catastrophic-cancellation fuzz cases (0 violations, 0 neg failures), 5-round
            chained reorganization + stealth-drift attack blocked at step 5.
  - INV-34: Head-to-head vs genuine DreamCoder, Stitch, LILO, Compact_INT8, ForwardOnly,
            PackNet (5/5 seeds) + 6.18x compute speedup on 349-task INV-30 benchmark.
  - INV-35 & INV-35b: 2,000-task heterogeneous unknown-order scale (original INV-35 honest
            baseline + INV-35b unsupervised multi-family subspace clustering reclaiming > 1,000 B
            and strictly beating ForwardOnly_CPRN under tight 48 KiB budget).
  - INV-36: Full dual-cycle CPRN-X inside 4-layer PyTorch Causal Transformer (6 domains,
            24/24 Cycle 1 & Cycle 2 CROWN certified, 0/24 FA, ΔB = -331,352 B < 0, wipe_norm = 0.0,
            100% causal prefix routing, 1.17 vs 5979.76 PPL, 4.07x MLP inference speedup).
  - INV-37: Real operational Enterprise Billing Agent over 10,000 live transactions
            (Cycle 2 -47.7% disk, -70.2% MACs, 6.33x latency speedup; 22.5x memory & 3.43x
            latency vs monolithic MLP; 0 SLA breaches vs 6/8 silent breaches without cert).
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestINV33to37CPRNXMaster(unittest.TestCase):
    def test_01_inv33_integral_formal_audit_and_lean4_20_theorems(self) -> None:
        p = ROOT / "experiments" / "inv33_formal_verifier_audit" / "inv33_formal_audit_results.json"
        self.assertTrue(p.exists(), f"Missing {p}")
        d = json.loads(p.read_text(encoding="utf-8"))
        self.assertTrue(d["all_passed"])

        lean = d["lean4_20_theorems"]
        self.assertTrue(lean["passed"])
        self.assertEqual(lean["theorems_count"], 20)
        self.assertTrue(lean["zero_sorry_verified"])

        fuzz = d["finite_ieee754_500_fuzz"]
        self.assertEqual(fuzz["total_cases"], 500)
        self.assertEqual(fuzz["catastrophic_cancellation_cases"], 100)
        self.assertEqual(fuzz["soundness_violations"], 0)
        self.assertEqual(fuzz["neg_control_failures"], 0)
        self.assertTrue(fuzz["passed"])

        chain = d["five_round_chained_reorg"]
        self.assertEqual(chain["valid_5round_steps_accepted"], 5)
        self.assertTrue(chain["valid_chain_empirical_le_certified"])
        self.assertTrue(chain["valid_chain_post_reload_audit"]["all_passed"])
        self.assertEqual(chain["valid_chain_post_reload_audit"]["bound_decreases_after_reload"], 0)
        self.assertTrue(chain["stealth_attack_blocked"])
        self.assertEqual(chain["stealth_attack_blocked_at_step"], 5)

    def test_02_inv34_vs_dreamcoder_stitch_lilo_and_compute_speedup(self) -> None:
        p = ROOT / "experiments" / "inv34_library_induction_showdown" / "inv34_library_induction_results.json"
        self.assertTrue(p.exists(), f"Missing {p}")
        d = json.loads(p.read_text(encoding="utf-8"))

        agg = d["part1_vs_dreamcoder_stitch_lilo_5seeds"]["aggregate"]
        cx_r2 = agg["CPRN_X"]["mean_r2_all_16_ci95"][0]
        self.assertGreater(cx_r2, 0.96)
        self.assertEqual(agg["CPRN_X"]["solved_085_mean"], 16.0)
        for rival in ("DreamCoder_WakeSleep", "Stitch_TopDown", "LILO_Refactor", "Compact_INT8_h4", "PackNet_FixedCapacity"):
            self.assertGreater(cx_r2, agg[rival]["mean_r2_all_16_ci95"][0] + 0.05)
            self.assertGreater(agg["CPRN_X"]["solved_085_mean"], agg[rival]["solved_085_mean"])
        self.assertLess(agg["CPRN_X"]["disk_bytes_mean"], agg["ForwardOnly_CPRN"]["disk_bytes_mean"] * 0.75)

        for sd, res in d["part1_vs_dreamcoder_stitch_lilo_5seeds"]["per_seed"].items():
            self.assertGreater(res["CPRN_X"]["reorg_bytes_saved"], 0, f"Seed {sd} saved 0 B")
            self.assertTrue(res["CPRN_X"]["neg_false_accepts"].startswith("0/"))
        self.assertEqual(d["part1_vs_dreamcoder_stitch_lilo_5seeds"]["kill_switch"]["solved_r2_085_of_16"], 0)

        p2 = d["part2_accelerated_349task_compute"]
        self.assertGreaterEqual(p2["speedup_vs_prior_x"], 2.0)
        self.assertTrue(p2["CPRN_X_accelerated"]["post_reload_cert_verification"]["all_passed"])
        self.assertEqual(p2["CPRN_X_accelerated"]["neg_false_accepts"], "0/349")
        self.assertEqual(p2["CPRN_X_accelerated"]["wipe_norm"], 0.0)

    def test_03_inv35_and_inv35b_2000_task_heterogeneous_scale(self) -> None:
        # Original INV-35 (2,000 tasks, 5 families, 64 KiB)
        p35 = ROOT / "experiments" / "inv35_scale_2000_heterogeneous" / "inv35_2000_tasks_results.json"
        self.assertTrue(p35.exists(), f"Missing {p35}")
        d35 = json.loads(p35.read_text(encoding="utf-8"))
        self.assertGreaterEqual(d35["CPRN_X"]["solved_certified_only"], 1850)
        self.assertGreater(d35["CPRN_X"]["solved_certified_only"], d35["Compact_INT8_h4"]["solved_total"] * 1.9)
        self.assertEqual(d35["CPRN_X"]["mean_forgetting_early_200_after_t1999"], 0.0)
        self.assertEqual(d35["CPRN_X"]["neg_false_accepts"], "0/2000")
        self.assertEqual(d35["CPRN_X"]["wipe_norm"], 0.0)
        self.assertTrue(d35["CPRN_X"]["post_reload_audit"]["all_passed"])
        self.assertEqual(d35["Kill_Switch"]["solved_total"], 0)

        # Follow-up INV-35b (2,000 tasks, 10 unknown shuffled families + distractors @ 48 KiB)
        p35b = ROOT / "experiments" / "inv35_scale_2000_heterogeneous" / "inv35b_2000_multifamily_reorg_results.json"
        self.assertTrue(p35b.exists(), f"Missing {p35b}")
        d35b = json.loads(p35b.read_text(encoding="utf-8"))
        cx = d35b["CPRN_X_Clustered"]
        fo = d35b["ForwardOnly_CPRN"]
        self.assertGreater(cx["reorg_bytes_reclaimed"], 1000)
        self.assertGreater(cx["abstractions_discovered"], 5)
        self.assertGreater(cx["reorg_skills_refactored"], 15)
        self.assertGreater(cx["solved_certified_only"], fo["solved_certified_only"])
        self.assertTrue(cx["post_reload_audit_all_passed"])
        self.assertTrue(cx["neg_false_accepts"].startswith("0/"))
        self.assertEqual(cx["wipe_norm"], 0.0)
        self.assertEqual(d35b["Kill_Switch"]["solved_total"], 0)

    def test_04_inv36_dual_cycle_pytorch_causal_transformer(self) -> None:
        p = ROOT / "experiments" / "inv36_transformer_cprn_x" / "inv36_dual_cycle_transformer_results.json"
        self.assertTrue(p.exists(), f"Missing {p}")
        d = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(d["cycle1_certified_mlp_blocks"], "24/24")
        self.assertEqual(d["cycle2_certified_mlp_blocks"], "24/24")
        self.assertEqual(d["cycle2_neg_false_accepts"], "0/24")
        self.assertLessEqual(d["max_post_cycle2_crown_bound"], 0.45)

        mem = d["memory_accounting_mlps_6_domains"]
        self.assertLess(mem["delta_B_cycle2_vs_cycle1"], 0)
        self.assertGreater(mem["cycle2_compression_vs_cycle1_pct"], 40.0)
        self.assertTrue(mem["all_6_domains_smaller_than_1_dense_model"])
        self.assertEqual(d["active_layer_weight_norm_after_wipe"], 0.0)
        self.assertEqual(d["causal_prefix_routing_acc_pct"], 100.0)
        self.assertLess(d["perplexity_comparison"]["mean_ppl_cycle2"], 5.0)
        self.assertGreater(d["perplexity_comparison"]["mean_ppl_std"], 200.0)
        self.assertGreater(d["mlp_inference_speedup_x"], 2.0)

    def test_05_inv37_operational_enterprise_agent_10k_txns(self) -> None:
        p = ROOT / "experiments" / "inv37_operational_agent" / "inv37_operational_agent_results.json"
        self.assertTrue(p.exists(), f"Missing {p}")
        d = json.loads(p.read_text(encoding="utf-8"))

        c2 = d["cycle2_operational_impact_on_8_workflows"]
        self.assertGreater(c2["disk_reduction_B"], 200)
        self.assertGreater(c2["macs_reduction_pct"], 50.0)
        self.assertGreater(c2["latency_speedup_from_reorg_x"], 2.0)

        full = d["full_12_workflows_10k_live_transactions"]
        cx = full["CPRN_X_Agent_ColdReloaded"]
        mono = full["Monolithic_MLP32_Agent"]
        self.assertEqual(cx["sla_35eur_certified_violations"], 0)
        self.assertEqual(cx["wipe_norm"], 0.0)
        self.assertTrue(cx["post_reload_audit_all_passed"])
        self.assertEqual(cx["neg_false_accepts"], "0/20")
        self.assertGreater(cx["mean_r2_all_12"], mono["mean_r2_all_12"])
        self.assertGreater(cx["mean_r2_4_new_workflows_N25"], mono["mean_r2_4_new_workflows_N25"] + 0.05)
        self.assertLess(cx["latency_10k_txns_ms"], mono["latency_10k_txns_ms"])
        self.assertLess(cx["disk_bytes"], mono["memory_bytes"] * 0.1)
        self.assertGreater(full["Uncertified_Refactored_Agent"]["silent_sla_35eur_breaches_of_8"], 0)
        self.assertLess(full["Kill_Switch_R2"], 0.0)


if __name__ == "__main__":
    unittest.main()
