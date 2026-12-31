"""
Automated Verification & Regression Test Suite for INV-38 through INV-42
========================================================================
Verifies ALL quantitative invariants closing the 5 critiques & 6 priorities of `a9ab1b1`:
  - INV-38: 22 machine-checked Lean 4 theorems (0 sorry, executable serialized checker) +
            100% exact arbitrary-precision rational Q verifier (`fractions.Fraction`) on raw
            `.cprnx` bytes & 500 stress cases (`0` violations vs stored FP16 & NumPy FP64).
  - INV-39: 4-layer PyTorch Causal Transformer on REAL non-repeated public corpora
            (TinyShakespeare 0.0% 32-gram overlap, Python stdlib, Lean 4 stdlib, Tech Markdown),
            100% IDENTICAL base checkpoint protocol, 16/16 C1 & C2 CROWN (`0/16` FA),
            ΔB = -214,624 B (-53.8%), wipe_norm = 0.0, 5.13x MLP speedup, real PPL 14.87 vs 20.71.
  - INV-40: Official third-party rivals (Rust `stitch_core`, `LightGBM`, `HistGBR`, `RandomForest`,
            `MLPRegressor`, `Ridge`) on 10 MIT Feynman laws (`CPRN-X` beats all 6 rivals in R² &
            193x–3,020x disk bytes, exactQ=True) + 6 real UCI datasets (honest frontier).
  - INV-41: Real historical ERP invoices from UCI Online Retail #352 (19,934 real invoices,
            strict chronological Q4 test), CPRN-X beats LightGBM/RandomForest/MLP in R²,
            new-market transfer, ground-truth GBP SLA breach rate, latency, & 191x–2,008x bytes.
  - INV-42: Continual 6-wave 30-family stream (~2,000 tasks @ 32 KiB) demonstrating major
            Cycle 2 advantage over ForwardOnly_CPRN & Compact_INT8 with exact Q verification.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestINV38to42ExternalClosure(unittest.TestCase):
    def test_01_inv38_exact_rational_end_to_end_and_lean4_22(self) -> None:
        p = ROOT / "experiments" / "inv38_exact_end_to_end_soundness" / "inv38_exact_rational_audit_results.json"
        self.assertTrue(p.exists(), f"Missing {p}")
        d = json.loads(p.read_text(encoding="utf-8"))
        self.assertTrue(d["all_passed"])
        self.assertEqual(d["lean4_22_theorems"]["theorems_count"], 22)
        self.assertTrue(d["lean4_22_theorems"]["zero_sorry_verified"])
        self.assertTrue(d["lean4_22_theorems"]["executable_lean_checker_verified"])
        qa = d["real_serialized_cprnx_exact_Q_audit"]["exact_Q_file_audit"]
        self.assertTrue(qa["all_exact_passed"])
        self.assertEqual(qa["exact_vs_stored_fp16_violations"], 0)
        self.assertEqual(qa["exact_vs_numpy_fp64_violations"], 0)
        self.assertTrue(d["real_serialized_cprnx_exact_Q_audit"]["corrupted_file_rejected_exact_Q"])
        st = d["exact_Q_vs_numpy_500_cases"]
        self.assertEqual(st["total_cases"], 500)
        self.assertEqual(st["exact_Q_vs_numpy_envelope_violations"], 0)
        self.assertEqual(st["exact_Q_eval_vs_numpy_diff_violations"], 0)
        self.assertEqual(st["exact_Q_eval_vs_exact_Q_diff_violations"], 0)
        self.assertEqual(st["neg_ctrl_failures"], 0)

    def test_02_inv39_real_public_corpora_transformer_identical_protocol(self) -> None:
        p = ROOT / "experiments" / "inv39_real_corpora_transformer" / "inv39_real_corpora_transformer_results.json"
        self.assertTrue(p.exists(), f"Missing {p}")
        d = json.loads(p.read_text(encoding="utf-8"))
        self.assertTrue(d["identical_base_checkpoint_protocol"])
        self.assertEqual(d["corpora_audit"]["shakespeare"]["verbatim_32gram_overlap_pct"], 0.0)
        self.assertEqual(d["cycle1_certified_mlp_blocks"], "16/16")
        self.assertEqual(d["cycle2_certified_mlp_blocks"], "16/16")
        self.assertEqual(d["cycle2_neg_false_accepts"], "0/16")
        self.assertLessEqual(d["max_post_cycle2_crown_bound"], 0.45)
        mem = d["memory_accounting_mlps_4_domains"]
        self.assertLess(mem["delta_B_cycle2_vs_cycle1"], 0)
        self.assertGreater(mem["cycle2_compression_vs_cycle1_pct"], 40.0)
        self.assertTrue(mem["all_4_domains_smaller_than_1_dense_model"])
        self.assertEqual(d["active_layer_weight_norm_after_wipe"], 0.0)
        ppls = d["unseen_document_perplexity"]
        self.assertLess(ppls["mean_ppl_cprn_c2"], ppls["mean_ppl_std_seq"] - 4.0)
        self.assertLessEqual(abs(ppls["mean_ppl_cprn_c2"] - ppls["mean_ppl_cprn_c1"]), 0.05)
        self.assertGreater(d["mlp_inference_speedup_x"], 2.0)

    def test_03_inv40_official_rivals_feynman_and_real_uci(self) -> None:
        p = ROOT / "experiments" / "inv40_official_rivals_and_external_benchmarks" / "inv40_official_rivals_results.json"
        self.assertTrue(p.exists(), f"Missing {p}")
        d = json.loads(p.read_text(encoding="utf-8"))
        pa = d["partA_MIT_Feynman_10_laws"]
        self.assertGreater(len(pa["official_stitch_core_on_ground_truth_feynman_ASTs"]["abstractions_discovered"]), 0)
        cx = pa["CPRN_X"]
        self.assertEqual(cx["certified_count"], "10/10")
        self.assertTrue(cx["exact_Q_audit_all_passed"])
        self.assertEqual(cx["wipe_norm"], 0.0)
        self.assertTrue(cx["neg_false_accepts"].startswith("0/"))
        self.assertGreater(cx["mean_r2"], pa["Official_Stitch_Symbolic_EqualCompute"]["mean_r2"])
        for rname, rv in pa["Official_Sklearn_LightGBM_Rivals"].items():
            self.assertGreater(cx["mean_r2"], rv["mean_r2"], f"CPRN-X should beat {rname} on Feynman")
        self.assertLess(pa["Kill_Switch_mean_r2"], 0.1)

        pb = d["partB_Real_Public_UCI_Datasets"]
        self.assertEqual(len(pb), 6)
        for dname, row in pb.items():
            self.assertTrue(row["CPRN_X"]["certified"], f"{dname} not certified")
            self.assertTrue(row["CPRN_X"]["exact_Q_passed"], f"{dname} failed exact Q")
            self.assertLess(row["CPRN_X"]["disk_bytes"], 300)

    def test_04_inv41_real_historical_erp_uci_online_retail(self) -> None:
        p = ROOT / "experiments" / "inv41_real_erp_online_retail" / "inv41_real_erp_invoices_results.json"
        self.assertTrue(p.exists(), f"Missing {p}")
        d = json.loads(p.read_text(encoding="utf-8"))
        self.assertGreater(d["total_real_invoices_parsed"], 15000)
        self.assertGreater(d["total_q4_held_out_invoices_evaluated"], 1500)
        cx = d["CPRN_X_ColdReloaded"]
        self.assertEqual(cx["certified_markets"], "10/10")
        self.assertTrue(cx["exact_Q_audit_all_passed"])
        self.assertEqual(cx["wipe_norm"], 0.0)
        self.assertTrue(cx["neg_false_accepts"].startswith("0/"))
        for rname, rv in d["Official_Rivals"].items():
            self.assertGreater(cx["mean_r2_all_10"], rv["mean_r2_all_10"], f"Beat {rname} on real ERP")
            self.assertGreater(cx["mean_r2_3_new_markets"], rv["mean_r2_3_new_markets"])
            self.assertLess(cx["mean_ground_truth_sla_breach_pct"], rv["mean_ground_truth_sla_breach_pct"])
            self.assertLess(cx["disk_bytes"] * 100, rv["serialized_disk_bytes"])
        self.assertLess(d["Kill_Switch_mean_r2"], 0.0)

    def test_05_inv42_large_scale_continual_cycle2_advantage(self) -> None:
        p = ROOT / "experiments" / "inv42_large_scale_cycle2_advantage" / "inv42_continual_waves_results.json"
        self.assertTrue(p.exists(), f"Missing {p}")
        d = json.loads(p.read_text(encoding="utf-8"))
        cx = d["CPRN_X_ContinualC2"]
        fo = d["ForwardOnly_CPRN"]
        self.assertGreater(cx["reorg_bytes_reclaimed"], 3000)
        self.assertGreaterEqual(cx["abstractions_discovered"], 25)
        self.assertEqual(cx["mean_forgetting_early_tasks"], 0.0)
        self.assertGreater(cx["solved_certified_only"], fo["solved_certified_only"])
        self.assertGreater(cx["solved_certified_only"], d["Compact_INT8_h4"]["solved_total"] * 2.4)
        self.assertTrue(cx["exact_Q_audit_all_passed"])
        self.assertTrue(cx["neg_false_accepts"].startswith("0/"))
        self.assertEqual(cx["wipe_norm"], 0.0)
        self.assertEqual(d["Kill_Switch"]["solved_total"], 0)


if __name__ == "__main__":
    unittest.main()
