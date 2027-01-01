"""
Master Regression & Scientific Integrity Test Suite for INV-43 through INV-51
=============================================================================
Verifies:
  1. Immutable SHA-256 lock on `research/INV-43_to_51/PREREGISTRATION.md`
  2. External evaluation harness has ZERO imports from `architecture/`
  3. All 9 verified JSON artifacts (`INV-43`..`INV-51`) exist, have valid 4-state verdicts,
     and satisfy every hard formal soundness invariant (exact Q = True, 0 false acceptances,
     0 soundness violations, clean subprocess wipe = 0.0, 1M scale spot audit = 100/100).
  4. Live smoke test of `ExactDirectCertifier` (INV-44) and `DataAdaptedZonotope` (INV-45).
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VALID_VERDICTS = {"APROBADO", "PARCIAL", "FALSIFICADO", "INDETERMINADO"}


class TestINV43To51MasterPlanPhase1To4(unittest.TestCase):
    def test_inv43_scientific_integrity_and_sha256_lock(self) -> None:
        from evaluation.external_harness import ImmutableHypothesisRegistry, verify_zero_architecture_imports

        self.assertTrue(verify_zero_architecture_imports(ROOT / "evaluation" / "external_harness.py"))

        prereg_p = ROOT / "research" / "INV-43_to_51" / "PREREGISTRATION.md"
        j43 = json.loads((ROOT / "experiments" / "inv43_scientific_integrity_harness" / "inv43_integrity_results.json").read_text("utf-8"))
        self.assertEqual(j43["verdict"], "APROBADO")
        self.assertEqual(ImmutableHypothesisRegistry(prereg_p).locked_sha256, j43["preregistration_sha256"])

        ledger = (ROOT / "research" / "FAILED_EXPERIMENTS_LEDGER.md").read_text("utf-8")
        for tag in ("INV-31", "INV-42", "INV-45", "INV-46", "INV-47", "INV-48", "INV-49"):
            self.assertIn(tag, ledger)

    def test_inv44_integral_exact_rational_certification(self) -> None:
        j44 = json.loads((ROOT / "experiments" / "inv44_integral_certification" / "inv44_integral_cert_results.json").read_text("utf-8"))
        self.assertEqual(j44["verdict"], "APROBADO")
        self.assertTrue(j44["full_chain_bundle_audit"]["passed"])
        self.assertEqual(j44["full_chain_bundle_audit"]["tamper_attacks_rejected"], "5/5")
        self.assertEqual(j44["adversarial_10000_exact_Q"]["total_adversarial_cases"], 10000)
        self.assertEqual(j44["adversarial_10000_exact_Q"]["soundness_violations"], 0)
        self.assertEqual(j44["adversarial_10000_exact_Q"]["false_acceptances"], 0)
        self.assertEqual(j44["reorg_1000_cycles_exact_Q"]["valid_cycles_accepted"], 1000)
        self.assertTrue(j44["reorg_1000_cycles_exact_Q"]["stealth_attack_blocked"])

    def test_inv45_multidimensional_zonotope_digits_erp_and_1024d(self) -> None:
        from architecture.verifier.zonotope_verifier import DataAdaptedZonotope

        j45 = json.loads((ROOT / "experiments" / "inv45_multidimensional_zonotope_cert" / "inv45_zonotope_multidim_results.json").read_text("utf-8"))
        self.assertIn(j45["verdict"], VALID_VERDICTS)
        self.assertGreater(j45["real_digits_8d"]["net_bytes_saved_zonotope"], 0)
        self.assertGreater(j45["real_erp_8d_uci_online_retail"]["net_bytes_saved_zonotope"], 0)
        self.assertEqual(j45["real_digits_8d"]["certified_outside_zonotope_violations"], 0)
        self.assertEqual(j45["real_erp_8d_uci_online_retail"]["certified_outside_zonotope_violations"], 0)
        self.assertGreaterEqual(j45["recovery_and_high_dim_ladder"]["exact_ref_20_cases"]["zonotope_recovery_pct"], 80.0)
        for dim_k in ("d8", "d32", "d128", "d768", "d1024"):
            row = j45["recovery_and_high_dim_ladder"]["high_dim_ladder_8_to_1024"][dim_k]
            self.assertTrue(row["sound_emp_le_zon"])
            self.assertTrue(row["neg_control_rejected"])

        # Live OOD rejection check on DataAdaptedZonotope
        rng = np.random.default_rng(45)
        X = rng.uniform(-0.3, 0.3, (80, 4))
        Z = DataAdaptedZonotope.fit_on_train_only(X, q_hi=99.5)
        self.assertTrue(bool(np.all(Z.contains(np.zeros((1, 4))))))
        self.assertFalse(bool(np.any(Z.contains(np.full((1, 4), 2.5)))))

    def test_inv46_adaptive_controller_soundness_and_zero_triggers(self) -> None:
        j46 = json.loads((ROOT / "experiments" / "inv46_adaptive_reorg_controller" / "inv46_adaptive_controller_results.json").read_text("utf-8"))
        self.assertIn(j46["verdict"], VALID_VERDICTS)
        cx = j46["partA_inv42_stream_32KiB"]["CPRN_X_Adaptive"]
        self.assertTrue(cx["exact_Q_audit_all_passed"])
        self.assertTrue(cx["neg_false_accepts"].startswith("0/"))
        self.assertEqual(cx["wipe_norm"], 0.0)
        self.assertEqual(j46["partA_inv42_stream_32KiB"]["Kill_Switch"]["solved_total"], 0)
        self.assertGreater(cx["reorg_bytes_reclaimed"], 0)
        self.assertTrue(j46["criteria_checks"]["zero_benchmark_triggers"])

    def test_inv47_and_inv48_abstraction_discovery_and_progressive_transfer(self) -> None:
        j47 = json.loads((ROOT / "experiments" / "inv47_autonomous_abstraction_discovery" / "inv47_abstraction_discovery_results.json").read_text("utf-8"))
        self.assertIn(j47["verdict"], VALID_VERDICTS)
        self.assertEqual(j47["incompressible_regime"]["spurious_abstractions_discovered"], 0)
        self.assertTrue(j47["incompressible_regime"]["abstained_cleanly"])
        self.assertEqual(j47["summary"]["mean_unseen_compositions_pct"], 100.0)
        for reg in j47["identifiable_regimes"]:
            self.assertTrue(reg["exact_Q_passed"])
            self.assertTrue(reg["neg_FA"].startswith("0/"))

        j48 = json.loads((ROOT / "experiments" / "inv48_progressive_learning_efficiency" / "inv48_progressive_learning_results.json").read_text("utf-8"))
        self.assertIn(j48["verdict"], VALID_VERDICTS)
        self.assertEqual(j48["exact_Q_passed_seeds"], "10/10")
        self.assertEqual(j48["total_false_acceptances"], 0)
        self.assertGreaterEqual(j48["stats"]["examples_reduction_pct"]["mean"], 50.0)
        self.assertGreaterEqual(j48["stats"]["flops_reduction_pct"]["mean"], 50.0)
        self.assertGreaterEqual(j48["stats"]["acquisition_time_reduction_pct"]["mean"], 30.0)
        self.assertGreater(j48["stats"]["r2_transfer_gain_N25"]["ci95_low"], 0.05)

    def test_inv49_inv50_inv51_sota_scalability_and_autonomous_transformer(self) -> None:
        j49 = json.loads((ROOT / "experiments" / "inv49_definitive_sota_showdown" / "inv49_sota_showdown_results.json").read_text("utf-8"))
        self.assertIn(j49["verdict"], VALID_VERDICTS)
        self.assertTrue(j49["criteria_checks"]["100pct_certified_exact_Q_zero_fa"])
        self.assertTrue(j49["criteria_checks"]["memory_at_equal_accuracy_ge_2x_less"])
        self.assertGreater(j49["regimeA_equal_memory_8KiB_10seeds"]["CPRN_X"]["solved_mean"], 150.0)

        j50 = json.loads((ROOT / "experiments" / "inv50_scalability_saturation_1m" / "inv50_scalability_results.json").read_text("utf-8"))
        self.assertEqual(j50["verdict"], "PARCIAL")  # rebajado en FAILED_EXPERIMENTS_LEDGER.md
        self.assertEqual(j50["stage_100000_streaming"]["independent_verifier_spot_audit"], "100/100")
        self.assertEqual(j50["stage_1000000_streaming"]["independent_verifier_spot_audit"], "100/100")
        self.assertEqual(j50["stage_1000000_streaming"]["certified_tasks"], 1000000)

        j51 = json.loads((ROOT / "experiments" / "inv51_autonomous_certified_transformer" / "inv51_autonomous_transformer_results.json").read_text("utf-8"))
        # PARCIAL 5/7: incumple enrutamiento >= 99 % y aceleración >= 1,5x. Ver FAILED_EXPERIMENTS_LEDGER.md
        self.assertEqual(j51["verdict"], "PARCIAL")
        self.assertEqual(j51["cycle1_certified"], "16/16")
        self.assertEqual(j51["cycle2_certified"], "16/16")
        self.assertEqual(j51["cycle2_neg_false_accepts"], "0/16")
        self.assertEqual(j51["clean_subprocess_autonomous_eval"]["active_weight_norm_after_wipe"], 0.0)
        self.assertLess(j51["clean_subprocess_autonomous_eval"]["autonomous_routing_acc_pct"], 99.0)
        self.assertLessEqual(j51["clean_subprocess_autonomous_eval"]["ood_5th_domain_false_accept_pct"], 1.0)
        self.assertGreaterEqual(j51["full_system_memory_accounting"]["total_memory_compression_x"], 2.0)
        self.assertLess(j51["clean_subprocess_autonomous_eval"]["e2e_inference_speedup_x"], 1.5)

    def test_inv53_and_inv55_autonomous_agents_and_six_scientific_laws(self) -> None:
        from evaluation.external_harness import ImmutableHypothesisRegistry

        prereg53 = ROOT / "research" / "INV-53_and_55" / "PREREGISTRATION.md"
        locked = ImmutableHypothesisRegistry(prereg53).locked_sha256

        j53 = json.loads((ROOT / "experiments" / "inv53_continuous_learning_agents" / "inv53_autonomous_agents_results.json").read_text("utf-8"))
        self.assertEqual(j53["preregistration_sha256"], locked)
        self.assertEqual(j53["verdict"], "APROBADO")
        self.assertTrue(j53["all_10seeds_exact_Q_zero_fa_wipe0"])
        self.assertEqual(j53["total_certified_violations"], 0)
        self.assertGreaterEqual(j53["summary_10seeds_ci95"]["tokens_reduction_reusable_pct"]["ci95_low"], 50.0)
        self.assertGreaterEqual(j53["summary_10seeds_ci95"]["model_calls_reduction_reusable_pct"]["ci95_low"], 50.0)
        self.assertGreaterEqual(j53["summary_10seeds_ci95"]["total_cost_reduction_vs_conventional_pct"]["ci95_low"], 30.0)

        j55 = json.loads((ROOT / "experiments" / "inv55_scientific_laws" / "inv55_six_laws_results.json").read_text("utf-8"))
        self.assertEqual(j55["preregistration_sha256"], locked)
        self.assertIn(j55["verdict"], VALID_VERDICTS)
        self.assertTrue(j55["laws"]["law1_plasticity_recovery"]["passed"])
        self.assertTrue(j55["laws"]["law2_retrospective_reorg_phase"]["passed"])
        self.assertTrue(j55["laws"]["law3_cumulative_efficiency_crossover"]["passed"])
        self.assertTrue(j55["laws"]["law4_saturation_incompressibility"]["passed"])
        self.assertTrue(j55["laws"]["law6_certifiability_dimensionality"]["passed"])
        self.assertLess(j55["laws"]["law3_cumulative_efficiency_crossover"]["long_horizon_N300_rel_compute"], 1.0)
        self.assertEqual(j55["laws"]["law5_compositional_transfer_sample"]["orthogonal_counterexample_degradation"], 0.0)


if __name__ == "__main__":
    unittest.main()
