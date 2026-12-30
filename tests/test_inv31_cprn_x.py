"""
INV-31 CPRN-X Automated Verification Test Suite
===============================================
Tests all 6 mechanisms of CPRN-X + all INV-31a & INV-31b preregistered invariants:
  1. Independent Verifier Soundness & Negative Controls (zero shared parser code,
     DeepPoly/CROWN + Branch-and-Bound continuous equivalence, 0 false acceptances).
  2. Atomic Rollback on Corrupted / Budget-Violating Refactoring (zero silent drift).
  3. Live Negative Marginal Memory (ΔB_t < 0) on Reverse-Order Suite + Cold `.cprnx`
     Disk Save/Reload Audit (0 bound decreases, 0 eps > 0.35 overflows, 0 diff).
  4. Incompressibility Control (Theorem X.2 — 0 spurious ΔB < 0 on independent tasks).
  5. Mandatory Kill-Switch Collapse (`enable_neural_training=False`).
  6. Verified JSON Artifact Assertions for `inv31a_inv30_showdown_results.json` and
     `inv31b_reverse_order_results.json` (when present).
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from architecture.cprn_x_engine import CPRNXEngine, _encode_x1_body_from_params
from architecture.verifier.cprn_x_verifier import indep_verify_cprnx_file


INV31A = ROOT / "experiments" / "inv31_cprn_x" / "inv31a_inv30_showdown_results.json"
INV31B = ROOT / "experiments" / "inv31_cprn_x" / "inv31b_reverse_order_results.json"


class TestINV31CPRNX(unittest.TestCase):
    def test_01_live_cycle2_negative_marginal_memory_rollback_and_cold_reload(self) -> None:
        rng = np.random.default_rng(7)
        X = rng.uniform(-1.0, 1.0, (280, 6)).astype(np.float32)
        Xte = rng.uniform(-1.0, 1.0, (200, 6)).astype(np.float32)

        def g1(x): return 0.72 * np.maximum(0.0, x[:, 0] - 0.1) + 0.42 * x[:, 1]
        def g2(x): return 0.66 * np.abs(x[:, 2] + 0.12) - 0.36 * x[:, 3]
        def g3(x): return 0.62 * np.maximum(0.0, 0.18 - x[:, 4]) + 0.44 * x[:, 5]

        combos = [
            (0.85, 0.55, -0.25, 0.10),
            (-0.55, 0.85, 0.45, -0.08),
            (0.60, -0.70, 0.75, 0.05),
            (0.92, 0.25, -0.60, -0.06),
            (-0.45, 0.65, 0.72, 0.12),
            (0.70, -0.55, -0.58, 0.02),
        ]
        eng = CPRNXEngine(raw_dim=6, max_refs=4, max_hidden=8, n_plastic_slots=2, b_max=16384, max_total_eps=0.35, seed=7)
        for tid, (c1, c2, c3, b) in enumerate(combos):
            y = (c1 * g1(X) + c2 * g2(X) + c3 * g3(X) + b).reshape(-1, 1).astype(np.float32)
            eng.learn_task(tid, X, y, epochs=220, eps_cert=0.06, is_base_hint=True)

        disk_before = eng.disk_bytes_exact()
        reorg = eng.reorganize_retrospectively(max_total_eps=0.35)
        disk_after = eng.disk_bytes_exact()

        # Verify strict negative marginal bytes & zero false acceptances
        self.assertLess(disk_after, disk_before)
        self.assertGreater(reorg["net_bytes_saved"], 0)
        self.assertEqual(eng.neg_false_accepts, 0)
        self.assertGreater(eng.neg_checks, 0)

        # Verify EVERY refactored skill maintains R² >= 0.96 and acc_eps <= 0.35
        for tid, (c1, c2, c3, b) in enumerate(combos):
            yte = (c1 * g1(Xte) + c2 * g2(Xte) + c3 * g3(Xte) + b).reshape(-1, 1).astype(np.float32)
            pred = eng.predict(tid, Xte)
            r2 = float(1.0 - np.mean((pred - yte) ** 2) / (np.var(yte) + 1e-12))
            self.assertGreaterEqual(r2, 0.96)
            self.assertLessEqual(eng.library[tid].accumulated_cert_bound, 0.35)

        # Verify ATOMIC ROLLBACK on corrupted refactoring!
        orig_body = eng.library[0].body
        orig_eps = eng.library[0].accumulated_cert_bound
        corrupt_body = _encode_x1_body_from_params(in_dim=1, out_bias=2.0, lin_vec=[(0, 0.05)], units=[])
        ref_k = (eng.library[0].ref_ids[0],) if eng.library[0].ref_ids else (1,)
        ok, _ = eng.attempt_injected_refactoring(0, False, ref_k, corrupt_body, max_total_eps=0.35)
        self.assertFalse(ok)
        self.assertEqual(eng.library[0].body, orig_body)
        self.assertEqual(eng.library[0].accumulated_cert_bound, orig_eps)
        self.assertEqual(eng.neg_false_accepts, 0)

        # Verify cold wipe + raw binary disk persistence + independent file audit
        self.assertEqual(eng.wipe_all_active_neural_weights(), 0.0)
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "unit_test.cprnx"
            n_written = eng.save_full_binary_state(fp)
            self.assertEqual(n_written, eng.disk_bytes_exact())
            audit = indep_verify_cprnx_file(fp, max_total_eps=0.35)
            self.assertTrue(audit["all_passed"])
            self.assertEqual(audit["dag_cycles"], 0)
            self.assertEqual(audit["domain_failures"], 0)
            self.assertEqual(audit["bound_decreases_after_reload"], 0)
            self.assertEqual(audit["eps_overflows_after_reload"], 0)
            eng2 = CPRNXEngine.load_full_binary_state(fp)
            for tid in range(len(combos)):
                diff = float(np.max(np.abs(eng.predict(tid, Xte) - eng2.predict(tid, Xte))))
                self.assertEqual(diff, 0.0)

    def test_02_kill_switch_zero_training_collapses(self) -> None:
        rng = np.random.default_rng(19)
        X = rng.uniform(-1.0, 1.0, (200, 6)).astype(np.float32)
        y = (0.8 * np.maximum(0.0, X[:, 0]) - 0.6 * X[:, 1]).reshape(-1, 1).astype(np.float32)
        eng = CPRNXEngine(raw_dim=6, max_refs=4, max_hidden=8, n_plastic_slots=2, enable_neural_training=False, seed=19)
        eng.learn_task(0, X, y, epochs=200, eps_cert=0.10, is_base_hint=True)
        if 0 in eng.library or 0 in eng.neural_fallbacks:
            r2 = float(1.0 - np.mean((eng.predict(0, X) - y) ** 2) / (np.var(y) + 1e-12))
            self.assertLess(r2, 0.05)

    def test_03_inv31b_reverse_order_results_verified(self) -> None:
        self.assertTrue(INV31B.exists(), f"Missing {INV31B}")
        d = json.loads(INV31B.read_text(encoding="utf-8"))

        # Suite A: Economic Transformations in Reverse Order
        sa = d["suite_a_economic_reverse_order"]
        p2 = sa["phase2_after_abstraction_discovery_and_reorg"]
        p3 = sa["phase3_after_4_unseen_skills_N25"]
        vs = sa["verification_and_safety"]
        self.assertTrue(p2["negative_marginal_memory_achieved"])
        self.assertLess(p2["delta_B_disk_on_7th_skill_arrival"], 0)
        self.assertGreaterEqual(p2["min_post_reorg_r2"], 0.95)
        self.assertLessEqual(p2["max_post_reorg_eps"], 0.35)
        self.assertTrue(p3["11_skills_smaller_than_6_initial"])
        self.assertGreater(p3["cprn_x_unseen_mean_r2_N25"], p3["scratch_unseen_mean_r2_N25"] + 0.15)
        self.assertTrue(vs["rollback_on_corrupted_refactor_verified"])
        self.assertTrue(vs["neg_false_accepts"].startswith("0/"))
        self.assertTrue(vs["post_reload_independent_audit"]["all_passed"])
        self.assertTrue(vs["kill_switch_collapsed"])

        # Suite B: 5-Seed Multi-Seed Benchmark vs Rivals
        sb = d["suite_b_multiseed_reverse_order_vs_rivals"]
        agg = sb["aggregate"]
        self.assertEqual(agg["CPRN_X_negative_delta_B_seeds"], 5)
        self.assertLess(agg["CPRN_X_disk_14_mean_ci95"][0], agg["ForwardOnly_CPRN_disk_14_mean_ci95"][0])
        self.assertLess(agg["CPRN_X_disk_14_mean_ci95"][0], agg["Independent_INT8_disk_14_mean_ci95"][0])
        self.assertGreater(agg["Unverified_Refactor_total_eps_violations"], 0)
        self.assertGreater(agg["transfer_curve_5seed_mean"]["15"]["CPRN_X"], agg["transfer_curve_5seed_mean"]["15"]["Scratch_MLP8"] + 0.25)

        # Suite C: Incompressibility Control (Theorem X.2)
        sc = d["suite_c_incompressible_control_theorem_x2"]
        self.assertTrue(sc["no_spurious_compression_confirmed"])
        self.assertEqual(sc["delta_B_reorg"], 0)
        self.assertTrue(sc["post_reload_all_passed"])

    def test_04_inv31a_inv30_showdown_results_verified(self) -> None:
        if not INV31A.exists():
            self.skipTest("inv31a_inv30_showdown_results.json not yet generated")
        d = json.loads(INV31A.read_text(encoding="utf-8"))
        agg = d["aggregate"]
        self.assertEqual(agg["CPRN_X_cert_wins_vs_v28_16KiB"], 5)
        self.assertEqual(agg["kill_switch_solved_total"], 0)
        for sd, row in d["per_seed"].items():
            cx = row["CPRN_X_16KiB_724BRes"]
            self.assertTrue(cx["disk_within_budget"])
            self.assertLessEqual(cx["reload_max_diff"], 1e-6)
            self.assertTrue(cx["neg_false_accepts"].startswith("0/"))
            pv = cx["post_reload_cert_verification"]
            self.assertTrue(pv["all_passed"])
            self.assertEqual(pv["bound_decreases_after_reload"], 0)
            self.assertEqual(pv["eps_overflows_after_reload"], 0)


# Expose pytest-compatible top-level test functions as well
def test_inv31_live_cycle2_and_rollback() -> None:
    TestINV31CPRNX().test_01_live_cycle2_negative_marginal_memory_rollback_and_cold_reload()


def test_inv31_kill_switch() -> None:
    TestINV31CPRNX().test_02_kill_switch_zero_training_collapses()


def test_inv31b_reverse_order_artifacts() -> None:
    TestINV31CPRNX().test_03_inv31b_reverse_order_results_verified()


def test_inv31a_inv30_showdown_artifacts() -> None:
    TestINV31CPRNX().test_04_inv31a_inv30_showdown_results_verified()


if __name__ == "__main__":
    unittest.main()
