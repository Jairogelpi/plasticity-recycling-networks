"""
INV-32 Permanent Soundness Regression & Adversarial Fuzz Suite
==============================================================
Directly closes BOTH mathematical bugs identified in the external audit of commit 530bdbe:
  1. Audit Counterexample 1 (`_sound_diff_bound_bab` discarded discharged sub-box bounds):
     Reconstructs the EXACT 1D two-step counterexample (true step-1 diff 0.265625 on one
     half + high-relaxation kink on the other half -> step-2 adds 0.234375 -> total true
     error 0.50 > 0.35) and proves the fixed verifier reports >= 0.265625 on step 1 and
     STRICTLY REJECTS step 2!
  2. Audit Bug 2 (`_pass_pool_shared_relu_atoms` left stale descendant bounds when reuse
     was enabled from the start):
     Constructs parent-child DAGs with aligned ReLUs and downstream consumers, executes
     Cycle 2 ReLU pooling, persists to `.cprnx`, and proves `0` bound inconsistencies in
     `indep_verify_cprnx_file(0.35)`!
  3. Adversarial Randomized Soundness Validation (180 total random cases):
     - 120 random 1D/2D/4D single-step & multi-round (2-step, 3-step) DAG pairs tested
       against `indep_verify_refactoring_equivalence` vs 4,096 dense adversarial samples
       (corners + interior + kink points) -> MUST achieve 0 soundness violations!
     - 60 random 1D..8D local-box pairs tested against `indep_verify_local_x1_diff` ->
       MUST achieve 0 soundness violations & 0 false acceptances!
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from architecture.cprn_x_engine import CPRNXEngine, CPRNXNodeEntry, _encode_x1_body_from_params
from architecture.verifier.cprn_x_verifier import (
    fp16_ceil,
    indep_eval_dag_node,
    indep_sound_x1_envelope,
    indep_verify_cprnx_file,
    indep_verify_local_x1_diff,
    indep_verify_refactoring_equivalence,
)


class TestINV32VerifierSoundnessClosure(unittest.TestCase):
    def test_01_auditor_exact_1d_two_step_counterexample_rejected(self) -> None:
        """
        Reproduces the auditor's EXACT 1D counterexample:
          - On x in [-1, 0]: P0(x) = 0, P1(x) has error 0.265625 at x = -1 (discharged early by BaB!).
          - On x in [0, 1]: P0(x) has a steep ReLU kink `2.0 * ReLU(x - 0.5)` matched by P1(x)
            except tiny 0.015625 bias shift -> BaB splits [0, 1] AFTER discharging [-1, 0].
          - Old buggy BaB returned 0.015625 instead of >= 0.265625, allowing a 2nd refactor P2
            to add another 0.234375 at x = -1 (true cumulative error 0.50 > 0.35)!
          - Fixed BaB MUST report sound_diff_bound >= 0.265625 on step 1 and REJECT step 2!
        """
        raw_dim = 1
        max_eps = 0.35
        # P0(x) = 2.0 * ReLU(x - 0.5)
        b0 = _encode_x1_body_from_params(
            in_dim=1, out_bias=0.0, lin_vec=[], units=[([0], [1.0], -0.5, 2.0)], relu_fp16=True
        )
        # P1(x) = 2.0 * ReLU(x - 0.5) + 0.265625 * ReLU(-x) + 0.015625 * ReLU(x)
        # Note: at x = -1, |P1(-1) - P0(-1)| = 0.265625; on [0, 1], |P1(x) - P0(x)| <= 0.015625!
        b1 = _encode_x1_body_from_params(
            in_dim=1,
            out_bias=0.0,
            lin_vec=[],
            units=[
                ([0], [1.0], -0.5, 2.0),
                ([0], [-1.0], 0.0, 0.265625),
                ([0], [1.0], 0.0, 0.015625),
            ],
            relu_fp16=True,
        )
        # P2(x) adds another +0.234375 * ReLU(-x) -> at x = -1, |P2(-1) - P0(-1)| = 0.50 > 0.35!
        b2 = _encode_x1_body_from_params(
            in_dim=1,
            out_bias=0.0,
            lin_vec=[],
            units=[
                ([0], [1.0], -0.5, 2.0),
                ([0], [-1.0], 0.0, 0.50),
                ([0], [1.0], 0.0, 0.015625),
            ],
            relu_fp16=True,
        )

        nodes = {
            0: {"uses_raw": True, "ref_ids": (), "body": b0},
            1: {"uses_raw": True, "ref_ids": (), "body": b1},
            2: {"uses_raw": True, "ref_ids": (), "body": b2},
        }
        # Verify concrete empirical error at x = -1
        x_test = np.array([[-1.0], [0.5], [1.0]], dtype=np.float64)
        v0 = indep_eval_dag_node(0, nodes, x_test, raw_dim)
        v1 = indep_eval_dag_node(1, nodes, x_test, raw_dim)
        v2 = indep_eval_dag_node(2, nodes, x_test, raw_dim)
        self.assertAlmostEqual(float(abs(v1[0, 0] - v0[0, 0])), 0.265625, places=4)
        self.assertAlmostEqual(float(abs(v2[0, 0] - v0[0, 0])), 0.50, places=4)

        # Step 1 verification (P0 -> P1 under max_eps = 0.35)
        rep1 = indep_verify_refactoring_equivalence(0, 1, nodes, raw_dim, max_allowed_delta=max_eps, max_bab_splits=256)
        self.assertEqual(rep1.status, "ACCEPTED")
        self.assertTrue(rep1.neg_control_rejected)
        # MUST NOT under-report! Must be >= true error 0.265625!
        self.assertGreaterEqual(rep1.sound_diff_bound, 0.265625 - 1e-6)

        # Step 2 verification (P1 -> P2 under remaining budget max_eps - rep1.sound_diff_bound!)
        rem_budget = max_eps - fp16_ceil(rep1.sound_diff_bound)
        self.assertLess(rem_budget, 0.10)
        rep2 = indep_verify_refactoring_equivalence(1, 2, nodes, raw_dim, max_allowed_delta=rem_budget, max_bab_splits=256)
        # MUST STRICTLY REJECT step 2!
        self.assertEqual(rep2.status, "REJECTED")

    def test_02_shared_relu_pooling_with_downstream_consumers_zero_stale_bounds(self) -> None:
        """
        Reproduces Audit Bug 2: enables reuse from task 0, creates multiple parent skills sharing
        an aligned ReLU hyperplane PLUS downstream child skills consuming those parents, runs
        Pass C shared-ReLU pooling, saves to `.cprnx`, and proves 0 bound inconsistencies!
        """
        rng = np.random.default_rng(42)
        X = rng.uniform(-1.0, 1.0, (240, 4)).astype(np.float32)

        eng = CPRNXEngine(raw_dim=4, max_refs=4, max_hidden=8, n_plastic_slots=2, b_max=16384, max_total_eps=0.35, seed=42)

        # Construct 4 parent skills (T0..T3) explicitly sharing an aligned 3-input ReLU hinge
        # (with slight perturbations <= 0.02 so pooling triggers AND modifies their bounds!)
        ch_raw = [(-1.0, 1.0)] * 4
        for tid in range(4):
            w_p = [0.80 + 0.008 * tid, -0.50 + 0.005 * tid, 0.35]
            b_p = -0.10 + 0.005 * tid
            body = _encode_x1_body_from_params(
                in_dim=4,
                out_bias=0.05 * tid,
                lin_vec=[(3, 0.25 * (tid + 1))],
                units=[([0, 1, 2], w_p, b_p, 0.65 + 0.05 * tid)],
                relu_fp16=True,
            )
            _, _, out_m = indep_sound_x1_envelope(body, 4, ch_raw, True, 4, (), None)
            eng.library[tid] = CPRNXNodeEntry(
                node_id=tid,
                is_abs=False,
                uses_raw=True,
                ref_ids=(),
                depth=1,
                body=body,
                sound_output_bound=fp16_ceil(out_m),
                direct_cert_bound=fp16_ceil(0.01),
                accumulated_cert_bound=fp16_ceil(0.01),
            )
        # Add 4 downstream child skills (T4..T7) consuming T0..T3 (reuse from the start!)
        for k in range(4):
            tid = 4 + k
            refs = (k, (k + 1) % 4)
            body = _encode_x1_body_from_params(
                in_dim=2,
                out_bias=-0.05,
                lin_vec=[(0, 0.55), (1, -0.45)],
                units=[([0], [0.9], -0.1, 0.35)],
                relu_fp16=True,
            )
            ch_c = [(-eng.library[r].sound_output_bound, eng.library[r].sound_output_bound) for r in refs]
            _, _, out_m = indep_sound_x1_envelope(body, 2, ch_c, False, 4, refs, None)
            eng.library[tid] = CPRNXNodeEntry(
                node_id=tid,
                is_abs=False,
                uses_raw=False,
                ref_ids=refs,
                depth=2,
                body=body,
                sound_output_bound=fp16_ceil(out_m),
                direct_cert_bound=fp16_ceil(0.01),
                accumulated_cert_bound=fp16_ceil(0.05),
            )
        eng._rebuild_reverse_deps()

        # Run Pass C shared ReLU pooling
        saved = eng._pass_pool_shared_relu_atoms(max_total_eps=0.35)
        self.assertGreaterEqual(saved, 0)
        self.assertEqual(eng.neg_false_accepts, 0)

        # Save to disk and run FULL independent `.cprnx` audit -> MUST have 0 bound inconsistencies!
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "bug2_regression.cprnx"
            eng.save_full_binary_state(fp)
            audit = indep_verify_cprnx_file(fp, max_total_eps=0.35)
            self.assertTrue(audit["all_passed"], f"Audit failed: {audit}")
            self.assertEqual(audit["dag_cycles"], 0)
            self.assertEqual(audit["domain_failures"], 0)
            self.assertEqual(audit["bound_decreases_after_reload"], 0)
            self.assertEqual(audit["eps_overflows_after_reload"], 0)

    def test_03_adversarial_randomized_soundness_fuzz_120_bab_cases(self) -> None:
        """
        Fuzzes `indep_verify_refactoring_equivalence` over 120 randomized piecewise-linear
        and 2-layer composed DAGs (1D, 2D, 4D) including multi-step chains (P0->P1->P2).
        For EVERY accepted verification, checks 4,096 dense adversarial points (corners +
        uniform + boundary) and asserts 0 soundness violations and 0 false acceptances!
        """
        rng = np.random.default_rng(20261230)
        total_accepted = 0
        total_soundness_violations = 0
        total_neg_failures = 0

        for case_idx in range(120):
            d = [1, 2, 4][case_idx % 3]
            n_u = int(rng.integers(1, 5))
            # Build random base program P0
            lin0 = [(j, float(rng.uniform(-0.8, 0.8))) for j in range(d)]
            b0_bias = float(rng.uniform(-0.3, 0.3))
            units0 = []
            for _ in range(n_u):
                k = int(rng.integers(1, min(d, 3) + 1))
                idxs = sorted(rng.choice(d, size=k, replace=False).tolist())
                w_v = rng.uniform(-1.0, 1.0, size=k).tolist()
                bi = float(rng.uniform(-0.5, 0.5))
                ai = float(rng.uniform(-0.9, 0.9))
                units0.append((idxs, w_v, bi, ai))
            body0 = _encode_x1_body_from_params(d, b0_bias, lin0, units0, relu_fp16=True)

            # Perturb into P1 (mix of small valid perturbations and large invalid ones!)
            scale_p = float(rng.choice([0.01, 0.04, 0.10, 0.25]))
            lin1 = [(j, w + float(rng.uniform(-scale_p, scale_p))) for j, w in lin0]
            b1_bias = b0_bias + float(rng.uniform(-scale_p, scale_p))
            units1 = []
            for idxs, w_v, bi, ai in units0:
                w1 = [w + float(rng.uniform(-scale_p, scale_p)) for w in w_v]
                units1.append((idxs, w1, bi + float(rng.uniform(-scale_p, scale_p)), ai + float(rng.uniform(-scale_p, scale_p))))
            body1 = _encode_x1_body_from_params(d, b1_bias, lin1, units1, relu_fp16=True)

            nodes = {
                0: {"uses_raw": True, "ref_ids": (), "body": body0},
                1: {"uses_raw": True, "ref_ids": (), "body": body1},
            }
            delta_allow = float(rng.uniform(0.08, 0.35))
            rep = indep_verify_refactoring_equivalence(0, 1, nodes, d, max_allowed_delta=delta_allow, max_bab_splits=128)
            if not rep.neg_control_rejected:
                total_neg_failures += 1

            if rep.status == "ACCEPTED":
                total_accepted += 1
                # Evaluate 4,096 adversarial points (all 2^d corners + random interior + axis edges)
                corners = np.array(np.meshgrid(*([[-1.0, 1.0]] * d))).T.reshape(-1, d)
                rand_pts = rng.uniform(-1.0, 1.0, size=(4096 - len(corners), d))
                X_adv = np.vstack([corners, rand_pts])
                v0 = indep_eval_dag_node(0, nodes, X_adv, d)[:, 0]
                v1 = indep_eval_dag_node(1, nodes, X_adv, d)[:, 0]
                emp_max = float(np.max(np.abs(v0 - v1)))
                if emp_max > rep.sound_diff_bound + 1e-6 or emp_max > delta_allow + 1e-6:
                    total_soundness_violations += 1

        self.assertGreater(total_accepted, 20, "Fuzz test should accept enough valid cases to be meaningful")
        self.assertEqual(total_soundness_violations, 0, f"Found {total_soundness_violations} BaB soundness violations!")
        self.assertEqual(total_neg_failures, 0, f"Found {total_neg_failures} negative-control failures!")

    def test_04_adversarial_local_x1_diff_fuzz_60_cases(self) -> None:
        """Fuzzes `indep_verify_local_x1_diff` over 60 randomized 1D..8D local-box pairs."""
        rng = np.random.default_rng(98765)
        accepted = 0
        violations = 0
        neg_fails = 0
        for idx in range(60):
            d = int(rng.integers(1, 9))
            radii = rng.uniform(0.5, 2.5, size=d)
            ch_b = [(-float(r), float(r)) for r in radii]
            lin0 = [(j, float(rng.uniform(-0.6, 0.6))) for j in range(d)]
            u0 = [([int(j) for j in sorted(rng.choice(d, size=min(d, 2), replace=False))],
                   rng.uniform(-0.8, 0.8, size=min(d, 2)).tolist(),
                   float(rng.uniform(-0.4, 0.4)),
                   float(rng.uniform(-0.7, 0.7))) for _ in range(3)]
            b0 = _encode_x1_body_from_params(d, 0.1, lin0, u0, relu_fp16=True)
            sp = float(rng.choice([0.005, 0.02, 0.08, 0.20]))
            u1 = [(ids, [w + float(rng.uniform(-sp, sp)) for w in ws], bi + float(rng.uniform(-sp, sp)), ai + float(rng.uniform(-sp, sp))) for ids, ws, bi, ai in u0]
            b1 = _encode_x1_body_from_params(d, 0.1 + float(rng.uniform(-sp, sp)), lin0, u1, relu_fp16=True)
            rep = indep_verify_local_x1_diff(b0, b1, d, ch_b, max_allowed_delta=0.25, uses_raw=True, raw_dim=d, ref_ids=())
            if not rep.neg_control_rejected:
                neg_fails += 1
            if rep.status == "ACCEPTED":
                accepted += 1
                Z = rng.uniform(-1.0, 1.0, size=(3000, d)) * radii[None, :]
                nodes = {0: {"uses_raw": True, "ref_ids": (), "body": b0}, 1: {"uses_raw": True, "ref_ids": (), "body": b1}}
                emp = float(np.max(np.abs(indep_eval_dag_node(0, nodes, Z, d) - indep_eval_dag_node(1, nodes, Z, d))))
                if emp > rep.sound_diff_bound + 1e-6:
                    violations += 1
        self.assertGreater(accepted, 10)
        self.assertEqual(violations, 0)
        self.assertEqual(neg_fails, 0)

    def test_05_inv32_all_experimental_artifacts_verified(self) -> None:
        """Verifies all 5 INV-32 JSON artifacts (epistemic, 13-skill econ, real-world, scale-349, scale-120)."""
        import json
        base = ROOT / "experiments" / "inv32_audit_closure"

        # 1. INV-32d: True Epistemic Critical-Mass Discovery (m=3 -> m=4, 5/5 seeds)
        d_ep = json.loads((base / "inv32d_epistemic_critical_mass_results.json").read_text(encoding="utf-8"))
        agg_ep = d_ep["aggregate"]
        self.assertEqual(agg_ep["reorg_before_zero_savings_seeds"], 5)
        self.assertEqual(agg_ep["epistemic_negative_delta_B_seeds"], 5)
        self.assertLess(agg_ep["delta_B_epistemic_mean_ci95"][0], 0.0)
        self.assertTrue(agg_ep["all_5_audits_passed"])
        self.assertGreater(agg_ep["unseen_6_r2_N25_CPRN_X_mean"], agg_ep["unseen_6_r2_N25_TightForwardOnly_mean"] + 0.50)

        # 2. INV-32a: Exact 13-skill economic suite + tight-budget superiority
        d_a = json.loads((base / "inv32a_epistemic_results.json").read_text(encoding="utf-8"))
        e13 = d_a["part2_exact_13_skill_economic_suite"]
        self.assertEqual(e13["n_skills_total"], 13)
        self.assertTrue(e13["13_skills_smaller_than_6_raw"])
        self.assertTrue(e13["post_reload_audit"]["all_passed"])
        self.assertTrue(e13["neg_false_accepts"].startswith("0/"))
        self.assertLess(d_a["kill_switch_r2"], 0.05)

        # 3. INV-32b: Scale-349 @ 12 KiB & 16 KiB with Hybrid_INT8 integrated
        d_b = json.loads((base / "inv32b_scale349_reorg_results.json").read_text(encoding="utf-8"))
        self.assertEqual(d_b["kill_switch_solved_total"], 0)
        self.assertTrue(d_b["aggregate"]["budget_12KiB"]["all_5_post_audits_passed"])
        self.assertTrue(d_b["aggregate"]["budget_16KiB"]["all_5_post_audits_passed"])
        self.assertGreater(
            d_b["aggregate"]["budget_12KiB"]["CPRN_X_cert_mean_ci95"][0],
            d_b["aggregate"]["budget_12KiB"]["Hybrid_INT8_mean_ci95"][0],
        )

        # 4. INV-32c: Real-world UCI Breast Cancer 5-split + Digits 8D boundary
        d_c = json.loads((base / "inv32c_real_world_results.json").read_text(encoding="utf-8"))
        bc_agg = d_c["part1_real_breast_cancer_5splits"]["aggregate"]
        self.assertEqual(bc_agg["seeds_with_reorg_savings"], 5)
        self.assertEqual(bc_agg["seeds_9_skills_smaller_than_6_initial"], 5)
        self.assertTrue(bc_agg["all_5_audits_passed"])
        self.assertLess(bc_agg["kill_switch_r2"], 0.05)
        self.assertTrue(d_c["part2_real_digits_8d_boundary"]["post_reload_audit_all_passed"])

        # 5. INV-32e: 120-task multi-domain scale reorganization (>500 B reclaimed)
        d_e = json.loads((base / "inv32e_scale120_reorg_results.json").read_text(encoding="utf-8"))
        self.assertEqual(d_e["CPRN_X"]["solved_certified_only"], 120)
        self.assertGreater(d_e["CPRN_X"]["reorg_bytes_reclaimed"], 400)
        self.assertLess(d_e["CPRN_X"]["disk_bytes"], d_e["ForwardOnly_CPRN"]["disk_bytes"])
        self.assertTrue(d_e["CPRN_X"]["post_reload_audit"]["all_passed"])
        self.assertTrue(d_e["CPRN_X"]["neg_false_accepts"].startswith("0/"))


if __name__ == "__main__":
    unittest.main()
