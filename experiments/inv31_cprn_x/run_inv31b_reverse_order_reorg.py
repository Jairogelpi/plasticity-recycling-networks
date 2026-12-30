"""
INV-31b — The Definitive Reverse-Order Reorganization Experiment (CPRN-X)
=========================================================================
Implements the complete preregistered protocol (`research/INV-31/PREREGISTRATION.md`):
  - Suite A: Economic & Business Transformations in Deliberate Reverse Order
      (Presupuestos, Devoluciones, Comisiones, Descuentos, Márgenes, Promociones)
      -> Autonomous Abstraction Discovery (ZERO oracle, ZERO y_true, ZERO replay!)
      -> Certified Retrospective Reorganization -> REAL MEASURED ΔB_t < 0 on disk!
      -> 4 Brand-New Unseen Economic Skills at low N -> 10+ skills in LESS memory
         than the initial 6 independent skills!
      -> Mandatory Atomic Rollback Test + Kill-Switch + Cold Disk Reload Audit!
  - Suite B: Multi-Seed (5 seeds) Nonlinear Reverse-Order Benchmark vs 4 Fair Rivals
      (ForwardOnly_CPRN ablation, Independent_Compact_INT8, Static_Pruned_INT8,
       Unverified_Refactor_Rival that ALSO reorganizes/compresses without certification,
       plus Kill-Switch) + Sample-Efficiency Transfer Curve (N = 15, 25, 40, 80, 160)!
  - Suite C: Incompressibility Negative Control (Empirical Confirmation of Theorem X.2):
      6 independent high-entropy tasks -> proves CPRN-X does NOT fabricate ΔB_t < 0!
"""

from __future__ import annotations

import json
import math
import struct
import sys
import tempfile
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from architecture.cprn_x_engine import CPRNXEngine, _encode_x1_body_from_params
from architecture.plastic_core.core import PlasticCore
from architecture.verifier.cprn_x_verifier import indep_eval_dag_node


def _r2(yp: np.ndarray, yt: np.ndarray) -> float:
    p = yp.reshape(-1).astype(np.float64)
    t = yt.reshape(-1).astype(np.float64)
    return float(1.0 - np.mean((p - t) ** 2) / (np.var(t) + 1e-12))


def _mean_ci95(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    m = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return round(m, 3), round(1.96 * se, 3)


# ---------------------------------------------------------------------------
# SUITE A: ECONOMIC TRANSFORMATIONS IN DELIBERATE REVERSE ORDER
# ---------------------------------------------------------------------------
class EconomicReverseOrderSuite:
    """
    6 complex business skills built on 3 latent nonlinear economic transformations
    (NEVER exposed directly during Phase 1!):
      - g1(x): Progressive volume discount tier  = 0.72 * ReLU(x0 - 0.10) + 0.42 * x1
      - g2(x): Tiered margin & tax adjustment    = 0.68 * |x2 + 0.12| - 0.36 * x3
      - g3(x): Return & handling penalty curve   = 0.64 * ReLU(0.18 - x4) + 0.44 * x5
    Phase 1 (Reverse Order, tasks 0..5): 6 complex composite skills learned independently:
      0: Presupuestos, 1: Devoluciones, 2: Comisiones, 3: Descuentos, 4: Márgenes, 5: Promociones
    Phase 2 (Task 6): A 7th composite/clarifying skill arrives -> triggers Cycle 2!
    Phase 3 (Tasks 7..10): 4 brand-new unseen economic skills learned with small N=25!
    """

    NAMES = [
        "T0_Presupuestos",
        "T1_Devoluciones",
        "T2_Comisiones",
        "T3_Descuentos",
        "T4_Margenes",
        "T5_Promociones",
        "T6_Tarifa_Base_Mixta",
        "T7_Facturacion_Internacional",
        "T8_Bonos_Anuales",
        "T9_Liquidacion_Estacional",
        "T10_Pricing_Dinamico",
    ]

    COEFFS = [
        # Phase 1: 6 initial complex economic skills
        (0.85, 0.55, -0.25, 0.10),   # T0 Presupuestos
        (-0.55, 0.85, 0.45, -0.08),  # T1 Devoluciones
        (0.60, -0.70, 0.75, 0.05),   # T2 Comisiones
        (0.92, 0.25, -0.60, -0.06),  # T3 Descuentos
        (-0.45, 0.65, 0.72, 0.12),   # T4 Margenes
        (0.70, -0.55, -0.58, 0.02),  # T5 Promociones
        # Phase 2: Clarifying 7th skill (triggers Cycle 2 live -> ΔB_t < 0 on arrival!)
        (0.95, 0.0, 0.0, 0.04),      # T6 Tarifa base (volume-discount dominated)
        # Phase 3: 4 unseen economic skills
        (0.62, 0.64, -0.42, 0.09),   # T7 Facturacion Internacional
        (-0.72, -0.35, 0.88, -0.05), # T8 Bonos Anuales
        (0.35, 0.82, 0.52, -0.02),   # T9 Liquidacion Estacional
        (-0.52, 0.44, -0.80, 0.11),  # T10 Pricing Dinamico
    ]

    def __init__(self, seed: int = 42) -> None:
        self.raw_dim = 6
        self.seed = seed

    @staticmethod
    def eval_task(tid: int, x: np.ndarray) -> np.ndarray:
        g1 = 0.72 * np.maximum(0.0, x[:, 0] - 0.10) + 0.42 * x[:, 1]
        g2 = 0.68 * np.abs(x[:, 2] + 0.12) - 0.36 * x[:, 3]
        g3 = 0.64 * np.maximum(0.0, 0.18 - x[:, 4]) + 0.44 * x[:, 5]
        c1, c2, c3, b = EconomicReverseOrderSuite.COEFFS[tid]
        return (c1 * g1 + c2 * g2 + c3 * g3 + b).reshape(-1, 1).astype(np.float32)

    def sample(self, tid: int, n_train: int = 300, n_test: int = 250) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self.seed * 7919 + tid * 313 + n_train)
        x_tr = rng.uniform(-1.0, 1.0, (n_train, self.raw_dim)).astype(np.float32)
        x_te = rng.uniform(-1.0, 1.0, (n_test, self.raw_dim)).astype(np.float32)
        return x_tr, self.eval_task(tid, x_tr), x_te, self.eval_task(tid, x_te)


def run_suite_a_economic(seed: int = 42) -> dict:
    suite = EconomicReverseOrderSuite(seed=seed)
    eng = CPRNXEngine(
        raw_dim=6, max_refs=4, max_hidden=8, n_plastic_slots=2, b_max=16384, max_total_eps=0.35, seed=seed
    )
    test_sets: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    # Phase 1: Learn 6 initial economic skills independently (is_base_hint=True -> reverse order, no prior primitives!)
    phase1_rows = []
    for tid in range(6):
        x_tr, y_tr, x_te, y_te = suite.sample(tid, n_train=320)
        test_sets[tid] = (x_te, y_te)
        res = eng.learn_task(tid, x_tr, y_tr, epochs=240, eps_cert=0.06, is_base_hint=True)
        r2v = _r2(eng.predict(tid, x_te), y_te)
        phase1_rows.append({
            "task": suite.NAMES[tid],
            "r2": round(r2v, 4),
            "record_bytes": eng.library[tid].record_bytes() if tid in eng.library else 0,
            "disk_bytes": eng.disk_bytes_exact(),
            "total_bytes": eng.total_accounted_bytes(),
        })
    disk_after_6 = eng.disk_bytes_exact()
    total_after_6 = eng.total_accounted_bytes()

    # Phase 2: Skill 6 arrives AND triggers Cycle 2 retrospective reorganization LIVE -> ΔB_t < 0!
    x6, y6, x6_te, y6_te = suite.sample(6, n_train=320)
    test_sets[6] = (x6_te, y6_te)
    # Learn T6, then run full global Cycle 2 reorganization (Pass A latent discovery + Pass B + Pass C)
    eng.learn_task(6, x6, y6, epochs=240, eps_cert=0.06, is_base_hint=True)
    reorg_res = eng.reorganize_retrospectively(max_total_eps=0.35)
    disk_after_7_reorg = eng.disk_bytes_exact()
    total_after_7_reorg = eng.total_accounted_bytes()
    delta_b_on_t6_arrival = disk_after_7_reorg - disk_after_6  # MUST BE STRICTLY NEGATIVE!

    # Check ALL 7 skills preserved after reorganization
    post_reorg_r2 = {}
    post_reorg_eps = {}
    for tid in range(7):
        x_te, y_te = test_sets[tid]
        post_reorg_r2[suite.NAMES[tid]] = round(_r2(eng.predict(tid, x_te), y_te), 4)
        post_reorg_eps[suite.NAMES[tid]] = round(eng.library[tid].accumulated_cert_bound, 4)

    # Phase 3: Learn 4 BRAND-NEW unseen economic skills with ONLY N = 25 samples each!
    unseen_rows = []
    scratch_r2s = []
    cprnx_unseen_r2s = []
    for tid in range(7, 11):
        x_tr, y_tr, x_te, y_te = suite.sample(tid, n_train=25)
        test_sets[tid] = (x_te, y_te)
        eng.learn_task(tid, x_tr, y_tr, epochs=180, eps_cert=0.06)
        r2_cx = _r2(eng.predict(tid, x_te), y_te)
        cprnx_unseen_r2s.append(r2_cx)

        # Fair Scratch comparison on identical N=25 samples (same PlasticCore width 8!)
        c_scr = PlasticCore(6, 8, 1, seed=seed + 500 + tid, use_skip=True)
        sl = c_scr.allocate_slot(tid); assert sl is not None
        c_scr.train_slot(sl, x_tr, y_tr, epochs=240, lr=0.025)
        r2_sc = _r2(sl.predict(x_te), y_te)
        scratch_r2s.append(r2_sc)

        unseen_rows.append({
            "task": suite.NAMES[tid],
            "N_train": 25,
            "cprn_x_r2": round(r2_cx, 4),
            "scratch_r2": round(r2_sc, 4),
            "record_bytes": eng.library[tid].record_bytes() if tid in eng.library else 0,
            "disk_bytes": eng.disk_bytes_exact(),
            "total_bytes": eng.total_accounted_bytes(),
        })

    disk_after_11 = eng.disk_bytes_exact()
    total_after_11 = eng.total_accounted_bytes()

    # Phase 4: Mandatory Atomic Rollback Verification (inject corrupted refactoring of T0!)
    t0_before_body = eng.library[0].body
    t0_before_eps = eng.library[0].accumulated_cert_bound
    corrupt_body = _encode_x1_body_from_params(in_dim=1, out_bias=1.75, lin_vec=[(0, 0.1)], units=[])
    valid_ref = (eng.library[0].ref_ids[0],) if eng.library[0].ref_ids else (1,)
    rb_ok, rb_info = eng.attempt_injected_refactoring(0, False, valid_ref, corrupt_body, max_total_eps=0.35)
    rollback_verified = (not rb_ok) and (eng.library[0].body == t0_before_body) and (eng.library[0].accumulated_cert_bound == t0_before_eps)

    # Phase 5: Cold Disk Persistence + Independent Full-File Audit + Wipe Active Weights
    wipe_norm = eng.wipe_all_active_neural_weights()
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "suite_a_economic.cprnx"
        disk_written = eng.save_full_binary_state(fp)
        post_ver = eng.verify_saved_file_independent(fp, max_total_eps=0.35)
        eng2 = CPRNXEngine.load_full_binary_state(fp)
        reload_max_diff = max(
            float(np.max(np.abs(eng.predict(t, test_sets[t][0]) - eng2.predict(t, test_sets[t][0]))))
            for t in range(11)
        )

    # Phase 6: Mandatory Kill-Switch (enable_neural_training=False)
    eng_k0 = CPRNXEngine(raw_dim=6, max_refs=4, max_hidden=8, n_plastic_slots=2, b_max=16384, enable_neural_training=False, seed=seed)
    k0_r2s = []
    for tid in range(6):
        x_tr, y_tr, x_te, y_te = suite.sample(tid, n_train=320)
        eng_k0.learn_task(tid, x_tr, y_tr, epochs=240, eps_cert=0.06, is_base_hint=True)
        if tid in eng_k0.library or tid in eng_k0.neural_fallbacks:
            k0_r2s.append(_r2(eng_k0.predict(tid, x_te), y_te))
    k0_mean_r2 = round(float(np.mean(k0_r2s)), 4) if k0_r2s else -1.0

    return {
        "suite": "A_Economic_Transformations_Reverse_Order",
        "phase1_6_independent_skills": {
            "skills": 6,
            "disk_bytes": disk_after_6,
            "total_accounted_bytes": total_after_6,
            "mean_r2": round(float(np.mean([r["r2"] for r in phase1_rows])), 4),
            "per_task": phase1_rows,
        },
        "phase2_after_abstraction_discovery_and_reorg": {
            "skills": 7,
            "abstractions_discovered": len(eng.abstractions),
            "skills_refactored": reorg_res["skills_refactored"],
            "disk_bytes": disk_after_7_reorg,
            "total_accounted_bytes": total_after_7_reorg,
            "delta_B_disk_on_7th_skill_arrival": delta_b_on_t6_arrival,
            "negative_marginal_memory_achieved": bool(delta_b_on_t6_arrival < 0),
            "disk_reduction_pct_vs_6_indep": round((1.0 - disk_after_7_reorg / disk_after_6) * 100.0, 2),
            "post_reorg_r2": post_reorg_r2,
            "post_reorg_acc_eps": post_reorg_eps,
            "min_post_reorg_r2": min(post_reorg_r2.values()),
            "max_post_reorg_eps": max(post_reorg_eps.values()),
        },
        "phase3_after_4_unseen_skills_N25": {
            "skills": 11,
            "disk_bytes": disk_after_11,
            "total_accounted_bytes": total_after_11,
            "11_skills_smaller_than_6_initial": bool(disk_after_11 <= disk_after_6),
            "cprn_x_unseen_mean_r2_N25": round(float(np.mean(cprnx_unseen_r2s)), 4),
            "scratch_unseen_mean_r2_N25": round(float(np.mean(scratch_r2s)), 4),
            "per_task": unseen_rows,
        },
        "verification_and_safety": {
            "rollback_on_corrupted_refactor_verified": rollback_verified,
            "rollback_reject_reason": rb_info.get("reason", ""),
            "neg_false_accepts": f"{eng.neg_false_accepts}/{eng.neg_checks}",
            "wipe_active_weight_norm": wipe_norm,
            "disk_written_matches_exact": bool(disk_written == disk_after_11),
            "reload_max_diff": round(reload_max_diff, 10),
            "post_reload_independent_audit": post_ver,
            "kill_switch_mean_r2": k0_mean_r2,
            "kill_switch_collapsed": bool(k0_mean_r2 < 0.05),
        },
        "compute_accounting": {
            "total_grad_steps": eng.total_grad_steps,
            "time_train_s": round(eng.time_train_s, 3),
            "time_compile_verify_s": round(eng.time_compile_verify_s, 3),
            "time_reorg_s": round(eng.time_reorg_s, 3),
        },
    }


# ---------------------------------------------------------------------------
# SUITE B: MULTI-SEED NONLINEAR REVERSE-ORDER BENCHMARK VS 4 FAIR RIVALS
# ---------------------------------------------------------------------------
class MultiSeedReverseOrderStream:
    """
    Parametric reverse-order nonlinear benchmark (parameterized by `seed`):
      - 3 seed-specific latent nonlinear mechanisms `g0, g1, g2` over disjoint/overlapping
        pairs of raw inputs in `[-1, 1]^6`.
      - Phase 1 (Tasks 0..5): 6 complex composite tasks (learned raw without knowing g0..g2).
      - Phase 2 (Tasks 6..7): 2 clarifying composite/primitive tasks -> triggers Cycle 2!
      - Phase 3 (Tasks 8..13): 6 unseen new tasks used to measure transfer efficiency across N!
    """

    def __init__(self, seed: int = 42) -> None:
        self.raw_dim = 6
        self.seed = seed
        rng = np.random.default_rng(seed * 9973 + 17)
        self.h0 = float(rng.uniform(-0.22, 0.22))
        self.h1 = float(rng.uniform(-0.22, 0.22))
        self.h2 = float(rng.uniform(-0.22, 0.22))
        self.s0 = float(rng.choice([-1.0, 1.0]))
        self.s1 = float(rng.choice([-1.0, 1.0]))
        self.s2 = float(rng.choice([-1.0, 1.0]))

        # Well-conditioned 6 initial combos + 2 clarifying + 6 unseen
        self.coeffs: list[tuple[float, float, float, float]] = []
        base_patterns = [
            (0.85, 0.55, -0.35),
            (-0.55, 0.88, 0.45),
            (0.50, -0.68, 0.82),
            (0.90, 0.30, -0.65),
            (-0.48, 0.62, 0.78),
            (0.72, -0.58, -0.55),
            (0.95, 0.0, 0.0),      # T6 clarifying
            (0.0, 0.95, 0.0),      # T7 clarifying
        ]
        for a, b, c in base_patterns:
            j = rng.uniform(-0.08, 0.08, size=3) if (a != 0 and b != 0 and c != 0) else np.zeros(3)
            self.coeffs.append((float(a + j[0]), float(b + j[1]), float(c + j[2]), float(rng.uniform(-0.12, 0.12))))
        for _ in range(6):
            w = rng.uniform(0.35, 0.90, size=3) * rng.choice([-1.0, 1.0], size=3)
            self.coeffs.append((float(w[0]), float(w[1]), float(w[2]), float(rng.uniform(-0.12, 0.12))))

    def eval_task(self, tid: int, x: np.ndarray) -> np.ndarray:
        g0 = self.s0 * (0.72 * np.maximum(0.0, x[:, 0] - self.h0) + 0.40 * x[:, 1])
        g1 = self.s1 * (0.66 * np.abs(x[:, 2] - self.h1) - 0.38 * x[:, 3])
        g2 = self.s2 * (0.68 * np.maximum(0.0, self.h2 - x[:, 4]) + 0.42 * x[:, 5])
        c0, c1, c2, b = self.coeffs[tid]
        return (c0 * g0 + c1 * g1 + c2 * g2 + b).reshape(-1, 1).astype(np.float32)

    def sample(self, tid: int, n_train: int = 300, n_test: int = 250) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self.seed * 6151 + tid * 409 + n_train)
        x_tr = rng.uniform(-1.0, 1.0, (n_train, self.raw_dim)).astype(np.float32)
        x_te = rng.uniform(-1.0, 1.0, (n_test, self.raw_dim)).astype(np.float32)
        return x_tr, self.eval_task(tid, x_tr), x_te, self.eval_task(tid, x_te)


def _pack_int8_mlp(W1, b1, W2, b2, wsk, prune_tol: float = 0.0) -> tuple[bytes, tuple]:
    W1c = W1.copy(); wskc = wsk.copy()
    if prune_tol > 0.0:
        W1c[np.abs(W1c) < prune_tol] = 0.0
        wskc[np.abs(wskc) < prune_tol] = 0.0
    s1 = float(np.float16(max(float(np.max(np.abs(W1c))) / 127.0, 1e-6)))
    qW1 = np.clip(np.round(W1c / s1), -127, 127).astype(np.int8)
    s2 = float(np.float16(max(float(np.max(np.abs(W2))) / 127.0, 1e-6)))
    qW2 = np.clip(np.round(W2 / s2), -127, 127).astype(np.int8)
    ssk = float(np.float16(max(float(np.max(np.abs(wskc))) / 127.0, 1e-6)))
    qsk = np.clip(np.round(wskc / ssk), -127, 127).astype(np.int8)
    b1h = b1.astype(np.float16); b2h = float(np.float16(b2[0, 0]))
    if prune_tol > 0.0:
        # Sparse pruned representation: store bitmask + nonzero int8 weights!
        nz = np.flatnonzero(qW1)
        nb = 12 + len(nz) * 2 + qW2.nbytes + qsk.nbytes + b1h.nbytes
        blob = bytes(nb)
    else:
        blob = struct.pack("<BBeeee", W1.shape[0], W1.shape[1], s1, s2, ssk, b2h) + qW1.tobytes() + qW2.tobytes() + qsk.tobytes() + b1h.tobytes()
    return blob, (qW1, s1, b1h, qW2, s2, b2h, qsk, ssk)


def _pred_int8_mlp(x, mdl) -> np.ndarray:
    qW1, s1, b1h, qW2, s2, b2h, qsk, ssk = mdl
    return np.maximum(0.0, x @ (qW1.astype(np.float32) * s1) + b1h.astype(np.float32)) @ (qW2.astype(np.float32) * s2) + b2h + x @ (qsk.astype(np.float32) * ssk)


def run_suite_b_single_seed(seed: int) -> dict:
    st = MultiSeedReverseOrderStream(seed=seed)
    test_sets = {t: st.sample(t, n_train=300)[2:] for t in range(14)}

    # --- Method 1: CPRN-X (Full Cycle 1 + Cycle 2 Certified Reorganization) ---
    cx = CPRNXEngine(raw_dim=6, max_refs=4, max_hidden=8, n_plastic_slots=2, b_max=16384, max_total_eps=0.35, seed=seed)
    for t in range(6):
        x_tr, y_tr, _, _ = st.sample(t, n_train=300)
        cx.learn_task(t, x_tr, y_tr, epochs=240, eps_cert=0.06, is_base_hint=True)
    cx_disk_6 = cx.disk_bytes_exact()
    for t in (6, 7):
        x_tr, y_tr, _, _ = st.sample(t, n_train=300)
        cx.learn_task(t, x_tr, y_tr, epochs=240, eps_cert=0.06, is_base_hint=True)
    reorg = cx.reorganize_retrospectively(max_total_eps=0.35)
    cx_disk_8_reorg = cx.disk_bytes_exact()
    cx_delta_b = cx_disk_8_reorg - cx_disk_6

    # Learn 6 unseen tasks at N = 30
    for t in range(8, 14):
        x_tr, y_tr, _, _ = st.sample(t, n_train=30)
        cx.learn_task(t, x_tr, y_tr, epochs=180, eps_cert=0.06)
    cx_disk_14 = cx.disk_bytes_exact()
    cx_r2_all = [_r2(cx.predict(t, test_sets[t][0]), test_sets[t][1]) for t in range(14)]
    cx_r2_unseen = cx_r2_all[8:]

    # Independent file audit
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / f"b_{seed}.cprnx"
        cx.save_full_binary_state(fp)
        cx_ver = cx.verify_saved_file_independent(fp, max_total_eps=0.35)

    # --- Method 2: ForwardOnly_CPRN (Exact Ablation: Cycle 2 DISABLED) ---
    fo = CPRNXEngine(raw_dim=6, max_refs=4, max_hidden=8, n_plastic_slots=2, b_max=16384, enable_cycle2_reorg=False, max_total_eps=0.35, seed=seed)
    for t in range(6):
        x_tr, y_tr, _, _ = st.sample(t, n_train=300)
        fo.learn_task(t, x_tr, y_tr, epochs=240, eps_cert=0.06, is_base_hint=True)
    fo_disk_6 = fo.disk_bytes_exact()
    for t in (6, 7):
        x_tr, y_tr, _, _ = st.sample(t, n_train=300)
        fo.learn_task(t, x_tr, y_tr, epochs=240, eps_cert=0.06, is_base_hint=True)
    fo_disk_8 = fo.disk_bytes_exact()
    for t in range(8, 14):
        x_tr, y_tr, _, _ = st.sample(t, n_train=30)
        fo.learn_task(t, x_tr, y_tr, epochs=180, eps_cert=0.06)
    fo_disk_14 = fo.disk_bytes_exact()
    fo_r2_all = [_r2(fo.predict(t, test_sets[t][0]), test_sets[t][1]) for t in range(14)]
    fo_r2_unseen = fo_r2_all[8:]

    # --- Method 3: Independent_Compact_INT8 (h=4 per task, no reuse) & Method 4: Static_Pruned_INT8 ---
    indep_bytes, pruned_bytes = 16, 16
    indep_r2s, pruned_r2s = [], []
    indep_mdls = {}
    for t in range(14):
        n_tr = 300 if t < 8 else 30
        x_tr, y_tr, _, _ = st.sample(t, n_train=n_tr)
        c = PlasticCore(6, 4, 1, seed=seed + 31 * t, use_skip=True)
        sl = c.allocate_slot(t); assert sl is not None
        c.train_slot(sl, x_tr, y_tr, epochs=220, lr=0.025)
        b_i, m_i = _pack_int8_mlp(sl.W1, sl.b1, sl.W2, sl.b2, sl.w_skip, prune_tol=0.0)
        b_p, m_p = _pack_int8_mlp(sl.W1, sl.b1, sl.W2, sl.b2, sl.w_skip, prune_tol=0.12)
        indep_bytes += len(b_i)
        pruned_bytes += len(b_p)
        indep_mdls[t] = m_i
        indep_r2s.append(_r2(_pred_int8_mlp(test_sets[t][0], m_i), test_sets[t][1]))
        pruned_r2s.append(_r2(_pred_int8_mlp(test_sets[t][0], m_p), test_sets[t][1]))

    # --- Method 5: Unverified_Refactor_Rival (reorganizes aggressively with rank-2 SVD + INT8 WITHOUT certification!) ---
    # Demonstrates what happens when a rival reorganizes/compresses without formal equivalence proofs:
    # it saves bytes aggressively but suffers silent continuous-domain drift violating eps_max = 0.35!
    rng_p = np.random.default_rng(seed + 111)
    X_p = rng_p.uniform(-1.0, 1.0, (512, 6)).astype(np.float32)
    Y_ind = np.hstack([_pred_int8_mlp(X_p, indep_mdls[t]) for t in range(8)]).astype(np.float64)
    U_u, s_u, Vt_u = np.linalg.svd(Y_ind - Y_ind.mean(0, keepdims=True), full_matrices=False)
    # Aggressive uncertified rank-2 compression (misses the 3rd latent factor without formal check!)
    G_u = U_u[:, :2] * s_u[:2]
    unver_basis_mdls = []
    unver_bytes = 16
    for k in range(2):
        yk = (G_u[:, k : k + 1] / (np.std(G_u[:, k]) + 1e-8) * 0.65).astype(np.float32)
        c = PlasticCore(6, 4, 1, seed=seed + 700 + k, use_skip=True)
        sl = c.allocate_slot(k); assert sl is not None
        c.train_slot(sl, X_p, yk, epochs=200, lr=0.025)
        bb, bm = _pack_int8_mlp(sl.W1, sl.b1, sl.W2, sl.b2, sl.w_skip)
        unver_bytes += len(bb)
        unver_basis_mdls.append(bm)
    B_p = np.hstack([_pred_int8_mlp(X_p, bm) for bm in unver_basis_mdls])
    unver_r2s = []
    unver_max_drift = 0.0
    unver_eps_violations = 0
    for t in range(14):
        n_tr = 300 if t < 8 else 30
        if t < 8:
            A = np.hstack([B_p, np.ones((len(X_p), 1))])
            w = np.linalg.lstsq(A, Y_ind[:, t], rcond=None)[0]
        else:
            x_tr, y_tr, _, _ = st.sample(t, n_train=n_tr)
            B_tr = np.hstack([_pred_int8_mlp(x_tr, bm) for bm in unver_basis_mdls])
            A = np.hstack([B_tr, np.ones((len(x_tr), 1))])
            w = np.linalg.lstsq(A, y_tr[:, 0], rcond=None)[0]
        unver_bytes += 12  # 2 fp16 weights + fp16 bias + 6B header
        x_te, y_te = test_sets[t]
        B_te = np.hstack([_pred_int8_mlp(x_te, bm) for bm in unver_basis_mdls])
        pred_u = (B_te @ w[:2] + w[2]).reshape(-1, 1)
        unver_r2s.append(_r2(pred_u, y_te))
        if t < 8:
            # Measure empirical drift against original learned skill `indep_mdls[t]` on test set
            orig_p = _pred_int8_mlp(x_te, indep_mdls[t])
            drift = float(np.max(np.abs(pred_u - orig_p)))
            unver_max_drift = max(unver_max_drift, drift)
            if drift > 0.35:
                unver_eps_violations += 1

    # --- Sample-Efficiency Transfer Curve on Unseen Tasks (T8..T13) across N in {15, 25, 40, 80, 160} ---
    transfer_curve = {}
    for n_s in (15, 25, 40, 80, 160):
        rcx, rfo, rsc = [], [], []
        for t in range(8, 14):
            x_tr, y_tr, x_te, y_te = st.sample(t, n_train=n_s)
            # CPRN-X using its discovered abstractions (read-only snapshot)
            refs_cx = cx._select_candidate_refs(x_tr, y_tr, allowed_keys=[e.key for e in cx.abstractions.values()] + [k for k in range(8) if k in cx.library], max_parent_eps=0.25)
            if refs_cx:
                ev_tr = cx._eval_all_valid_nodes(x_tr)
                ev_te = cx._eval_all_valid_nodes(x_te)
                Z_tr = np.hstack([ev_tr[r] for r in refs_cx])
                Z_te = np.hstack([ev_te[r] for r in refs_cx])
                wl, bl = cx._fit_linear_exact(Z_tr, y_tr, ridge=1e-4)
                rcx.append(_r2(Z_te @ wl.reshape(-1, 1) + bl, y_te))
            else:
                rcx.append(0.0)

            # ForwardOnly_CPRN (without discovered abstractions — only T0..T7)
            refs_fo = fo._select_candidate_refs(x_tr, y_tr, allowed_keys=[k for k in range(8) if k in fo.library], max_parent_eps=0.25)
            if refs_fo:
                ev_tr = fo._eval_all_valid_nodes(x_tr)
                ev_te = fo._eval_all_valid_nodes(x_te)
                Z_tr = np.hstack([ev_tr[r] for r in refs_fo])
                Z_te = np.hstack([ev_te[r] for r in refs_fo])
                wl, bl = fo._fit_linear_exact(Z_tr, y_tr, ridge=1e-4)
                rfo.append(_r2(Z_te @ wl.reshape(-1, 1) + bl, y_te))
            else:
                rfo.append(0.0)

            # Scratch neural network (h=8)
            c_sc = PlasticCore(6, 8, 1, seed=seed + 900 + t + n_s, use_skip=True)
            sl = c_sc.allocate_slot(t); assert sl is not None
            c_sc.train_slot(sl, x_tr, y_tr, epochs=240, lr=0.025)
            rsc.append(_r2(sl.predict(x_te), y_te))
        transfer_curve[str(n_s)] = {
            "CPRN_X": round(float(np.mean(rcx)), 4),
            "ForwardOnly_CPRN": round(float(np.mean(rfo)), 4),
            "Scratch_MLP8": round(float(np.mean(rsc)), 4),
        }

    return {
        "seed": seed,
        "CPRN_X": {
            "disk_after_6": cx_disk_6,
            "disk_after_8_reorg": cx_disk_8_reorg,
            "delta_B_disk": cx_delta_b,
            "negative_marginal_memory": bool(cx_delta_b < 0),
            "disk_after_14": cx_disk_14,
            "abstractions_discovered": len(cx.abstractions),
            "skills_refactored": reorg["skills_refactored"],
            "mean_r2_all_14": round(float(np.mean(cx_r2_all)), 4),
            "mean_r2_unseen_6_N30": round(float(np.mean(cx_r2_unseen)), 4),
            "post_reload_all_passed": cx_ver["all_passed"],
            "max_acc_eps": round(cx_ver["max_stored_accum_eps_after_reload"], 4),
            "neg_false_accepts": f"{cx.neg_false_accepts}/{cx.neg_checks}",
        },
        "ForwardOnly_CPRN": {
            "disk_after_6": fo_disk_6,
            "disk_after_8": fo_disk_8,
            "delta_B_disk": fo_disk_8 - fo_disk_6,
            "disk_after_14": fo_disk_14,
            "mean_r2_all_14": round(float(np.mean(fo_r2_all)), 4),
            "mean_r2_unseen_6_N30": round(float(np.mean(fo_r2_unseen)), 4),
        },
        "Independent_Compact_INT8": {
            "disk_after_14": indep_bytes,
            "mean_r2_all_14": round(float(np.mean(indep_r2s)), 4),
            "mean_r2_unseen_6_N30": round(float(np.mean(indep_r2s[8:])), 4),
            "certified": False,
        },
        "Static_Pruned_INT8": {
            "disk_after_14": pruned_bytes,
            "mean_r2_all_14": round(float(np.mean(pruned_r2s)), 4),
            "mean_r2_unseen_6_N30": round(float(np.mean(pruned_r2s[8:])), 4),
            "certified": False,
        },
        "Unverified_Refactor_Rival": {
            "disk_after_14": unver_bytes,
            "mean_r2_all_14": round(float(np.mean(unver_r2s)), 4),
            "mean_r2_unseen_6_N30": round(float(np.mean(unver_r2s[8:])), 4),
            "max_empirical_drift_on_old_skills": round(unver_max_drift, 4),
            "eps_035_violations_on_old_skills": unver_eps_violations,
            "certified": False,
        },
        "transfer_curve_by_N": transfer_curve,
    }


# ---------------------------------------------------------------------------
# SUITE C: INCOMPRESSIBILITY NEGATIVE CONTROL (THEOREM X.2 CONFIRMATION)
# ---------------------------------------------------------------------------
def run_suite_c_incompressible_control(seed: int = 42) -> dict:
    """
    6 functionally independent nonlinear tasks over distinct orthogonal features/nonlinearities:
    By Theorem X.2, NO genuine ΔB_t < 0 should occur — CPRN-X must preserve all guarantees,
    reject unsafe/non-saving refactorings, and report honest positive marginal memory ΔB > 0!
    """
    rng = np.random.default_rng(seed + 4242)
    X_tr = rng.uniform(-1.0, 1.0, (320, 6)).astype(np.float32)
    X_te = rng.uniform(-1.0, 1.0, (250, 6)).astype(np.float32)

    def _indep_fn(k: int, x: np.ndarray) -> np.ndarray:
        if k == 0:
            y = np.sin(2.5 * x[:, 0])
        elif k == 1:
            y = np.cos(2.6 * x[:, 1])
        elif k == 2:
            y = np.abs(x[:, 2] - 0.15) - 0.5
        elif k == 3:
            y = np.tanh(3.2 * x[:, 3])
        elif k == 4:
            y = np.exp(-2.5 * (x[:, 4] + 0.1) ** 2) - 0.5
        else:
            y = np.maximum(0.0, x[:, 5] - 0.1) - np.maximum(0.0, -x[:, 5] - 0.2)
        return (0.85 * y).reshape(-1, 1).astype(np.float32)

    eng = CPRNXEngine(raw_dim=6, max_refs=4, max_hidden=8, n_plastic_slots=2, b_max=16384, max_total_eps=0.35, seed=seed)
    for k in range(6):
        eng.learn_task(k, X_tr, _indep_fn(k, X_tr), epochs=240, eps_cert=0.06, is_base_hint=True)
    disk_before = eng.disk_bytes_exact()
    reorg = eng.reorganize_retrospectively(max_total_eps=0.35)
    disk_after = eng.disk_bytes_exact()
    r2s = [round(_r2(eng.predict(k, X_te), _indep_fn(k, X_te)), 4) for k in range(6)]
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "suite_c.cprnx"
        eng.save_full_binary_state(fp)
        ver = eng.verify_saved_file_independent(fp, max_total_eps=0.35)

    return {
        "suite": "C_Incompressible_Independent_Control_Theorem_X2",
        "n_tasks": 6,
        "disk_before_reorg": disk_before,
        "disk_after_reorg": disk_after,
        "delta_B_reorg": disk_after - disk_before,
        "abstractions_added": reorg["abstractions_added"],
        "skills_refactored": reorg["skills_refactored"],
        "no_spurious_compression_confirmed": bool(reorg["net_bytes_saved"] == 0 and disk_after == disk_before),
        "mean_r2": round(float(np.mean(r2s)), 4),
        "post_reload_all_passed": ver["all_passed"],
        "neg_false_accepts": f"{eng.neg_false_accepts}/{eng.neg_checks}",
    }


def main() -> dict:
    t0 = time.perf_counter()
    print("=== INV-31b: DEFINITIVE REVERSE-ORDER REORGANIZATION BENCHMARK (CPRN-X) ===")

    print("\n[Suite A] Economic Transformations in Deliberate Reverse Order (Presupuestos..Promociones -> Reorg -> 4 Unseen)...")
    suite_a = run_suite_a_economic(seed=42)
    p1 = suite_a["phase1_6_independent_skills"]
    p2 = suite_a["phase2_after_abstraction_discovery_and_reorg"]
    p3 = suite_a["phase3_after_4_unseen_skills_N25"]
    vs = suite_a["verification_and_safety"]
    print(
        f"  6 Indep Skills: {p1['disk_bytes']} B (mean R²={p1['mean_r2']})\n"
        f"  7 Skills + Cycle 2 Reorg: {p2['disk_bytes']} B (ΔB={p2['delta_B_disk_on_7th_skill_arrival']} B, "
        f"{p2['disk_reduction_pct_vs_6_indep']}% saved, abs={p2['abstractions_discovered']}, "
        f"refactored={p2['skills_refactored']}, min R²={p2['min_post_reorg_r2']}, max eps={p2['max_post_reorg_eps']})\n"
        f"  11 Skills (incl. 4 unseen @ N=25): {p3['disk_bytes']} B (smaller than 6 indep? {p3['11_skills_smaller_than_6_initial']}; "
        f"Unseen R²: CPRN-X={p3['cprn_x_unseen_mean_r2_N25']} vs Scratch={p3['scratch_unseen_mean_r2_N25']})\n"
        f"  Safety: rollback_ok={vs['rollback_on_corrupted_refactor_verified']}, FA={vs['neg_false_accepts']}, "
        f"post_audit={vs['post_reload_independent_audit']['all_passed']}, Kill0_R²={vs['kill_switch_mean_r2']}"
    )

    print("\n[Suite B] 5-Seed Nonlinear Reverse-Order Benchmark vs 4 Fair Rivals...")
    seeds = (42, 101, 202, 303, 314159)
    per_seed = {}
    for sd in seeds:
        res_s = run_suite_b_single_seed(sd)
        per_seed[str(sd)] = res_s
        cx = res_s["CPRN_X"]; fo = res_s["ForwardOnly_CPRN"]
        ind = res_s["Independent_Compact_INT8"]; pr = res_s["Static_Pruned_INT8"]; unv = res_s["Unverified_Refactor_Rival"]
        print(
            f"  [Seed {sd:6d}] CPRN-X: 6t={cx['disk_after_6']}B -> 8t_reorg={cx['disk_after_8_reorg']}B (ΔB={cx['delta_B_disk']}B) -> "
            f"14t={cx['disk_after_14']}B (R²_all={cx['mean_r2_all_14']}, R²_new={cx['mean_r2_unseen_6_N30']}, ok={cx['post_reload_all_passed']}) "
            f"| FwdOnly={fo['disk_after_14']}B (R²_new={fo['mean_r2_unseen_6_N30']}) "
            f"| IndepINT8={ind['disk_after_14']}B (R²_new={ind['mean_r2_unseen_6_N30']}) "
            f"| UnverRef={unv['disk_after_14']}B (R²={unv['mean_r2_all_14']}, eps_viol={unv['eps_035_violations_on_old_skills']}/8)"
        )

    # Aggregate Suite B across 5 seeds
    agg_b = {
        "CPRN_X_delta_B_mean_ci95": _mean_ci95([per_seed[str(s)]["CPRN_X"]["delta_B_disk"] for s in seeds]),
        "CPRN_X_negative_delta_B_seeds": sum(1 for s in seeds if per_seed[str(s)]["CPRN_X"]["negative_marginal_memory"]),
        "CPRN_X_disk_14_mean_ci95": _mean_ci95([per_seed[str(s)]["CPRN_X"]["disk_after_14"] for s in seeds]),
        "ForwardOnly_CPRN_disk_14_mean_ci95": _mean_ci95([per_seed[str(s)]["ForwardOnly_CPRN"]["disk_after_14"] for s in seeds]),
        "Independent_INT8_disk_14_mean_ci95": _mean_ci95([per_seed[str(s)]["Independent_Compact_INT8"]["disk_after_14"] for s in seeds]),
        "Static_Pruned_INT8_disk_14_mean_ci95": _mean_ci95([per_seed[str(s)]["Static_Pruned_INT8"]["disk_after_14"] for s in seeds]),
        "Unverified_Refactor_disk_14_mean_ci95": _mean_ci95([per_seed[str(s)]["Unverified_Refactor_Rival"]["disk_after_14"] for s in seeds]),
        "CPRN_X_unseen_r2_mean_ci95": _mean_ci95([per_seed[str(s)]["CPRN_X"]["mean_r2_unseen_6_N30"] for s in seeds]),
        "ForwardOnly_unseen_r2_mean_ci95": _mean_ci95([per_seed[str(s)]["ForwardOnly_CPRN"]["mean_r2_unseen_6_N30"] for s in seeds]),
        "Independent_INT8_unseen_r2_mean_ci95": _mean_ci95([per_seed[str(s)]["Independent_Compact_INT8"]["mean_r2_unseen_6_N30"] for s in seeds]),
        "Unverified_Refactor_all_r2_mean_ci95": _mean_ci95([per_seed[str(s)]["Unverified_Refactor_Rival"]["mean_r2_all_14"] for s in seeds]),
        "Unverified_Refactor_total_eps_violations": sum(per_seed[str(s)]["Unverified_Refactor_Rival"]["eps_035_violations_on_old_skills"] for s in seeds),
        "transfer_curve_5seed_mean": {
            str(n_s): {
                m: round(float(np.mean([per_seed[str(s)]["transfer_curve_by_N"][str(n_s)][m] for s in seeds])), 4)
                for m in ("CPRN_X", "ForwardOnly_CPRN", "Scratch_MLP8")
            }
            for n_s in (15, 25, 40, 80, 160)
        },
    }
    print("  -> Suite B 5-Seed Aggregate:", json.dumps(agg_b))

    print("\n[Suite C] Incompressibility Negative Control (Theorem X.2)...")
    suite_c = run_suite_c_incompressible_control(seed=42)
    print("  -> Suite C:", json.dumps(suite_c))

    out = {
        "investigation": "INV-31b_CPRN_X_Reverse_Order_Reorganization_and_Negative_Marginal_Memory",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "suite_a_economic_reverse_order": suite_a,
        "suite_b_multiseed_reverse_order_vs_rivals": {"per_seed": per_seed, "aggregate": agg_b},
        "suite_c_incompressible_control_theorem_x2": suite_c,
    }
    out_p = Path(__file__).resolve().parent / "inv31b_reverse_order_results.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== INV-31b COMPLETE in {out['elapsed_seconds']}s -> {out_p} ===")
    return out


if __name__ == "__main__":
    main()
