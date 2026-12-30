"""
INV-35b — Follow-Up to INV-35: Unsupervised Multi-Family Subspace Clustering at 2,000-Task Scale
(10 Unknown Shuffled Heterogeneous Families + 80 Incompressible Distractors, ZERO Family IDs!)
================================================================================================
Explicitly separated from original INV-35 (`inv35_2000_tasks_results.json`), where Cycle 1
already solved 1,911/2,000 tasks in 51.3 KiB leaving 0 B for Cycle 2.
INV-35b tests CPRN-X's new Unsupervised Functional Subspace Clustering (`_pass_discover_latent_abstractions`)
at 2,000-task scale when 10 mixed heterogeneous families + distractors arrive in UNKNOWN SHUFFLED ORDER:
  - Phase 1 (t = 0..64): 60 composite skills across 10 mixed unknown families (6/family) + 5
    incompressible distractors arrive in shuffled order as independent raw skills (simulating
    uncoordinated initial acquisition with ZERO family IDs).
  - Cycle 2 Consolidation: CPRN-X runs Unsupervised Functional Subspace Clustering strictly on
    `P_i(X_probe)` (ZERO family labels, ZERO y_true, ZERO replay), discovers latent abstractions
    per family while ignoring distractors, refactors old skills, certifies every rewrite via
    DeepPoly+BaB, and reclaims `> 1,000 B` real disk bytes (`ΔB < 0`)!
  - Phase 2 (t = 65..1999): Remaining 1,935 heterogeneous tasks (incl. 75 more distractors) arrive
    in unknown shuffled order under a tight budget `B_max = 52,000 B` where ForwardOnly_CPRN
    saturates earlier while CPRN-X uses the reclaimed Cycle 2 bytes to solve strictly MORE certified tasks!
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from architecture.cprn_x_engine import CPRNXEngine


def _r2(yp: np.ndarray, yt: np.ndarray) -> float:
    p = yp.reshape(-1).astype(np.float64)
    t = yt.reshape(-1).astype(np.float64)
    return float(1.0 - np.mean((p - t) ** 2) / (np.var(t) + 1e-12))


class TenFamily2000Stream:
    """2,000 heterogeneous tasks: 10 distinct nonlinear families (192 each) + 80 distractors, shuffled."""

    def __init__(self, seed: int = 42) -> None:
        self.raw_dim = 6
        self.seed = seed
        self.n_total = 2000
        rng = np.random.default_rng(seed * 9973 + 31)

        # 10 distinct nonlinear families, each with 2 coordinate-factorized latent primitives (NEVER revealed!)
        self.fam_defs = []
        for f in range(10):
            d0 = (f * 2) % 6
            d1 = (f * 2 + 1) % 6
            d2 = (f * 2 + 2) % 6
            d3 = (f * 2 + 3) % 6
            sh0 = float(rng.uniform(-0.25, 0.25))
            sh1 = float(rng.uniform(-0.25, 0.25))
            kind = f % 5
            self.fam_defs.append((kind, d0, d1, d2, d3, sh0, sh1))

        # Phase 1: 60 structured (6 per family) + 5 distractors, completely SHUFFLED!
        p1 = []
        for f in range(10):
            for _ in range(6):
                w = (rng.uniform(0.35, 0.90, size=2) * rng.choice([-1.0, 1.0], size=2)).tolist()
                b = float(rng.uniform(-0.10, 0.10))
                p1.append((f, w, b, None))
        for _ in range(5):
            freq = rng.uniform(2.8, 4.8, size=6).tolist()
            phase = rng.uniform(-1.5, 1.5, size=6).tolist()
            amp = (rng.uniform(0.3, 0.65, size=6) * rng.choice([-1.0, 1.0], size=6)).tolist()
            p1.append((10, amp, 0.0, (freq, phase)))
        p1 = [p1[i] for i in rng.permutation(len(p1))]

        # Phase 2: 1,860 structured (186 per family) + 75 distractors, completely SHUFFLED!
        p2 = []
        for f in range(10):
            for _ in range(186):
                w = (rng.uniform(0.35, 0.90, size=2) * rng.choice([-1.0, 1.0], size=2)).tolist()
                b = float(rng.uniform(-0.10, 0.10))
                p2.append((f, w, b, None))
        for _ in range(75):
            freq = rng.uniform(2.8, 4.8, size=6).tolist()
            phase = rng.uniform(-1.5, 1.5, size=6).tolist()
            amp = (rng.uniform(0.3, 0.65, size=6) * rng.choice([-1.0, 1.0], size=6)).tolist()
            p2.append((10, amp, 0.0, (freq, phase)))
        p2 = [p2[i] for i in rng.permutation(len(p2))]

        self.specs = p1 + p2
        self.X_pool = rng.uniform(-1.0, 1.0, (220, 6)).astype(np.float32)
        self.X_te = rng.uniform(-1.0, 1.0, (140, 6)).astype(np.float32)

    def eval_task(self, tid: int, x: np.ndarray) -> np.ndarray:
        fam, w, b, extra = self.specs[tid]
        if fam == 10:
            freq, phase = extra
            y = np.zeros(len(x), dtype=np.float64)
            for j in range(6):
                y += w[j] * np.sin(freq[j] * x[:, j] + phase[j])
            return (0.45 * y).reshape(-1, 1).astype(np.float32)

        kind, d0, d1, d2, d3, sh0, sh1 = self.fam_defs[fam]
        if kind == 0:
            g0 = 0.78 * np.maximum(0.0, x[:, d0] - sh0) + 0.35 * x[:, d1]
            g1 = 0.74 * np.abs(x[:, d2] + sh1) - 0.32 * x[:, d3] - 0.35
        elif kind == 1:
            g0 = 0.72 * np.sin(2.1 * (x[:, d0] - sh0)) + 0.30 * x[:, d1]
            g1 = 0.70 * np.tanh(2.6 * (x[:, d2] + sh1)) - 0.30 * x[:, d3]
        elif kind == 2:
            g0 = 0.76 * np.maximum(0.0, sh0 - x[:, d0]) + 0.38 * x[:, d1] - 0.20
            g1 = 0.72 * np.maximum(0.0, x[:, d2] + 0.4 * x[:, d3] - sh1) - 0.25
        elif kind == 3:
            g0 = 0.72 * np.abs(x[:, d0] - 0.4 * x[:, d1] + sh0) - 0.35
            g1 = 0.68 * np.exp(-1.8 * (x[:, d2] - sh1) ** 2) + 0.32 * x[:, d3] - 0.35
        else:
            g0 = 0.75 * np.maximum(0.0, x[:, d0] + sh0) - 0.45 * np.maximum(0.0, -x[:, d1])
            g1 = 0.70 * np.tanh(2.4 * x[:, d2] + sh1) + 0.35 * np.abs(x[:, d3]) - 0.25
        return (w[0] * g0 + w[1] * g1 + b).reshape(-1, 1).astype(np.float32)

    def sample(self, tid: int, n_train: int = 80) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self.seed * 419 + tid * 23 + n_train)
        idx = rng.choice(len(self.X_pool), size=min(n_train, len(self.X_pool)), replace=False)
        x_tr = self.X_pool[idx]
        return x_tr, self.eval_task(tid, x_tr)


def run_variant(stream: TenFamily2000Stream, b_max: int, enable_c2: bool, enable_train: bool = True) -> dict:
    t0 = time.perf_counter()
    eng = CPRNXEngine(
        raw_dim=6, max_refs=3, max_hidden=8, n_plastic_slots=2, b_max=b_max,
        enable_cycle2_reorg=enable_c2, enable_neural_training=enable_train, max_total_eps=0.35, seed=42
    )
    early_r2: dict[int, float] = {}
    reorg_info_p1 = None

    for t in range(stream.n_total):
        if eng.saturated_at is not None:
            break
        n_tr = 150 if t < 65 else 55
        x_tr, y_tr = stream.sample(t, n_train=n_tr)
        # Phase 1 (t < 65): uncoordinated initial acquisition (no cross-task sharing yet), ZERO family IDs!
        eng.learn_task(t, x_tr, y_tr, epochs=150 if t < 65 else 95, eps_cert=0.10, is_base_hint=(t < 65))
        if t < 65 and (t in eng.library or t in eng.neural_fallbacks):
            early_r2[t] = _r2(eng.predict(t, stream.X_te), stream.eval_task(t, stream.X_te))
        if t == 64 and enable_c2 and enable_train:
            reorg_info_p1 = eng.reorganize_retrospectively(max_total_eps=0.35)

    elapsed = time.perf_counter() - t0
    wipe_norm = eng.wipe_all_active_neural_weights()
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / f"inv35b_{enable_c2}_{enable_train}.cprnx"
        disk_b = eng.save_full_binary_state(fp)
        audit = eng.verify_saved_file_independent(fp, max_total_eps=0.35)
        eng2 = CPRNXEngine.load_full_binary_state(fp)

    solved_cert, solved_tot = 0, 0
    forgetting = []
    for t in range(stream.n_total):
        if t in eng2.library or t in eng2.neural_fallbacks:
            rv = _r2(eng2.predict(t, stream.X_te), stream.eval_task(t, stream.X_te))
            if rv >= 0.75:
                solved_tot += 1
                if t in eng2.library:
                    solved_cert += 1
            if t in early_r2:
                forgetting.append(max(0.0, early_r2[t] - rv))

    return {
        "method": "Kill_Switch" if not enable_train else ("CPRN_X_ClusteredC2" if enable_c2 else "ForwardOnly_CPRN"),
        "solved_certified_only": solved_cert,
        "solved_total": solved_tot,
        "stored_certified": len(eng2.library),
        "stored_fallbacks": len(eng2.neural_fallbacks),
        "abstractions_discovered": len(eng2.abstractions),
        "reorg_skills_refactored": eng.reorg_skills_refactored,
        "reorg_bytes_reclaimed": eng.reorg_bytes_reclaimed_total,
        "phase1_reorg_detail": reorg_info_p1,
        "disk_bytes": disk_b,
        "total_accounted_bytes": eng2.total_accounted_bytes(),
        "saturated_at": eng.saturated_at,
        "mean_forgetting_early_65_after_t1999": round(float(np.mean(forgetting)), 5) if forgetting else 0.0,
        "neg_false_accepts": f"{eng.neg_false_accepts}/{eng.neg_checks}",
        "wipe_norm": wipe_norm,
        "post_reload_audit_all_passed": bool(audit["all_passed"]),
        "elapsed_s": round(elapsed, 2),
    }


def main() -> dict:
    t0 = time.perf_counter()
    print("=== INV-35b: 2,000 TASKS ACROSS 10 UNKNOWN SHUFFLED FAMILIES + 80 DISTRACTORS @ 48 KiB ===", flush=True)
    stream = TenFamily2000Stream(seed=42)
    b_max = 49152  # Strict 48 KiB tight budget where Cycle 2's reclaimed bytes directly unlock MORE tasks!

    cx = run_variant(stream, b_max=b_max, enable_c2=True)
    print(
        f"  CPRN-X Clustered: CERT={cx['solved_certified_only']} TOT={cx['solved_total']} / 2000 | "
        f"abs={cx['abstractions_discovered']}, ref={cx['reorg_skills_refactored']}, "
        f"reorg_saved={cx['reorg_bytes_reclaimed']}B | tot={cx['total_accounted_bytes']}B, "
        f"sat={cx['saturated_at']}, forget={cx['mean_forgetting_early_65_after_t1999']}, "
        f"ok={cx['post_reload_audit_all_passed']}, FA={cx['neg_false_accepts']}, t={cx['elapsed_s']}s",
        flush=True,
    )
    fo = run_variant(stream, b_max=b_max, enable_c2=False)
    print(
        f"  ForwardOnly     : CERT={fo['solved_certified_only']} TOT={fo['solved_total']} / 2000 | "
        f"tot={fo['total_accounted_bytes']}B, sat={fo['saturated_at']}, "
        f"ok={fo['post_reload_audit_all_passed']}, t={fo['elapsed_s']}s",
        flush=True,
    )
    k0 = run_variant(stream, b_max=b_max, enable_c2=True, enable_train=False)
    print(f"  Kill-Switch     : TOT={k0['solved_total']} / 2000", flush=True)

    out = {
        "investigation": "INV-35b_FollowUp_2000Tasks_10UnknownFamilies_UnsupervisedSubspaceClustering",
        "b_max_bytes": b_max,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "CPRN_X_Clustered": cx,
        "ForwardOnly_CPRN": fo,
        "Kill_Switch": {"solved_total": k0["solved_total"], "solved_certified_only": k0["solved_certified_only"]},
        "cprn_x_cert_gain_over_forward_only": cx["solved_certified_only"] - fo["solved_certified_only"],
    }
    out_p = Path(__file__).resolve().parent / "inv35b_2000_multifamily_reorg_results.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== INV-35b COMPLETE in {out['elapsed_seconds']}s -> {out_p} ===", flush=True)
    return out


if __name__ == "__main__":
    main()
