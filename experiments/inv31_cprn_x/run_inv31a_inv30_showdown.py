"""
INV-31a — CPRN-X on the Exact INV-30 349-Task 16 KiB Saturation Showdown (5 Seeds)
==================================================================================
Head-to-head benchmark directly addressing the user's diagnostic finding:
  - CPRN v28 @ 16 KiB: 206.2 cert-only / 218.2 total
  - CPRN v28 @ 64 KiB: 253.6 cert-only / 267.8 total
  - Auditor's 4-neuron Compact_Recursive_INT8 @ 16 KiB: ~266.4 (uncertified!)
Tests:
  1. CPRN-X @ strict 16 KiB (using the EXACT same 724 B core reserve as CPRN v28 for 100% fairness!)
  2. Auditor's 4-neuron Compact_Recursive_INT8 @ 16 KiB (BOTH +724 B reserve AND 0 B reserve)
  3. Reference baselines from `inv30a_results.json` (CPRN v28 16 KiB, Compact_INT8 h=12)
  4. Mandatory Kill-Switch (`enable_neural_training=False`) + Cold `.cprnx` Disk Reload Audit
     (`0` bound decreases, `0` eps overflows > 0.35, `0` domain failures, `0` FA)!
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
import sys
import tempfile
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from architecture.cprn_x_engine import CPRNXEngine
from architecture.plastic_core.core import PlasticCore
from experiments.inv29_audit_closure.run_inv29a_deep_and_recursive_rivals import (
    ContractiveDeepStream,
    _select_parents_shared,
)
from experiments.inv30_complete_closure.run_inv30a_vs_compact_int8 import (
    _pack_compact_int8_slot,
    _pred_compact_int8,
    _r2,
)


def _mean_ci95(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    m = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return round(m, 2), round(1.96 * se, 2)


def run_compact_recursive_int8_4neuron_rival(
    stream,
    b_max: int = 16384,
    reserve_core_bytes: int = 724,
    hidden_dim: int = 4,
    r2_thresh: float = 0.75,
    seed: int = 42,
) -> dict:
    """
    Runs the exact 4-neuron `Compact_Recursive_INT8` rival (eliminating inactive input columns!)
    under identical data, identical parent discovery, and strict 16 KiB disk + reserve accounting.
    """
    t0 = time.perf_counter()
    stored: dict[int, tuple] = {}
    blobs: list[bytes] = []
    bytes_used = 16 + reserve_core_bytes
    test_sets: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def _eval(tid: int, x: np.ndarray, memo: dict[int, np.ndarray]) -> np.ndarray:
        if tid in memo:
            return memo[tid]
        mdl = stored[tid]
        pids = mdl[-1]
        z = np.zeros((len(x), 12), dtype=np.float32)
        z[:, :8] = x
        for k, pid in enumerate(pids):
            z[:, 8 + k : 9 + k] = _eval(pid, x, memo)
        out = _pred_compact_int8(z, *mdl)
        memo[tid] = out
        return out

    for t in range(stream.n_total):
        n_tr = 300 if t < 8 else (120 if t < stream.target_start else 65)
        x_tr, y_tr, x_te, y_te = stream.sample(t, n_train=n_tr)
        test_sets[t] = (x_te, y_te)
        pids = () if t < 8 else _select_parents_shared(_eval, sorted(stored.keys()), x_tr, y_tr, max_parents=4)
        active_cols = list(range(8)) if not pids else [8 + k for k in range(len(pids))]
        # Base tasks use h=12 or h=4? Use exact h=hidden_dim for every task (matching user's 4-neuron rival!)
        h_t = hidden_dim
        est_b = 12 + 2 * len(pids) + len(active_cols) * h_t + h_t + len(active_cols) + 2 * h_t
        if bytes_used + est_b > b_max:
            break

        z_tr = np.zeros((len(x_tr), 12), dtype=np.float32)
        if not pids:
            z_tr[:, :8] = x_tr
        m_tr: dict[int, np.ndarray] = {}
        for k, pid in enumerate(pids):
            z_tr[:, 8 + k : 9 + k] = _eval(pid, x_tr, m_tr)

        c = PlasticCore(12, h_t, 1, seed=seed + 23 * t, use_skip=True)
        sl = c.allocate_slot(t); assert sl is not None
        if pids:
            sl.W1[:8, :] = 0.0; sl.w_skip[:8, :] = 0.0
        c.train_slot(sl, z_tr, y_tr, epochs=300 if t < 8 else 200, lr=0.025)
        blob, mdl = _pack_compact_int8_slot(sl, active_cols, pids)
        if bytes_used + len(blob) <= b_max:
            stored[t] = mdl
            blobs.append(blob)
            bytes_used += len(blob)
        else:
            break

    disk_payload_bytes = 16 + sum(len(b) for b in blobs)
    sa, sf, fr = 0, 0, []
    for t, (x_te, y_te) in test_sets.items():
        if t in stored:
            r2v = _r2(_eval(t, x_te, {}), y_te)
            if t >= stream.target_start:
                fr.append(r2v)
            if r2v >= r2_thresh:
                sa += 1
                if t >= stream.target_start:
                    sf += 1

    name = f"Compact_Recursive_INT8_h{hidden_dim}_{'WithRes' if reserve_core_bytes > 0 else 'NoRes'}"
    return {
        "method": name,
        "solved_total": sa,
        "solved_frontier": sf,
        "frontier_mean_r2": round(float(np.mean(fr)), 4) if fr else 0.0,
        "stored": len(stored),
        "actual_disk_bytes": disk_payload_bytes,
        "total_accounted_bytes": bytes_used,
        "bytes_per_solved": round(bytes_used / max(sa, 1), 1),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "certified": False,
    }


def run_cprn_x_inv30(
    stream,
    b_max: int = 16384,
    core_bytes_override: int = 724,
    max_total_eps: float = 0.35,
    enable_neural_training: bool = True,
    r2_thresh: float = 0.75,
    seed: int = 42,
) -> dict:
    """
    Runs CPRN-X on the exact INV-30 349-task stream under strict 16 KiB accounting
    (using the exact same 724 B core reserve as CPRN v28 for complete fairness!).
    """
    t0 = time.perf_counter()
    eng = CPRNXEngine(
        raw_dim=8,
        max_refs=4,
        max_hidden=12,
        n_plastic_slots=2,
        b_max=b_max,
        core_bytes_override=core_bytes_override,
        enable_neural_training=enable_neural_training,
        enable_cycle2_reorg=True,
        max_total_eps=max_total_eps,
        seed=seed,
    )
    ts: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for t in range(stream.n_total):
        if eng.saturated_at is not None:
            break
        n_tr = 300 if t < 8 else (120 if t < stream.target_start else 65)
        x_tr, y_tr, x_te, y_te = stream.sample(t, n_train=n_tr)
        ts[t] = (x_te, y_te)
        eng.learn_task(
            t,
            x_tr,
            y_tr,
            epochs=320 if t < 8 else 200,
            eps_cert=0.14,
            is_base_hint=(t < 8),
            max_total_eps=max_total_eps,
        )

    # Periodic end-of-stream Cycle 2 consolidation if not already triggered
    if enable_neural_training and eng.reorg_rounds == 0:
        eng.reorganize_retrospectively(max_total_eps=max_total_eps, enable_latent_discovery=False, enable_parent_promotion=False, enable_relu_pooling=True)

    wipe_norm = eng.wipe_all_active_neural_weights()
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / f"inv31a_{seed}.cprnx"
        disk_written = eng.save_full_binary_state(fp)
        actual_os_size = fp.stat().st_size
        post_ver = eng.verify_saved_file_independent(fp, max_total_eps=max_total_eps)
        eng2 = CPRNXEngine.load_full_binary_state(fp, core_bytes_override=core_bytes_override)

        cert_tot, cert_front, all_tot, all_front = 0, 0, 0, 0
        front_r2s = []
        max_diff = 0.0
        for t, (x_te, y_te) in ts.items():
            if t in eng2.library or t in eng2.neural_fallbacks:
                p1 = eng.predict(t, x_te)
                p2 = eng2.predict(t, x_te)
                max_diff = max(max_diff, float(np.max(np.abs(p1 - p2))))
                r2v = _r2(p2, y_te)
                if t >= stream.target_start:
                    front_r2s.append(r2v)
                if r2v >= r2_thresh:
                    all_tot += 1
                    if t >= stream.target_start:
                        all_front += 1
                    if t in eng2.library:
                        cert_tot += 1
                        if t >= stream.target_start:
                            cert_front += 1

    return {
        "method": "CPRN_X" if enable_neural_training else "CPRN_X_KillSwitch_ZeroTrain",
        "solved_certified_only": cert_tot,
        "solved_frontier_certified_only": cert_front,
        "solved_total_with_fallbacks": all_tot,
        "solved_frontier_with_fallbacks": all_front,
        "frontier_mean_r2": round(float(np.mean(front_r2s)), 4) if front_r2s else 0.0,
        "stored_certified": len(eng2.library),
        "stored_fallbacks": len(eng2.neural_fallbacks),
        "abstractions_count": len(eng2.abstractions),
        "shared_relu_atoms_count": len(eng2.relu_pool),
        "reorg_rounds": eng.reorg_rounds,
        "reorg_skills_refactored": eng.reorg_skills_refactored,
        "reorg_bytes_reclaimed": eng.reorg_bytes_reclaimed_total,
        "actual_disk_binary_bytes": actual_os_size,
        "total_accounted_bytes": eng2.total_accounted_bytes(),
        "bytes_per_certified_solved": round(eng2.total_accounted_bytes() / max(cert_tot, 1), 1),
        "disk_within_budget": bool(actual_os_size == disk_written and eng2.total_accounted_bytes() <= b_max),
        "reload_max_diff": round(max_diff, 10),
        "post_reload_cert_verification": post_ver,
        "neg_false_accepts": f"{eng.neg_false_accepts}/{eng.neg_checks}",
        "wipe_norm": wipe_norm,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "total_grad_steps": eng.total_grad_steps,
        "time_train_s": round(eng.time_train_s, 2),
        "time_compile_verify_s": round(eng.time_compile_verify_s, 2),
        "time_reorg_s": round(eng.time_reorg_s, 2),
    }


def _run_one_seed_worker(args: tuple[int, dict]) -> tuple[int, dict]:
    sd, v28_row = args
    st = ContractiveDeepStream(max_depth=8, n_target_tasks=320, seed=sd)
    cx = run_cprn_x_inv30(st, b_max=16384, core_bytes_override=724, max_total_eps=0.35, seed=sd)
    r4_res = run_compact_recursive_int8_4neuron_rival(st, b_max=16384, reserve_core_bytes=724, hidden_dim=4, seed=sd)
    r4_no = run_compact_recursive_int8_4neuron_rival(st, b_max=16384, reserve_core_bytes=0, hidden_dim=4, seed=sd)
    return sd, {
        "CPRN_X_16KiB_724BRes": cx,
        "Compact_INT8_4Neuron_WithRes": r4_res,
        "Compact_INT8_4Neuron_NoRes": r4_no,
        "CPRN_v28_16KiB_Ref": {
            "solved_certified_only": v28_row["solved_certified_only"],
            "solved_total_with_fallbacks": v28_row["solved_total_with_fallbacks"],
            "total_accounted_bytes": v28_row["total_accounted_bytes"],
        },
    }


def main() -> dict:
    t0 = time.perf_counter()
    print("=== INV-31a: CPRN-X VS CPRN v28 VS 4-NEURON COMPACT_RECURSIVE_INT8 (INV-30 349 TASKS @ 16 KiB, 5 SEEDS) ===", flush=True)

    # Load reference INV-30a results for exact apples-to-apples comparison
    inv30_path = ROOT / "experiments" / "inv30_complete_closure" / "inv30a_results.json"
    inv30_ref = json.loads(inv30_path.read_text(encoding="utf-8"))["part3_true_16KiB_saturation_349_tasks_5seeds"]

    seeds = (42, 101, 202, 303, 314159)
    per_seed = {}
    cprnx_cert, cprnx_tot, v28_cert, v28_tot, i4_res, i4_no = [], [], [], [], [], []

    tasks_args = [(sd, inv30_ref["per_seed"][str(sd)]["CPRN_INV30"]) for sd in seeds]
    with ProcessPoolExecutor(max_workers=5) as ex:
        results = list(ex.map(_run_one_seed_worker, tasks_args))

    for sd, row in results:
        cx = row["CPRN_X_16KiB_724BRes"]
        r4_res = row["Compact_INT8_4Neuron_WithRes"]
        r4_no = row["Compact_INT8_4Neuron_NoRes"]
        v28_row = row["CPRN_v28_16KiB_Ref"]

        cprnx_cert.append(cx["solved_certified_only"])
        cprnx_tot.append(cx["solved_total_with_fallbacks"])
        v28_cert.append(v28_row["solved_certified_only"])
        v28_tot.append(v28_row["solved_total_with_fallbacks"])
        i4_res.append(r4_res["solved_total"])
        i4_no.append(r4_no["solved_total"])
        per_seed[str(sd)] = row

        pv = cx["post_reload_cert_verification"]
        print(
            f"  [Seed {sd:6d}] CPRN-X CERT={cx['solved_certified_only']:3d} TOT={cx['solved_total_with_fallbacks']:3d}/349 "
            f"(stored={cx['stored_certified']}+{cx['stored_fallbacks']}fb, disk={cx['actual_disk_binary_bytes']}B, tot={cx['total_accounted_bytes']}B, "
            f"ok={pv['all_passed']}, eps={pv['max_stored_accum_eps_after_reload']:.3f}, FA={cx['neg_false_accepts']}, t={cx['elapsed_s']}s) "
            f"| v28_16K={v28_row['solved_certified_only']:3d}/{v28_row['solved_total_with_fallbacks']:3d} "
            f"| INT8_h4(+res)={r4_res['solved_total']:3d} (tot={r4_res['total_accounted_bytes']}B) | INT8_h4(nores)={r4_no['solved_total']:3d}",
            flush=True,
        )

    # Mandatory Kill-Switch on seed 42
    st_k0 = ContractiveDeepStream(max_depth=8, n_target_tasks=320, seed=42)
    k0 = run_cprn_x_inv30(st_k0, b_max=16384, core_bytes_override=724, enable_neural_training=False, seed=42)
    print(f"  [Kill-Switch ZeroTrain Seed 42] solved_total={k0['solved_total_with_fallbacks']}, solved_cert={k0['solved_certified_only']}", flush=True)

    cx_cm, cx_cci = _mean_ci95(cprnx_cert)
    cx_tm, cx_tci = _mean_ci95(cprnx_tot)
    v28_cm, v28_cci = _mean_ci95(v28_cert)
    i4r_m, i4r_ci = _mean_ci95(i4_res)
    i4n_m, i4n_ci = _mean_ci95(i4_no)

    agg = {
        "CPRN_X_certified_only_mean_ci95": [cx_cm, cx_cci],
        "CPRN_X_with_fallbacks_mean_ci95": [cx_tm, cx_tci],
        "CPRN_v28_16KiB_certified_only_mean_ci95": [v28_cm, v28_cci],
        "Compact_INT8_4Neuron_with_reserve_mean_ci95": [i4r_m, i4r_ci],
        "Compact_INT8_4Neuron_no_reserve_mean_ci95": [i4n_m, i4n_ci],
        "CPRN_X_cert_vs_v28_16KiB_ratio_x": round(cx_cm / max(v28_cm, 1e-6), 3),
        "CPRN_X_cert_vs_INT8_4Neuron_with_res_ratio_x": round(cx_cm / max(i4r_m, 1e-6), 3),
        "CPRN_X_cert_vs_INT8_4Neuron_no_res_ratio_x": round(cx_cm / max(i4n_m, 1e-6), 3),
        "CPRN_X_cert_wins_vs_v28_16KiB": sum(1 for a, b in zip(cprnx_cert, v28_cert) if a > b),
        "CPRN_X_cert_wins_vs_INT8_4Neuron_with_res": sum(1 for a, b in zip(cprnx_cert, i4_res) if a > b),
        "CPRN_X_cert_wins_vs_INT8_4Neuron_no_res": sum(1 for a, b in zip(cprnx_cert, i4_no) if a > b),
        "kill_switch_solved_total": k0["solved_total_with_fallbacks"],
    }
    print("\n  -> 5-SEED INV-31a AGGREGATE:", json.dumps(agg))

    out = {
        "investigation": "INV-31a_CPRN_X_vs_CPRNv28_vs_4Neuron_Compact_INT8_INV30_349Tasks_16KiB",
        "b_max_bytes": 16384,
        "core_reserve_bytes": 724,
        "max_total_eps_enforced": 0.35,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "per_seed": per_seed,
        "kill_switch_seed42": k0,
        "aggregate": agg,
    }
    out_p = Path(__file__).resolve().parent / "inv31a_inv30_showdown_results.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== INV-31a COMPLETE in {out['elapsed_seconds']}s -> {out_p} ===")
    return out


if __name__ == "__main__":
    main()
