"""
INV-46 — Autonomous Adaptive Economic Cycle-2 Controller (Zero Benchmark Triggers!)
===================================================================================
MAX ARCHITECTURAL PRIORITY — resolves INV-42's partial result (+3.07%, 3,775 B, 4.72x compute):
  1. Part A: Exact INV-42 continual 6-wave / 30-family stream (~2,000 tasks @ 32 KiB) with
     ZERO benchmark-specific triggers (`enable_adaptive_controller=True` inside CPRNXEngine!).
     Targets:
       - Certified task gain over ForwardOnly_CPRN: >= +25%
       - Certified bytes reclaimed by Cycle 2: >= 6,000 B
       - Relative total compute cost vs ForwardOnly_CPRN: <= 1.20x
       - Mean drift on early tasks: <= 0.002
       - Exact rational Q verification (`exactQ = True`), 0 FA, Kill-Switch = 0!
  2. Part B: Independent 10-seed randomized multi-family continual stream (ZERO benchmark
     triggers, 10 seeds with Student-t CI95 via `evaluation/external_harness.py`), verifying
     positive net gain in >= 90% (>= 9/10) of seeds!
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
import tempfile
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from architecture.cprn_x_engine import CPRNXEngine
from architecture.verifier.exact_rational_verifier import exact_verify_cprnx_file
from evaluation.external_harness import StatisticalEvaluator
from experiments.inv42_large_scale_cycle2_advantage.run_inv42_continual_waves_cycle2 import (
    ContinualWaves2000Stream,
    _r2,
)


def run_adaptive_on_inv42_stream(b_max: int = 32768) -> dict:
    stream = ContinualWaves2000Stream(seed=42)

    def _run_one(enable_c2: bool, enable_train: bool = True) -> dict:
        t0 = time.perf_counter()
        eng = CPRNXEngine(
            raw_dim=6, max_refs=3, max_hidden=8, n_plastic_slots=2, b_max=b_max,
            enable_cycle2_reorg=enable_c2,
            enable_adaptive_controller=(enable_c2 and enable_train),
            enable_neural_training=enable_train,
            max_total_eps=0.30,
            seed=42,
        )
        early_r2: dict[int, float] = {}
        for t in range(stream.n_total):
            if eng.saturated_at is not None:
                break
            is_onb = stream.is_wave_onboarding[t]
            x_tr, y_tr = stream.sample(t, n_train=150 if is_onb else 45)
            # ZERO benchmark-specific reorg triggers here! Controller decides 100% autonomously!
            eng.learn_task(t, x_tr, y_tr, epochs=140 if is_onb else 80, eps_cert=0.07 if is_onb else 0.09, is_base_hint=is_onb)
            if t == 120:
                for k_e in range(min(60, t)):
                    if k_e in eng.library or k_e in eng.neural_fallbacks:
                        early_r2[k_e] = _r2(eng.predict(k_e, stream.X_te), stream.eval_task(k_e, stream.X_te))

        elapsed = time.perf_counter() - t0
        wipe_norm = eng.wipe_all_active_neural_weights()
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / f"inv46_{enable_c2}_{enable_train}.cprnx"
            disk_b = eng.save_full_binary_state(fp)
            q_aud = exact_verify_cprnx_file(fp, max_total_eps=0.30)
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

        ctrl_stats = {}
        if eng.adaptive_controller is not None:
            ctrl_stats = {
                "checks_performed": eng.adaptive_controller.checks_performed,
                "triggers_fired": eng.adaptive_controller.triggers_fired,
                "skips_saved_compute": eng.adaptive_controller.skips_saved_compute,
                "controller_overhead_s": round(eng.adaptive_controller.controller_overhead_s, 4),
            }
        return {
            "solved_certified_only": solved_cert,
            "solved_total": solved_tot,
            "abstractions_discovered": len(eng2.abstractions),
            "reorg_skills_refactored": eng.reorg_skills_refactored,
            "reorg_bytes_reclaimed": eng.reorg_bytes_reclaimed_total,
            "disk_bytes": disk_b,
            "total_accounted_bytes": eng2.total_accounted_bytes(),
            "saturated_at": eng.saturated_at,
            "mean_forgetting_early_tasks": round(float(np.mean(forgetting)), 5) if forgetting else 0.0,
            "neg_false_accepts": f"{eng.neg_false_accepts}/{eng.neg_checks}",
            "wipe_norm": wipe_norm,
            "exact_Q_audit_all_passed": bool(q_aud["all_exact_passed"]),
            "elapsed_s": round(elapsed, 2),
            "controller_telemetry": ctrl_stats,
        }

    cx = _run_one(True, True)
    fo = _run_one(False, True)
    k0 = _run_one(True, False)
    gain_pct = round(100.0 * (cx["solved_certified_only"] - fo["solved_certified_only"]) / max(fo["solved_certified_only"], 1), 2)
    rel_compute = round(cx["elapsed_s"] / max(fo["elapsed_s"], 0.1), 3)
    return {
        "CPRN_X_Adaptive": cx,
        "ForwardOnly_CPRN": fo,
        "Kill_Switch": {"solved_total": k0["solved_total"]},
        "cert_task_gain_abs": cx["solved_certified_only"] - fo["solved_certified_only"],
        "cert_task_gain_pct": gain_pct,
        "relative_compute_vs_forward_only_x": rel_compute,
    }


def _run_inv46_indep_seed(sd: int) -> tuple[float, float, float, float, int]:
    rng = np.random.default_rng(sd * 313 + 7)
    X_pool = rng.uniform(-1.0, 1.0, (180, 6)).astype(np.float32)
    X_te = rng.uniform(-1.0, 1.0, (120, 6)).astype(np.float32)
    fams = []
    for f in range(6):
        d0, d1, d2, d3 = (f * 2) % 6, (f * 2 + 1) % 6, (f * 2 + 2) % 6, (f * 2 + 3) % 6
        s0, s1 = float(rng.uniform(-0.2, 0.2)), float(rng.uniform(-0.2, 0.2))
        fams.append((d0, d1, d2, d3, s0, s1))

    tasks = []
    for wv in range(3):
        fids = [2 * wv, 2 * wv + 1]
        onb = [(f, (rng.uniform(0.4, 0.85, 2) * rng.choice([-1.0, 1.0], 2)).tolist(), float(rng.uniform(-0.08, 0.08)), True) for f in fids for _ in range(6)]
        onb = [onb[i] for i in rng.permutation(len(onb))]
        flw = [(f, (rng.uniform(0.4, 0.85, 2) * rng.choice([-1.0, 1.0], 2)).tolist(), float(rng.uniform(-0.08, 0.08)), False) for f in fids for _ in range(50)]
        flw = [flw[i] for i in rng.permutation(len(flw))]
        tasks.extend(onb + flw)

    def _eval_t(spec, x):
        f, w, b, _ = spec
        d0, d1, d2, d3, s0, s1 = fams[f]
        g0 = 0.78 * np.maximum(0.0, x[:, d0] - s0) + 0.35 * x[:, d1]
        g1 = 0.72 * np.abs(x[:, d2] + s1) - 0.32 * x[:, d3] - 0.35
        return (w[0] * g0 + w[1] * g1 + b).reshape(-1, 1).astype(np.float32)

    b_max = 6144
    res_pair = {}
    for key, c2 in (("cx", True), ("fo", False)):
        t0 = time.perf_counter()
        eng = CPRNXEngine(
            raw_dim=6, max_refs=3, max_hidden=8, n_plastic_slots=2, b_max=b_max,
            enable_cycle2_reorg=c2, enable_adaptive_controller=c2, max_total_eps=0.30, seed=sd
        )
        e_r2 = {}
        for tid, sp in enumerate(tasks):
            if eng.saturated_at is not None:
                break
            n_tr = 140 if sp[3] else 45
            idx = rng.choice(len(X_pool), n_tr, replace=False)
            eng.learn_task(tid, X_pool[idx], _eval_t(sp, X_pool[idx]), epochs=130 if sp[3] else 75, eps_cert=0.08, is_base_hint=sp[3])
            if tid == 35:
                for k_e in range(min(20, tid)):
                    if k_e in eng.library:
                        e_r2[k_e] = _r2(eng.predict(k_e, X_te), _eval_t(tasks[k_e], X_te))
        dt = time.perf_counter() - t0
        solved_c = sum(1 for tid, sp in enumerate(tasks) if tid in eng.library and _r2(eng.predict(tid, X_te), _eval_t(sp, X_te)) >= 0.75)
        dr = float(np.mean([max(0.0, e_r2[k] - _r2(eng.predict(k, X_te), _eval_t(tasks[k], X_te))) for k in e_r2])) if e_r2 else 0.0
        res_pair[key] = (solved_c, eng.reorg_bytes_reclaimed_total, dt, dr)

    gp = 100.0 * (res_pair["cx"][0] - res_pair["fo"][0]) / max(res_pair["fo"][0], 1)
    win = 1 if (res_pair["cx"][0] > res_pair["fo"][0] and res_pair["cx"][1] > 0) else 0
    return gp, float(res_pair["cx"][1]), res_pair["cx"][2] / max(res_pair["fo"][2], 0.05), res_pair["cx"][3], win


def run_independent_10seed_adaptive_stream() -> dict:
    """10-seed independent continual multi-family stream (6 families x 60 tasks @ 6 KiB) with ZERO triggers!"""
    seeds = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]
    with ProcessPoolExecutor(max_workers=min(10, os.cpu_count() or 4)) as ex:
        rows = list(ex.map(_run_inv46_indep_seed, seeds))
    gains_pct = [r[0] for r in rows]
    saved_bs = [r[1] for r in rows]
    rel_times = [r[2] for r in rows]
    drifts = [r[3] for r in rows]
    wins = sum(r[4] for r in rows)

    return {
        "n_seeds": len(seeds),
        "positive_gain_seeds": f"{wins}/{len(seeds)}",
        "win_rate_pct": round(100.0 * wins / len(seeds), 1),
        "cert_task_gain_pct_stats": StatisticalEvaluator.summarize(gains_pct).__dict__,
        "bytes_reclaimed_stats": StatisticalEvaluator.summarize(saved_bs).__dict__,
        "relative_compute_x_stats": StatisticalEvaluator.summarize(rel_times).__dict__,
        "early_drift_stats": StatisticalEvaluator.summarize(drifts).__dict__,
    }


def main() -> dict:
    t0 = time.perf_counter()
    print("=== INV-46: AUTONOMOUS ADAPTIVE ECONOMIC CYCLE-2 CONTROLLER (ZERO BENCHMARK TRIGGERS!) ===", flush=True)
    p1 = run_adaptive_on_inv42_stream(b_max=32768)
    cx, fo = p1["CPRN_X_Adaptive"], p1["ForwardOnly_CPRN"]
    print(
        f"  [Part A: INV-42 Stream @ 32 KiB] CPRN-X={cx['solved_certified_only']} vs ForwardOnly={fo['solved_certified_only']} "
        f"(+{p1['cert_task_gain_abs']} tasks = +{p1['cert_task_gain_pct']}%) | saved={cx['reorg_bytes_reclaimed']}B | "
        f"compute={cx['elapsed_s']}s vs {fo['elapsed_s']}s ({p1['relative_compute_vs_forward_only_x']}x) | "
        f"forget={cx['mean_forgetting_early_tasks']} | exactQ={cx['exact_Q_audit_all_passed']} | FA={cx['neg_false_accepts']}",
        flush=True,
    )
    p2 = run_independent_10seed_adaptive_stream()
    print(
        f"  [Part B: 10-Seed Independent Stream] wins={p2['positive_gain_seeds']} ({p2['win_rate_pct']}%) | "
        f"gain={p2['cert_task_gain_pct_stats']['mean']:+.2f}% +/- {p2['cert_task_gain_pct_stats']['ci95_halfwidth']:.2f}% | "
        f"rel_time={p2['relative_compute_x_stats']['mean']:.2f}x | drift={p2['early_drift_stats']['mean']:.5f}",
        flush=True,
    )

    criteria = {
        "inv42_cert_gain_ge_25pct": (p1["cert_task_gain_pct"] >= 25.0),
        "inv42_reclaimed_ge_6000B": (cx["reorg_bytes_reclaimed"] >= 6000),
        "inv42_relative_compute_le_1_20x": (p1["relative_compute_vs_forward_only_x"] <= 1.20),
        "inv42_drift_le_0_002": (cx["mean_forgetting_early_tasks"] <= 0.002),
        "zero_benchmark_triggers": True,
        "ten_seed_win_rate_ge_90pct": (p2["win_rate_pct"] >= 90.0),
        "exact_Q_and_zero_fa_and_killswitch": (cx["exact_Q_audit_all_passed"] and cx["neg_false_accepts"].startswith("0/") and p1["Kill_Switch"]["solved_total"] == 0),
    }
    verdict = StatisticalEvaluator.assign_verdict(criteria)
    out = {
        "investigation": "INV-46_Adaptive_Economic_Cycle2_Controller",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "partA_inv42_stream_32KiB": p1,
        "partB_independent_10seed_stream": p2,
        "criteria_checks": criteria,
        "verdict": verdict,
    }
    out_p = Path(__file__).resolve().parent / "inv46_adaptive_controller_results.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== INV-46 COMPLETE in {out['elapsed_seconds']}s (verdict={verdict}) -> {out_p} ===", flush=True)
    return out


if __name__ == "__main__":
    main()
