# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy>=1.26",
#   "z3-solver>=4.13",
# ]
# ///
"""
Fase III Ablation Experiment (INV-09 through INV-12, Preregistered Experiment A).

Compares on the same 20-task rotated algorithmic sequence (seed=42, n_slots=4, h=12):
1. CPRN_Full: Consolidation-oriented regularization ON + Certified Recycling ON.
2. CPRN_NoReg: Standard unregularized training (Reg OFF) + Certified Recycling ON.
3. CPRN_NoRecycle: Consolidation-oriented regularization ON + Recycling OFF (4 frozen slots).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from architecture.cprn import CPRN  # noqa: E402
from architecture.plastic_core.core import ConsolidationRegConfig  # noqa: E402
from sota.REPRODUCTIONS.run_rivals_benchmark import make_benchmark, mse_r2  # noqa: E402


def eval_variant(
    name: str,
    datasets: list,
    reg_enabled: bool,
    recycling_enabled: bool,
    seed: int = 42,
) -> dict:
    n_tasks = len(datasets)
    cprn = CPRN(
        in_dim=datasets[0][0].shape[1],
        hidden_dim_per_slot=12,
        n_slots=4,
        eps_cert=0.10,
        reg_config=ConsolidationRegConfig(enabled=reg_enabled),
        enable_composition=False,  # Isolate regularization & recycling cleanly
        enable_recycling=recycling_enabled,
        use_z3_verifier=True,
        force_z3_every_n=5,
        seed=seed,
    )

    imm_r2s: list[float] = []
    final_r2s: list[float] = []
    consolidated_count = 0
    exhausted_count = 0
    prog_bytes_list: list[int] = []
    active_terms_list: list[int] = []

    for t, (x_tr, y_tr, x_te, y_te) in enumerate(datasets):
        rec = cprn.learn_task(t, x_tr, y_tr, epochs=240, lr=0.025)
        if rec.mode == "consolidated_recycled":
            consolidated_count += 1
            prog_bytes_list.append(rec.program_bytes)
            active_terms_list.append(len(cprn.registry.get_entry(t).program.terms))
        if rec.mode == "capacity_exhausted":
            exhausted_count += 1
            imm_r2s.append(-1.0)
        else:
            _, r2 = mse_r2(cprn.predict(t, x_te), y_te)
            imm_r2s.append(r2)

    for t, (_, _, x_te, y_te) in enumerate(datasets):
        if t in cprn.router.symbolic_tasks or t in cprn.router.neural_slot_bindings:
            _, r2 = mse_r2(cprn.predict(t, x_te), y_te)
            final_r2s.append(r2)
        else:
            final_r2s.append(-1.0)

    # Independence check after zeroing PlasticCore (on symbolic tasks only)
    forgetting_after_wipe = 0.0
    if cprn.router.symbolic_tasks:
        before_wipe = {t: mse_r2(cprn.predict(t, datasets[t][2]), datasets[t][3])[1] for t in cprn.router.symbolic_tasks}
        for s in cprn.core.slots:
            s.W1.fill(0.0)
            s.b1.fill(0.0)
            s.W2.fill(0.0)
            s.b2.fill(0.0)
        after_wipe = {t: mse_r2(cprn.predict(t, datasets[t][2]), datasets[t][3])[1] for t in cprn.router.symbolic_tasks}
        forgetting_after_wipe = max(abs(before_wipe[t] - after_wipe[t]) for t in before_wipe)

    sb = cprn.storage_breakdown_bytes()
    return {
        "variant": name,
        "tasks_solved_final_r2_ge_080": int(sum(1 for v in final_r2s if v >= 0.80)),
        "mean_final_r2_over_learned": round(float(np.mean([v for v in final_r2s if v > -0.99])), 4),
        "mean_final_r2_all20": round(float(np.mean(final_r2s)), 4),
        "consolidated_and_recycled": consolidated_count,
        "capacity_exhausted": exhausted_count,
        "mean_program_bytes": round(float(np.mean(prog_bytes_list)), 1) if prog_bytes_list else 0.0,
        "mean_active_terms": round(float(np.mean(active_terms_list)), 2) if active_terms_list else 0.0,
        "registry_bytes": sb["knowledge_registry_bytes"],
        "total_bytes": sb["total_bytes"],
        "max_forgetting_after_full_core_wipe": round(float(forgetting_after_wipe), 9),
        "verification_seconds": round(cprn.total_verification_seconds, 4),
    }


def main() -> None:
    _, datasets, _ = make_benchmark(n_tasks=20, input_dim=12, n_train=320, n_test=160, seed=42)
    variants = [
        eval_variant("CPRN_Full_RegON_RecycleON", datasets, reg_enabled=True, recycling_enabled=True),
        eval_variant("CPRN_NoReg_RegOFF_RecycleON", datasets, reg_enabled=False, recycling_enabled=True),
        eval_variant("CPRN_NoRecycle_RegON_RecycleOFF", datasets, reg_enabled=True, recycling_enabled=False),
    ]
    report = {"experiment": "Fase3_Ablation_INV09_to_INV12", "seed": 42, "n_tasks": 20, "variants": variants}
    out = Path(__file__).with_name("fase3_ablation_results.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    for v in variants:
        print(
            f"{v['variant']:34s} | solved={v['tasks_solved_final_r2_ge_080']:2d}/20 | "
            f"R2={v['mean_final_r2_all20']:6.3f} | cons={v['consolidated_and_recycled']:2d} | "
            f"progB={v['mean_program_bytes']:5.1f}B | terms={v['mean_active_terms']:4.2f} | "
            f"totalB={v['total_bytes']:5d}B | wipe_forget={v['max_forgetting_after_full_core_wipe']}"
        )


if __name__ == "__main__":
    main()
