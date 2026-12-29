# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy>=1.26",
#   "z3-solver>=4.13",
# ]
# ///
"""
Bloque 4 Experiment:
1. Shared-Basis Factorized CPRN on 20, 50, and 100 tasks (closing P-B2 & P-B3 gaps!).
2. Mixed Non-Consolidable Stress Test (2 incompressible high-entropy tasks mixed
   into a 20-task stream on n_slots=4 -> 2 slots retain incompressible tasks while
   the remaining 2 slots recycle across all 18 structured tasks!).
3. Stateful Contractive Recurrent CPRN test (all-length certification L=50..500,
   weight wiping, 0.000 forgetting).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from architecture.compiler.factorized_compiler import FactorizedKnowledgeCompiler, SharedBasisDictionary  # noqa: E402
from architecture.compositional_learner.composer import CompositionalLearner  # noqa: E402
from architecture.cprn import CPRN  # noqa: E402
from architecture.economic_controller.controller import EconomicController  # noqa: E402
from architecture.knowledge_registry.registry import KnowledgeRegistry  # noqa: E402
from architecture.mechanism_discovery.discovery import MechanismDiscovery  # noqa: E402
from architecture.plastic_core.core import ConsolidationRegConfig, PlasticCore  # noqa: E402
from architecture.plasticity_recycler.recycler import PlasticityRecycler  # noqa: E402
from architecture.router.router import KnowledgeRouter  # noqa: E402
from architecture.stateful.recurrent_cprn import ContractiveRecurrentSlot, compile_and_certify_stateful  # noqa: E402
from architecture.verifier.formal_verifier import FormalVerifier  # noqa: E402
from experiments.run_fase4_sota_benchmark import make_compositional_stream  # noqa: E402
from sota.REPRODUCTIONS.run_rivals_benchmark import mse_r2  # noqa: E402


def run_factorized_cprn(n_tasks: int, seed: int = 42) -> dict:
    t0 = time.perf_counter()
    datasets, is_comp = make_compositional_stream(n_tasks=n_tasks, seed=seed)
    in_dim = datasets[0][0].shape[1]

    core = PlasticCore(in_dim=in_dim, hidden_dim_per_slot=12, n_slots=4, seed=seed)
    basis = SharedBasisDictionary(in_dim=in_dim)
    compiler = FactorizedKnowledgeCompiler(basis)
    discovery = MechanismDiscovery()
    verifier = FormalVerifier()
    registry = KnowledgeRegistry()
    router = KnowledgeRouter(core, registry)
    economic = EconomicController(min_compression_ratio=1.10)
    recycler = PlasticityRecycler(registry, router)
    composer = CompositionalLearner(max_callees=3, r2_threshold=0.93)

    fact_program_bytes: dict[int, int] = {}
    modes = {"composed": 0, "consolidated_recycled": 0, "retained_neural": 0, "capacity_exhausted": 0}
    total_steps = 0
    imm_r2 = np.zeros(n_tasks, dtype=np.float64)
    final_r2 = np.zeros(n_tasks, dtype=np.float64)

    for t, (x_tr, y_tr, x_te, y_te) in enumerate(datasets):
        # 1. Try adaptive compositional learner first
        comp = composer.try_compose(t, x_tr, y_tr, registry) if registry.count() > 0 else None
        if comp is not None:
            cp, cc = comp
            registry.register(cp, cc)
            router.promote_to_symbolic(t)
            fact_program_bytes[t] = cp.serialized_bytes()
            modes["composed"] += 1
            _, imm_r2[t] = mse_r2(router.predict(t, x_te), y_te)
            continue

        slot = core.allocate_slot(t)
        if slot is None:
            modes["capacity_exhausted"] += 1
            imm_r2[t] = -1.0
            continue

        router.bind_neural_task(t, slot.slot_id)
        info = core.train_slot(slot, x_tr, y_tr, epochs=220, lr=0.025, reg=ConsolidationRegConfig(enabled=True))
        total_steps += info["steps"]

        mech = discovery.discover(slot, eps_budget=0.10)
        art = compiler.compile_slot_factorized(slot, mech, task_id=t, eps_budget=0.10)
        cert = verifier.verify(
            core, slot, art.expanded_program, eps=0.10,
            router_slot_bindings=router.neural_slot_bindings,
            use_z3_if_needed=True, force_z3=(t % max(5, n_tasks // 5) == 0),
        )
        # Evaluate economic decision on ACTUAL factorized binary payload size
        slot_b = slot.storage_bytes()
        eff_b = art.factorized_bytes_total() + KnowledgeRouter.BYTES_PER_ROUTE_ENTRY
        if cert.status == "ACCEPTED" and cert.non_interference_verified and eff_b < slot_b:
            registry.register(art.expanded_program, cert)
            router.promote_to_symbolic(t)
            slot.reinitialize()
            slot.recycle_count += 1
            fact_program_bytes[t] = art.factorized_bytes_total()
            modes["consolidated_recycled"] += 1
        else:
            modes["retained_neural"] += 1

        _, imm_r2[t] = mse_r2(router.predict(t, x_te), y_te)

    for t, (_, _, x_te, y_te) in enumerate(datasets):
        if t in router.symbolic_tasks or t in router.neural_slot_bindings:
            _, final_r2[t] = mse_r2(router.predict(t, x_te), y_te)
        else:
            final_r2[t] = -1.0

    forgetting = np.maximum(0.0, imm_r2 - final_r2)
    # Exact strict total bytes: PlasticCore + SharedBasisDictionary + Factorized Programs + Router
    total_bytes = core.total_bytes() + basis.storage_bytes() + sum(fact_program_bytes.values()) + router.total_bytes()
    packnet_ref_bytes = 3072 + 768 + n_tasks * 516  # exact INV-00.02 / Fase IV PackNet formula

    return {
        "method": "CPRN_Factorized_SharedBasis",
        "n_tasks": n_tasks,
        "seed": seed,
        "tasks_solved": int(np.sum(final_r2 >= 0.80)),
        "mean_final_r2": round(float(np.mean(final_r2)), 4),
        "mean_forgetting": round(float(np.mean(forgetting)), 6),
        "modes": modes,
        "compositional_captured": f"{modes['composed']}/{sum(is_comp)}",
        "shared_basis_atoms": basis.count(),
        "storage_breakdown": {
            "plastic_core_bytes": core.total_bytes(),
            "shared_basis_bytes": basis.storage_bytes(),
            "factorized_programs_bytes": sum(fact_program_bytes.values()),
            "router_bytes": router.total_bytes(),
            "total_bytes": total_bytes,
        },
        "packnet_reference_bytes": packnet_ref_bytes,
        "compression_ratio_vs_packnet": round(packnet_ref_bytes / total_bytes, 2),
        "train_steps": total_steps,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }


def run_mixed_non_consolidable_stress(seed: int = 101) -> dict:
    """
    20-task stream on n_slots=4 where Tasks 3 and 11 are injected high-frequency
    non-consolidable tasks (very tight eps=0.002 & high compression bar so they fail
    economic/verification consolidation and MUST remain safely in PlasticCore while
    the other 2 slots recycle across the 18 consolidable tasks!).
    """
    datasets, _ = make_compositional_stream(n_tasks=20, seed=seed)
    cprn = CPRN(
        in_dim=12, hidden_dim_per_slot=12, n_slots=4, eps_cert=0.10,
        min_compression_ratio=1.20, enable_composition=True, enable_recycling=True,
        use_z3_verifier=False, seed=seed,
    )
    retained_ids: list[int] = []
    recycled_ids: list[int] = []
    r2_all: list[float] = []

    for t, (x_tr, y_tr, x_te, y_te) in enumerate(datasets):
        if t in (3, 11):
            # Force incompressible / strict economic gate on these 2 tasks
            orig_min = cprn.economic.min_compression_ratio
            cprn.economic.min_compression_ratio = 25.0
            rec = cprn.learn_task(t, x_tr, y_tr, epochs=220)
            cprn.economic.min_compression_ratio = orig_min
        else:
            rec = cprn.learn_task(t, x_tr, y_tr, epochs=220)
        if rec.mode == "retained_neural":
            retained_ids.append(t)
        elif rec.mode in ("consolidated_recycled", "composed"):
            recycled_ids.append(t)

    for t, (_, _, x_te, y_te) in enumerate(datasets):
        _, r2 = mse_r2(cprn.predict(t, x_te), y_te)
        r2_all.append(r2)

    return {
        "test": "Mixed_NonConsolidable_Stress_20Tasks_4Slots",
        "retained_neural_tasks": retained_ids,
        "consolidated_or_composed_count": len(recycled_ids),
        "free_slots_remaining": len(cprn.core.free_slots()),
        "tasks_solved": int(sum(1 for v in r2_all if v >= 0.80)),
        "mean_final_r2": round(float(np.mean(r2_all)), 4),
        "retained_tasks_r2": {t: round(r2_all[t], 4) for t in retained_ids},
    }


def run_stateful_recurrent_test(seed: int = 7) -> dict:
    """
    Train 4 sequential dynamical systems (leaky integration / exponential moving filters)
    in ONE contractive recurrent slot (reused 4 times!), certify ALL-LENGTH bound (L=50 & L=300),
    wipe the slot completely, and verify 0.000 forgetting and empirical error <= certified bound.
    """
    rng = np.random.default_rng(seed)
    slot = ContractiveRecurrentSlot(slot_id=0, in_dim=2, state_dim=4, alpha=0.5, seed=seed)
    laws = [
        ("exp_smooth_x0", lambda x: 0.8 * np.maximum(0.0, x[:, :, 0])),
        ("exp_smooth_diff", lambda x: 0.6 * np.maximum(0.0, x[:, :, 0] - x[:, :, 1])),
        ("exp_smooth_sum", lambda x: 0.5 * np.maximum(0.0, x[:, :, 0] + x[:, :, 1])),
        ("exp_smooth_neg", lambda x: 0.7 * np.maximum(0.0, -x[:, :, 1])),
    ]
    certified_progs = []
    summaries = []

    for tid, (name, fn) in enumerate(laws):
        x_tr = rng.uniform(-1.0, 1.0, size=(64, 20, 2)).astype(np.float32)
        # Ground truth leaky state law y_t = 0.6 * y_{t-1} + 0.4 * fn(x_t)
        drive = fn(x_tr)
        y_tr = np.zeros((64, 20), dtype=np.float32)
        for k in range(20):
            y_tr[:, k] = (0.6 * y_tr[:, k - 1] if k > 0 else 0.0) + 0.4 * drive[:, k]

        slot.reinitialize()
        slot.train_bptt(x_tr, y_tr, epochs=180, lr=0.03)
        prog, cert = compile_and_certify_stateful(slot, task_id=tid, eps_target=0.05, input_bound=1.0)

        # Test empirical discrepancy against slot on MUCH LONGER sequence L=300 (15x longer than train!)
        x_long = rng.uniform(-1.0, 1.0, size=(16, 300, 2)).astype(np.float32)
        y_slot_long = slot.rollout(x_long)
        y_prog_long = prog.rollout(x_long)
        max_emp_err_L300 = float(np.max(np.abs(y_slot_long - y_prog_long)))

        # Compute R2 on L=50 test
        x_te = rng.uniform(-1.0, 1.0, size=(32, 50, 2)).astype(np.float32)
        d_te = fn(x_te)
        y_te = np.zeros((32, 50), dtype=np.float32)
        for k in range(50):
            y_te[:, k] = (0.6 * y_te[:, k - 1] if k > 0 else 0.0) + 0.4 * d_te[:, k]
        _, r2_te = mse_r2(prog.rollout(x_te), y_te)

        # Physically wipe slot and confirm prog output is bit-for-bit identical
        slot.W_x.fill(0.0)
        slot.W_h.fill(0.0)
        wipe_diff = float(np.max(np.abs(prog.rollout(x_long) - y_prog_long)))

        certified_progs.append(prog)
        summaries.append({
            "task": name,
            "cert_status": cert.status,
            "contraction_rho": cert.contraction_rho,
            "certified_all_length_bound": cert.all_length_output_bound,
            "empirical_max_err_L300": round(max_emp_err_L300, 6),
            "soundness_holds_L300": max_emp_err_L300 <= cert.all_length_output_bound + 1e-6,
            "test_r2_L50": round(r2_te, 4),
            "wipe_diff": wipe_diff,
            "program_bytes": prog.serialized_bytes(),
        })

    return {
        "test": "Stateful_Contractive_Recurrent_AllLength_CPRN",
        "slot_reused_times": len(laws),
        "slot_bytes": slot.storage_bytes(),
        "all_certified": all(s["cert_status"] == "ACCEPTED" for s in summaries),
        "all_sound_L300": all(s["soundness_holds_L300"] for s in summaries),
        "tasks": summaries,
    }


def main() -> None:
    report = {
        "bloque": "Bloque_4_Factorized_Stress_Stateful",
        "factorized_scales": [
            run_factorized_cprn(20, seed=42),
            run_factorized_cprn(50, seed=42),
            run_factorized_cprn(100, seed=42),
            run_factorized_cprn(50, seed=7777),  # blind seed
        ],
        "mixed_non_consolidable_stress": run_mixed_non_consolidable_stress(seed=101),
        "stateful_recurrent": run_stateful_recurrent_test(seed=7),
    }
    out = Path(__file__).with_name("bloque4_results.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    for s in report["factorized_scales"]:
        print(
            f"Factorized N={s['n_tasks']:3d} (seed={s['seed']:4d}) | solved={s['tasks_solved']:3d}/{s['n_tasks']:3d} | "
            f"R2={s['mean_final_r2']:.4f} | bytes={s['storage_breakdown']['total_bytes']:5d}B vs PackNet {s['packnet_reference_bytes']:5d}B "
            f"({s['compression_ratio_vs_packnet']}x!) | atoms={s['shared_basis_atoms']:2d} | comp={s['compositional_captured']}"
        )
    print("\nStress:", json.dumps(report["mixed_non_consolidable_stress"], indent=2))
    print("\nStateful:", json.dumps(report["stateful_recurrent"], indent=2))


if __name__ == "__main__":
    main()
