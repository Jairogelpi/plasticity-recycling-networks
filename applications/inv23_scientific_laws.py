# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy>=1.26",
#   "z3-solver>=4.13",
# ]
# ///
"""
INV-23: Scientific Law Discovery & Continuous Physical Systems with CPRN.

12 sequential physical/dynamical laws (8 primitive laws + 4 composite laws)
over continuous inputs x in [-1, 1]^6 with measurement noise:
Compares Factorized CPRN (n_slots=2) vs PackNet vs Direct Symbolic Raw OMP.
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
from architecture.knowledge_registry.registry import KnowledgeRegistry  # noqa: E402
from architecture.mechanism_discovery.discovery import MechanismDiscovery  # noqa: E402
from architecture.plastic_core.core import ConsolidationRegConfig, PlasticCore  # noqa: E402
from architecture.router.router import KnowledgeRouter  # noqa: E402
from architecture.verifier.formal_verifier import FormalVerifier  # noqa: E402
from sota.REPRODUCTIONS.run_rivals_benchmark import mse_r2, run_direct_symbolic_raw, run_packnet  # noqa: E402


def make_physics_suite(seed: int = 23) -> tuple[list[str], list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    rng = np.random.default_rng(seed)
    d = 6
    names = [
        "1_Diode_Threshold_IV",
        "2_Elastic_Deadzone_Hooke",
        "3_Kinetic_Piecewise_Energy",
        "4_Thermal_Cooling_Rectified",
        "5_Michaelis_Menten_Saturation",
        "6_Drag_Threshold_Force",
        "7_Bilinear_Flux_Coupling",
        "8_Friction_Coulomb_Clamp",
        "9_Composite_ElectroThermal",
        "10_Composite_Mechanical_Total",
        "11_Composite_Biochem_Transport",
        "12_Composite_Coupled_System",
    ]

    def f1(x): return 1.4 * np.maximum(0.0, x[:, 0] - 0.15)
    def f2(x): return 1.2 * np.maximum(0.0, x[:, 1] - 0.2) - 1.1 * np.maximum(0.0, -x[:, 1] - 0.2)
    def f3(x): return 0.9 * (x[:, 2] ** 2) + 0.3 * x[:, 0]
    def f4(x): return 0.8 * np.maximum(0.0, x[:, 3] - x[:, 4]) + 0.25 * x[:, 3]
    def f5(x):
        s = (x[:, 4] + 1.05)  # positive substrate [0.05, 2.05]
        return 1.6 * s / (0.6 + s) - 0.8
    def f6(x): return 1.1 * np.maximum(0.0, x[:, 5] + 0.1) + 0.5 * x[:, 2]
    def f7(x): return 0.9 * np.maximum(0.0, x[:, 0] + x[:, 3]) - 0.7 * np.maximum(0.0, x[:, 0] - x[:, 3])
    def f8(x): return np.clip(1.3 * x[:, 1] - 0.5 * x[:, 5], -0.9, 0.9)

    fns = [
        f1, f2, f3, f4, f5, f6, f7, f8,
        lambda x: 0.8 * f1(x) + 0.9 * f4(x) + 0.1,
        lambda x: 1.1 * f2(x) + 0.7 * f6(x) - 0.15,
        lambda x: 0.9 * f5(x) + 0.6 * f7(x),
        lambda x: 0.7 * f1(x) + 0.8 * f8(x) + 0.5 * f3(x),
    ]

    datasets = []
    for fn in fns:
        x_tr = rng.uniform(-1.0, 1.0, size=(360, d)).astype(np.float32)
        x_te = rng.uniform(-1.0, 1.0, size=(180, d)).astype(np.float32)
        y_tr = fn(x_tr).astype(np.float32)[:, None] + rng.normal(0.0, 0.015, size=(360, 1)).astype(np.float32)
        y_te = fn(x_te).astype(np.float32)[:, None]
        datasets.append((x_tr, y_tr, x_te, y_te))
    return names, datasets


def run_inv23(seed: int = 23) -> dict:
    t0 = time.perf_counter()
    names, datasets = make_physics_suite(seed=seed)
    n_tasks = len(datasets)
    d = datasets[0][0].shape[1]

    core = PlasticCore(in_dim=d, hidden_dim_per_slot=10, n_slots=2, seed=seed)
    basis = SharedBasisDictionary(in_dim=d)
    compiler = FactorizedKnowledgeCompiler(basis)
    discovery = MechanismDiscovery()
    verifier = FormalVerifier()
    registry = KnowledgeRegistry()
    router = KnowledgeRouter(core, registry)
    composer = CompositionalLearner(max_callees=3, r2_threshold=0.94)

    prog_bytes: dict[int, int] = {}
    task_logs = []
    total_steps = 0

    for t, (x_tr, y_tr, x_te, y_te) in enumerate(datasets):
        comp = composer.try_compose(t, x_tr, y_tr, registry) if registry.count() > 0 else None
        if comp is not None:
            cp, cc = comp
            registry.register(cp, cc)
            router.promote_to_symbolic(t)
            prog_bytes[t] = cp.serialized_bytes()
            _, r2 = mse_r2(router.predict(t, x_te), y_te)
            task_logs.append({"law": names[t], "mode": "composed", "r2": round(r2, 4), "bytes": prog_bytes[t], "steps": 0})
            continue

        slot = core.allocate_slot(t)
        assert slot is not None
        router.bind_neural_task(t, slot.slot_id)
        info = core.train_slot(slot, x_tr, y_tr, epochs=240, lr=0.025, reg=ConsolidationRegConfig(enabled=True))
        total_steps += info["steps"]
        mech = discovery.discover(slot, eps_budget=0.10)
        art = compiler.compile_slot_factorized(slot, mech, task_id=t, eps_budget=0.10)
        cert = verifier.verify(core, slot, art.expanded_program, eps=0.10, router_slot_bindings=router.neural_slot_bindings, force_z3=(t % 4 == 0))
        if cert.status == "ACCEPTED" and cert.non_interference_verified:
            registry.register(art.expanded_program, cert)
            router.promote_to_symbolic(t)
            slot.reinitialize()
            prog_bytes[t] = art.factorized_bytes_total()
            mode = "consolidated_recycled"
        else:
            mode = "retained_neural"
        _, r2 = mse_r2(router.predict(t, x_te), y_te)
        task_logs.append({"law": names[t], "mode": mode, "r2": round(r2, 4), "bytes": prog_bytes.get(t, 0), "steps": info["steps"], "cert": cert.status})

    # Wipe PlasticCore completely to verify 100% independence of symbolic laws
    for s in core.slots:
        s.W1.fill(0.0); s.b1.fill(0.0); s.W2.fill(0.0); s.b2.fill(0.0)
    r2_after_wipe = [mse_r2(router.predict(t, datasets[t][2]), datasets[t][3])[1] for t in range(n_tasks)]
    cprn_bytes = core.total_bytes() + basis.storage_bytes() + sum(prog_bytes.values()) + router.total_bytes()

    # Rivals
    packnet = run_packnet(datasets, hidden_dim=48, keep_frac_per_task=0.22, seed=seed)
    sym_raw = run_direct_symbolic_raw(datasets, max_terms=8)

    return {
        "inv": "INV-23_Scientific_Law_Discovery",
        "n_laws": n_tasks,
        "cprn": {
            "laws_solved_r2_ge_085": int(sum(1 for v in r2_after_wipe if v >= 0.85)),
            "mean_final_r2_after_wipe": round(float(np.mean(r2_after_wipe)), 4),
            "composed_laws": sum(1 for x in task_logs if x["mode"] == "composed"),
            "total_bytes": cprn_bytes,
            "train_steps": total_steps,
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
        },
        "packnet": {
            "laws_solved_r2_ge_085": int(sum(1 for v in packnet["final_r2_per_task"] if v >= 0.85)),
            "mean_final_r2": packnet["mean_final_r2"],
            "total_bytes": packnet["storage_bytes"]["total_bytes"],
        },
        "direct_symbolic_raw": {
            "laws_solved_r2_ge_085": int(sum(1 for v in sym_raw["final_r2_per_task"] if v >= 0.85)),
            "mean_final_r2": sym_raw["mean_final_r2"],
            "total_bytes": sym_raw["storage_bytes"]["total_bytes"],
        },
        "per_law": task_logs,
    }


def main() -> None:
    rep = run_inv23()
    out = Path(__file__).with_name("inv23_scientific_laws_results.json")
    out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    print("CPRN:", rep["cprn"])
    print("PackNet:", rep["packnet"])
    print("DirectSym:", rep["direct_symbolic_raw"])


if __name__ == "__main__":
    main()
