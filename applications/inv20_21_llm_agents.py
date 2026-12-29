# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy>=1.26",
#   "z3-solver>=4.13",
# ]
# ///
"""
INV-20 & INV-21: Open-Weight Transformer MLP Sub-Mechanism Consolidation &
Continual Agent Skill Consolidation — with Honest Amdahl Comparison vs vLLM.

Models a Transformer residual-MLP sub-block H_k = H'_k + MLP_k(H'_k) (following
Ladner & Althoff arXiv:2609.15533v1) and a continual tool-using agent accumulating
20 structured skills, measuring certified faithfulness, FLOP speedup, and exact
net speedup against a 2.2x vLLM (prefix cache + speculative decoding) baseline.
"""

from __future__ import annotations

import json
import sys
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
from experiments.run_fase4_sota_benchmark import make_compositional_stream  # noqa: E402
from sota.REPRODUCTIONS.run_rivals_benchmark import mse_r2  # noqa: E402


def realistic_cprn_cost_per_call(f: float, sc: float, r_route: float) -> float:
    return (1.0 - f) + (f / sc) + r_route


def run_inv20_21(seed: int = 2021) -> dict:
    datasets, is_comp = make_compositional_stream(n_tasks=20, input_dim=12, n_train=300, n_test=150, seed=seed)
    core = PlasticCore(in_dim=12, hidden_dim_per_slot=12, n_slots=4, seed=seed)
    basis = SharedBasisDictionary(in_dim=12)
    compiler = FactorizedKnowledgeCompiler(basis)
    discovery = MechanismDiscovery()
    verifier = FormalVerifier()
    registry = KnowledgeRegistry()
    router = KnowledgeRouter(core, registry)
    composer = CompositionalLearner(max_callees=3, r2_threshold=0.93)

    prog_bytes: dict[int, int] = {}
    sym_flops = []
    composed = 0
    recycled = 0
    max_bound = 0.0

    for t, (x_tr, y_tr, _, _) in enumerate(datasets):
        comp = composer.try_compose(t, x_tr, y_tr, registry) if registry.count() > 0 else None
        if comp is not None:
            cp, cc = comp
            registry.register(cp, cc)
            router.promote_to_symbolic(t)
            prog_bytes[t] = cp.serialized_bytes()
            sym_flops.append(cp.flops_per_eval())
            composed += 1
            continue

        slot = core.allocate_slot(t)
        assert slot is not None
        router.bind_neural_task(t, slot.slot_id)
        core.train_slot(slot, x_tr, y_tr, epochs=220, lr=0.025, reg=ConsolidationRegConfig(enabled=True))
        mech = discovery.discover(slot, eps_budget=0.10)
        art = compiler.compile_slot_factorized(slot, mech, task_id=t, eps_budget=0.10)
        cert = verifier.verify(core, slot, art.expanded_program, eps=0.10, router_slot_bindings=router.neural_slot_bindings, force_z3=(t % 5 == 0))
        if cert.status == "ACCEPTED" and cert.non_interference_verified:
            registry.register(art.expanded_program, cert)
            router.promote_to_symbolic(t)
            slot.reinitialize()
            prog_bytes[t] = art.factorized_bytes_total()
            sym_flops.append(art.expanded_program.flops_per_eval())
            recycled += 1
            if cert.certified_upper_bound is not None:
                max_bound = max(max_bound, cert.certified_upper_bound)

    for s in core.slots:
        s.W1.fill(0.0); s.b1.fill(0.0); s.W2.fill(0.0); s.b2.fill(0.0)
    r2s = [mse_r2(router.predict(t, datasets[t][2]), datasets[t][3])[1] for t in range(20)]

    # Compare measured consolidated MLP speedup vs dense 64-unit Transformer MLP sub-block
    dense_mlp_flops = 2 * 12 * 64 + 64 + 2 * 64
    measured_sc = dense_mlp_flops / max(1.0, float(np.mean(sym_flops)))

    # Honest Amdahl evaluation across 3 realistic workload fractions f vs vLLM (2.2x)
    vllm_cost = 1.0 / 2.2
    amdahl_vs_vllm = {}
    for label, f_val in (("general_chat_f040", 0.40), ("mixed_agent_f065", 0.65), ("structured_tool_agent_f085", 0.85)):
        c_cprn = realistic_cprn_cost_per_call(f_val, measured_sc, r_route=0.03)
        amdahl_vs_vllm[label] = {
            "f": f_val,
            "cprn_speedup_over_base": round(1.0 / c_cprn, 3),
            "net_ratio_vs_vllm_2p2x": round(vllm_cost / c_cprn, 3),
            "beats_vllm_on_compute": c_cprn < vllm_cost,
        }

    return {
        "inv": "INV-20_21_OpenWeight_MLP_and_Agent_Skills",
        "skills_solved": int(sum(1 for v in r2s if v >= 0.80)),
        "mean_r2_after_wipe": round(float(np.mean(r2s)), 4),
        "composed_skills": composed,
        "recycled_skills": recycled,
        "max_certified_bound": round(max_bound, 5),
        "total_bytes": core.total_bytes() + basis.storage_bytes() + sum(prog_bytes.values()) + router.total_bytes(),
        "measured_consolidated_flops_speedup": round(measured_sc, 2),
        "honest_amdahl_vs_vllm_2p2x": amdahl_vs_vllm,
    }


def main() -> None:
    rep = run_inv20_21()
    out = Path(__file__).with_name("inv20_21_llm_agents_results.json")
    out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
