# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""
INV-00.04: Quantitative Amdahl & Total-Cost Utility Simulator for CPRN.

Models realistic inference speedup (with routing overhead), amortized
consolidation/verification cost, break-even call horizon N*, and minimum
consolidable fraction f* needed to beat ALREADY-OPTIMIZED real-world rivals
(prompt caching, vLLM speculative decoding, quantization, etc.).

Zero hype: if CPRN cannot beat the optimized rival even at N -> infinity,
the model explicitly reports N* = null (never breaks even).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Scenario:
    name: str
    domain: str
    consolidable_fraction_f: float       # f in [0, 1]
    consolidated_speedup_Sc: float       # speedup on consolidated portion (> 1)
    routing_overhead_r: float            # router cost as fraction of 1 base inference
    rival_existing_speedup: float        # e.g. 2.0x for vLLM spec-dec + cache
    consolidation_cost_in_calls: float   # discovery + synthesis + formal verification cost in units of base calls
    typical_horizon_calls: float         # realistic lifetime invocations N
    notes: str


@dataclass(frozen=True)
class ScenarioResult:
    name: str
    domain: str
    f: float
    Sc: float
    r_route: float
    rival_speedup: float
    consolidation_cost_calls: float
    horizon_calls: float
    ideal_amdahl_speedup: float
    realistic_cprn_speedup: float
    net_speedup_vs_rival_asymptotic: float
    min_f_to_tie_rival: float | None
    breakeven_calls_vs_rival: float | None
    total_cost_ratio_at_horizon: float   # < 1.0 means CPRN is cheaper than optimized rival
    verdict: str


def ideal_amdahl_speedup(f: float, sc: float) -> float:
    if not (0.0 <= f <= 1.0):
        raise ValueError(f"f must be in [0, 1], got {f}")
    if sc <= 0.0:
        raise ValueError(f"Sc must be > 0, got {sc}")
    return 1.0 / ((1.0 - f) + f / sc)


def realistic_cprn_cost_per_call(f: float, sc: float, r_route: float) -> float:
    if not (0.0 <= f <= 1.0):
        raise ValueError(f"f must be in [0, 1], got {f}")
    if sc <= 0.0 or r_route < 0.0:
        raise ValueError("Invalid Sc or r_route")
    return (1.0 - f) + (f / sc) + r_route


def min_consolidable_fraction_to_tie(
    sc: float, r_route: float, rival_speedup: float
) -> float | None:
    """Minimum f in [0, 1] such that realistic_cprn_cost_per_call <= 1 / rival_speedup."""
    if sc <= 1.0:
        return None
    target_cost = 1.0 / rival_speedup
    # (1 - f) + f/Sc + r_route <= target_cost
    # 1 + r_route - target_cost <= f * (1 - 1/Sc)
    numerator = 1.0 + r_route - target_cost
    denom = 1.0 - 1.0 / sc
    if numerator <= 0.0:
        return 0.0
    f_star = numerator / denom
    if f_star > 1.0:
        return None  # Impossible even at f = 1.0
    return f_star


def evaluate_scenario(s: Scenario) -> ScenarioResult:
    ideal = ideal_amdahl_speedup(s.consolidable_fraction_f, s.consolidated_speedup_Sc)
    t_cprn = realistic_cprn_cost_per_call(
        s.consolidable_fraction_f, s.consolidated_speedup_Sc, s.routing_overhead_r
    )
    real_speedup = 1.0 / t_cprn
    t_rival = 1.0 / s.rival_existing_speedup
    asymp_vs_rival = t_rival / t_cprn

    f_star = min_consolidable_fraction_to_tie(
        s.consolidated_speedup_Sc, s.routing_overhead_r, s.rival_existing_speedup
    )

    savings_per_call = t_rival - t_cprn
    if savings_per_call > 0.0:
        n_star: float | None = s.consolidation_cost_in_calls / savings_per_call
    else:
        n_star = None

    total_cprn = s.consolidation_cost_in_calls + s.typical_horizon_calls * t_cprn
    total_rival = s.typical_horizon_calls * t_rival
    cost_ratio = total_cprn / total_rival

    if n_star is None:
        verdict = "NO_VIABLE_COMPUTE: rival optimizado ya es mas barato por llamada incluso a N -> inf"
    elif cost_ratio >= 1.0:
        verdict = (
            f"NO_AMORTIZADO_EN_HORIZONTE: requiere N*={n_star:.2e} llamadas "
            f"(horizonte tipico {s.typical_horizon_calls:.2e})"
        )
    elif cost_ratio >= 0.85:
        verdict = "MARGINAL: ahorro total < 15% frente al rival optimizado; solo justifica por garantias/plasticidad"
    else:
        verdict = f"VIABLE_ECONOMICO: ahorro neto {(1.0 - cost_ratio) * 100:.1f}% sobre rival optimizado"

    return ScenarioResult(
        name=s.name,
        domain=s.domain,
        f=s.consolidable_fraction_f,
        Sc=s.consolidated_speedup_Sc,
        r_route=s.routing_overhead_r,
        rival_speedup=s.rival_existing_speedup,
        consolidation_cost_calls=s.consolidation_cost_in_calls,
        horizon_calls=s.typical_horizon_calls,
        ideal_amdahl_speedup=round(ideal, 4),
        realistic_cprn_speedup=round(real_speedup, 4),
        net_speedup_vs_rival_asymptotic=round(asymp_vs_rival, 4),
        min_f_to_tie_rival=None if f_star is None else round(f_star, 4),
        breakeven_calls_vs_rival=None if n_star is None else round(n_star, 1),
        total_cost_ratio_at_horizon=round(cost_ratio, 4),
        verdict=verdict,
    )


DEFAULT_SCENARIOS: list[Scenario] = [
    Scenario(
        name="LLM Frontera (ChatGPT/Claude + Prompt Caching 3x)",
        domain="Frontier LLM API",
        consolidable_fraction_f=0.40,
        consolidated_speedup_Sc=10.0,
        routing_overhead_r=0.05,
        rival_existing_speedup=3.0,  # Prompt caching + small-model routing
        consolidation_cost_in_calls=50_000.0,
        typical_horizon_calls=1_000_000.0,
        notes="Representa carga mixta generalista donde prompt caching ya reduce 66% el coste.",
    ),
    Scenario(
        name="LLM Abierto (Qwen/Llama + vLLM Prefix Cache + SpecDec 2.2x) - Conservador",
        domain="Open-Weight LLM (vLLM)",
        consolidable_fraction_f=0.50,
        consolidated_speedup_Sc=10.0,
        routing_overhead_r=0.04,
        rival_existing_speedup=2.2,
        consolidation_cost_in_calls=200_000.0,
        typical_horizon_calls=10_000_000.0,
        notes="Submecanismos internos consolidables en 50% del tiempo frente a vLLM optimizado.",
    ),
    Scenario(
        name="LLM Abierto (Qwen/Llama + vLLM 2.2x) - Dominio Estructurado (f=0.80)",
        domain="Open-Weight LLM (Structured Workload)",
        consolidable_fraction_f=0.80,
        consolidated_speedup_Sc=15.0,
        routing_overhead_r=0.03,
        rival_existing_speedup=2.2,
        consolidation_cost_in_calls=200_000.0,
        typical_horizon_calls=10_000_000.0,
        notes="Carga altamente repetitiva/algoritmica (80% consolidable) con verificacion amortizada.",
    ),
    Scenario(
        name="Robotica Autonoma en Borde (Hardware Fijo, Control Continuo)",
        domain="Edge Robotics",
        consolidable_fraction_f=0.75,
        consolidated_speedup_Sc=12.0,
        routing_overhead_r=0.02,
        rival_existing_speedup=1.5,  # Quantization + TensorRT
        consolidation_cost_in_calls=500_000.0,
        typical_horizon_calls=50_000_000.0,
        notes="Control a 50-100Hz durante meses; la ventaja clave adicional es reciclaje de capacidad embarcada.",
    ),
    Scenario(
        name="Automatizacion Empresarial (Odoo - Flujos Repetitivos Auditables)",
        domain="Enterprise (Odoo)",
        consolidable_fraction_f=0.85,
        consolidated_speedup_Sc=20.0,
        routing_overhead_r=0.02,
        rival_existing_speedup=2.0,  # Small fine-tuned model + cache
        consolidation_cost_in_calls=100_000.0,
        typical_horizon_calls=2_000_000.0,
        notes="Solo supera a codigo escrito a mano si las reglas cambian continuamente y se descubren de datos.",
    ),
    Scenario(
        name="IA Cientifica (Leyes Fisicas / Sistemas Dinamicos Reutilizables)",
        domain="Scientific Discovery",
        consolidable_fraction_f=0.85,
        consolidated_speedup_Sc=25.0,
        routing_overhead_r=0.01,
        rival_existing_speedup=1.4,  # Compiled surrogate / PINN
        consolidation_cost_in_calls=50_000.0,
        typical_horizon_calls=5_000_000.0,
        notes="Leyes cortas, altisima compresion (Delta B >> 0) y reutilizacion composicional.",
    ),
]


def run_all() -> dict:
    results = [evaluate_scenario(s) for s in DEFAULT_SCENARIOS]
    amdahl_grid = []
    for f in (0.2, 0.5, 0.7, 0.8, 0.9):
        for sc in (5.0, 10.0, 20.0):
            amdahl_grid.append(
                {
                    "f": f,
                    "Sc": sc,
                    "ideal_speedup": round(ideal_amdahl_speedup(f, sc), 4),
                    "with_3pct_router": round(1.0 / realistic_cprn_cost_per_call(f, sc, 0.03), 4),
                }
            )
    return {
        "scenarios": [asdict(r) for r in results],
        "amdahl_grid": amdahl_grid,
    }


def main() -> None:
    report = run_all()
    out_path = Path(__file__).with_name("utility_simulation.json")
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path}")
    for r in report["scenarios"]:
        print(
            f"- {r['name']}: ideal={r['ideal_amdahl_speedup']}x, "
            f"real={r['realistic_cprn_speedup']}x, "
            f"vs_rival={r['net_speedup_vs_rival_asymptotic']}x, "
            f"f*={r['min_f_to_tie_rival']}, "
            f"N*={r['breakeven_calls_vs_rival']}, "
            f"ratio@H={r['total_cost_ratio_at_horizon']} -> {r['verdict']}"
        )


if __name__ == "__main__":
    main()
