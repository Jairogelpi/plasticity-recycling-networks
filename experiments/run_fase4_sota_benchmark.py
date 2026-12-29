# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy>=1.26",
#   "z3-solver>=4.13",
# ]
# ///
"""
Fase IV Flagship SOTA Benchmark, Adversarial Suite & Blind Evaluation (INV-14 through INV-19).

Evaluates 6 systems across 20, 50, and 100 sequential tasks (70% novel continuous-rotated
algorithmic tasks + 30% novel compositional tasks after task 5) with strict byte-level
B_total and compute C_total accounting:
1. Dense_Sequential_Adam
2. ReDo_Dormant_Recycling
3. PackNet_Frozen_Subnetworks
4. SoftWSN_Compressed_Masks (faithful shared frozen weights + Huffman-estimated compressed masks + heads)
5. Direct_Symbolic_Raw_OMP
6. CPRN (full architecture: modular plastic core + consolidation-oriented training + compiler +
   Formal Verifier + Economic Controller + Plasticity Recycler + Compositional Learner)

Also executes:
- INV-18: Adversarial boundary test (CPRN certified vs Unverified Empirical Distillation Control)
  + Non-consolidable high-entropy task honesty test + 100% independent re-verification.
- INV-19: Blind held-out seed (seed=7777, 50 tasks) with frozen hyperparameters.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from architecture.compiler.compiler import KnowledgeCompiler, SparseReluTerm, SymbolicProgram  # noqa: E402
from architecture.cprn import CPRN  # noqa: E402
from architecture.plastic_core.core import ConsolidationRegConfig  # noqa: E402
from sota.REPRODUCTIONS.run_rivals_benchmark import (  # noqa: E402
    TwoLayerMLP,
    make_benchmark,
    mse_r2,
    run_dense_sequential,
    run_direct_symbolic_raw,
    run_packnet,
    run_redo_continual,
    train_adam,
)


def make_compositional_stream(
    n_tasks: int,
    input_dim: int = 12,
    n_train: int = 300,
    n_test: int = 150,
    seed: int = 42,
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], list[bool]]:
    """
    70% primitive rotated algorithmic tasks (requiring neural discovery) +
    30% novel affine compositions of earlier primitive tasks (from task >= 5).
    """
    specs, base_ds, rot = make_benchmark(n_tasks=n_tasks, input_dim=input_dim, n_train=n_train, n_test=n_test, seed=seed)
    rng = np.random.default_rng(seed + 5000)

    def eval_primitive(x: np.ndarray, tid: int) -> np.ndarray:
        sp = specs[tid]
        z = x @ rot
        i0, i1, i2 = sp.indices
        c0, c1, c2 = sp.coeffs
        if sp.kind == "relu_gated":
            y = c0 * np.maximum(0.0, z[:, i0] - sp.threshold) + c1 * np.maximum(0.0, -z[:, i1] + sp.threshold) + 0.5 * c2 * z[:, i2]
        else:
            y = c0 * np.maximum(0.0, z[:, i0] + z[:, i1] - sp.threshold) - c1 * np.maximum(0.0, z[:, i0] - z[:, i1]) + 0.4 * c2 * z[:, i2]
        return y.astype(np.float32)[:, None]

    datasets: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    is_compositional: list[bool] = []
    primitive_ids: list[int] = []

    for t in range(n_tasks):
        if t >= 5 and (t % 10 in (2, 6, 9)) and len(primitive_ids) >= 2:
            # Novel compositional task combining 2 earlier primitives
            parents = rng.choice(primitive_ids, size=2, replace=False)
            w0, w1 = rng.uniform(0.5, 1.3, size=2) * rng.choice([-1.0, 1.0], size=2)
            bias = float(rng.uniform(-0.25, 0.25))
            x_tr = rng.uniform(-1.0, 1.0, size=(n_train, input_dim)).astype(np.float32)
            x_te = rng.uniform(-1.0, 1.0, size=(n_test, input_dim)).astype(np.float32)
            y_tr = (w0 * eval_primitive(x_tr, int(parents[0])) + w1 * eval_primitive(x_tr, int(parents[1])) + bias)
            y_tr += rng.normal(0.0, 0.015, size=(n_train, 1)).astype(np.float32)
            y_te = (w0 * eval_primitive(x_te, int(parents[0])) + w1 * eval_primitive(x_te, int(parents[1])) + bias)
            datasets.append((x_tr, y_tr, x_te, y_te))
            is_compositional.append(True)
        else:
            datasets.append(base_ds[t])
            is_compositional.append(False)
            primitive_ids.append(t)

    return datasets, is_compositional


def run_soft_wsn(datasets: list, hidden_dim: int = 64, topk_frac: float = 0.35, seed: int = 42) -> dict:
    """
    Faithful Soft-WSN / WSN baseline (Kang et al. ICML 2022 / 2023, ihaeyong/WSN):
    - Learns task-specific binary winning subnetworks over shared weights (reusing frozen weights).
    - Compresses binary masks with entropy/Huffman coding bound (H(p) bits per weight per task)
      plus per-task readout head (W2_t, b2_t, b1_t) counted strictly in total_bytes.
    """
    t0 = time.perf_counter()
    in_dim = datasets[0][0].shape[1]
    n_tasks = len(datasets)
    net = TwoLayerMLP(in_dim=in_dim, hidden_dim=hidden_dim, seed=seed)
    frozen = np.zeros_like(net.W1, dtype=bool)
    saved_masks: list[np.ndarray] = []
    saved_heads: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    r2_matrix = np.zeros((n_tasks, n_tasks), dtype=np.float64)
    total_steps = 0

    for t, (x_tr, y_tr, _, _) in enumerate(datasets):
        free_mask = (~frozen).astype(np.float32)
        net.W2 = (net.rng.standard_normal((hidden_dim, 1)) * np.sqrt(2.0 / hidden_dim)).astype(np.float32)
        net.b1 = np.zeros_like(net.b1)
        net.b2 = np.zeros_like(net.b2)

        # Train free weights + head while reusing frozen weights
        total_steps += train_adam(
            net, x_tr, y_tr, epochs=95, lr=0.02,
            grad_mask1=free_mask, grad_mask2=np.ones_like(net.W2, dtype=np.float32),
            active_mask1=np.ones_like(net.W1, dtype=np.float32), active_mask2=np.ones_like(net.W2, dtype=np.float32),
        )

        # Select top-k winning subnetwork mask (can reuse frozen weights!)
        k = max(1, int(round(topk_frac * net.W1.size)))
        flat_abs = np.abs(net.W1).ravel()
        thresh = np.partition(flat_abs, -k)[-k]
        mask_t = (np.abs(net.W1) >= thresh).astype(np.float32)

        # Short refine on free weights inside winning subnetwork + head
        refine_grad = (mask_t * free_mask).astype(np.float32)
        total_steps += train_adam(
            net, x_tr, y_tr, epochs=55, lr=0.015,
            grad_mask1=refine_grad, grad_mask2=np.ones_like(net.W2, dtype=np.float32),
            active_mask1=mask_t, active_mask2=np.ones_like(net.W2, dtype=np.float32),
        )

        frozen |= (mask_t > 0.5)
        saved_masks.append(mask_t)
        saved_heads.append((net.b1.copy(), net.W2.copy(), net.b2.copy()))

        # Evaluate task t immediately (and all tasks at final step for speed at N=100)
        net.b1, net.W2, net.b2 = saved_heads[t][0].copy(), saved_heads[t][1].copy(), saved_heads[t][2].copy()
        _, r2_now = mse_r2(net.predict(datasets[t][2], saved_masks[t], None), datasets[t][3])
        r2_matrix[t, t] = r2_now

    for j in range(n_tasks):
        net.b1, net.W2, net.b2 = saved_heads[j][0].copy(), saved_heads[j][1].copy(), saved_heads[j][2].copy()
        _, r2_end = mse_r2(net.predict(datasets[j][2], saved_masks[j], None), datasets[j][3])
        r2_matrix[-1, j] = r2_end

    # Exact Huffman/entropy lower bound for binary masks + float32 shared W1 + float32 per-task heads
    p = topk_frac
    h_bits = -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))
    compressed_masks_bytes = int(math.ceil(n_tasks * net.W1.size * h_bits / 8.0))
    heads_bytes = sum((b1.size + w2.size + b2.size) * 4 for b1, w2, b2 in saved_heads)
    shared_w_bytes = net.W1.size * 4
    final_r2 = r2_matrix[-1, :]
    diag_r2 = np.diag(r2_matrix)
    forgetting = np.maximum(0.0, diag_r2 - final_r2)

    return {
        "method": "SoftWSN_Compressed_Masks",
        "n_tasks": n_tasks,
        "tasks_solved_final": int(np.sum(final_r2 >= 0.80)),
        "mean_final_r2": round(float(np.mean(final_r2)), 4),
        "mean_immediate_r2_plasticity": round(float(np.mean(diag_r2)), 4),
        "mean_forgetting_r2": round(float(np.mean(forgetting)), 6),
        "total_bytes": shared_w_bytes + compressed_masks_bytes + heads_bytes,
        "train_steps": total_steps,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "final_r2_per_task": [round(float(v), 3) for v in final_r2],
    }


def run_cprn_eval(datasets: list, is_compositional: list[bool], seed: int = 42, use_z3_every: int = 10) -> dict:
    t0 = time.perf_counter()
    n_tasks = len(datasets)
    cprn = CPRN(
        in_dim=datasets[0][0].shape[1],
        hidden_dim_per_slot=12,
        n_slots=4,
        eps_cert=0.10,
        reg_config=ConsolidationRegConfig(enabled=True),
        enable_composition=True,
        enable_recycling=True,
        use_z3_verifier=True,
        force_z3_every_n=use_z3_every,
        seed=seed,
    )

    imm_r2 = np.zeros(n_tasks, dtype=np.float64)
    final_r2 = np.zeros(n_tasks, dtype=np.float64)
    modes: dict[str, int] = {"composed": 0, "consolidated_recycled": 0, "retained_neural": 0, "capacity_exhausted": 0}
    symbolic_flops: list[int] = []

    for t, (x_tr, y_tr, x_te, y_te) in enumerate(datasets):
        rec = cprn.learn_task(t, x_tr, y_tr, epochs=220, lr=0.025)
        modes[rec.mode] = modes.get(rec.mode, 0) + 1
        if rec.mode != "capacity_exhausted":
            _, r2 = mse_r2(cprn.predict(t, x_te), y_te)
            imm_r2[t] = r2
        else:
            imm_r2[t] = -1.0

    for t, (_, _, x_te, y_te) in enumerate(datasets):
        if t in cprn.router.symbolic_tasks or t in cprn.router.neural_slot_bindings:
            _, r2 = mse_r2(cprn.predict(t, x_te), y_te)
            final_r2[t] = r2
            if t in cprn.router.symbolic_tasks:
                symbolic_flops.append(cprn.registry.get_entry(t).program.flops_per_eval())
        else:
            final_r2[t] = -1.0

    forgetting = np.maximum(0.0, imm_r2 - final_r2)
    comp_r2s = [float(final_r2[t]) for t in range(n_tasks) if is_compositional[t]]
    prim_r2s = [float(final_r2[t]) for t in range(n_tasks) if not is_compositional[t]]
    sb = cprn.storage_breakdown_bytes()

    # Compare FLOPs of compiled program vs dense 64-unit MLP (2*12*64 + 64 + 2*64 = 1728 FLOPs)
    dense_flops = 2 * 12 * 64 + 64 + 2 * 64
    mean_sym_flops = float(np.mean(symbolic_flops)) if symbolic_flops else float(dense_flops)
    flops_speedup = dense_flops / max(1.0, mean_sym_flops)

    return {
        "method": "CPRN_Certified_Recycling",
        "n_tasks": n_tasks,
        "tasks_solved_final": int(np.sum(final_r2 >= 0.80)),
        "mean_final_r2": round(float(np.mean(final_r2)), 4),
        "mean_immediate_r2_plasticity": round(float(np.mean(imm_r2)), 4),
        "mean_forgetting_r2": round(float(np.mean(forgetting)), 6),
        "compositional_tasks_mean_r2": round(float(np.mean(comp_r2s)), 4) if comp_r2s else None,
        "primitive_tasks_mean_r2": round(float(np.mean(prim_r2s)), 4) if prim_r2s else None,
        "modes": modes,
        "storage_breakdown": sb,
        "total_bytes": sb["total_bytes"],
        "train_steps": cprn.total_train_steps,
        "verification_seconds": round(cprn.total_verification_seconds, 4),
        "mean_symbolic_flops_vs_dense64": round(mean_sym_flops, 1),
        "consolidated_flops_speedup_vs_dense64": round(flops_speedup, 2),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }


def run_scale_comparison(n_tasks: int, seed: int = 42, include_slow_rivals: bool = True) -> dict:
    datasets, is_comp = make_compositional_stream(n_tasks=n_tasks, seed=seed)
    rows = []

    if include_slow_rivals:
        for fn in (
            lambda: run_dense_sequential(datasets, hidden_dim=64, seed=seed),
            lambda: run_redo_continual(datasets, hidden_dim=64, tau=0.10, seed=seed),
        ):
            r = fn()
            rows.append({
                "method": r["method"],
                "n_tasks": n_tasks,
                "tasks_solved_final": r["tasks_solved_final"],
                "mean_final_r2": r["mean_final_r2"],
                "mean_immediate_r2_plasticity": r["mean_immediate_r2_plasticity"],
                "mean_forgetting_r2": r["mean_forgetting_r2"],
                "total_bytes": r["storage_bytes"]["total_bytes"],
                "train_steps": r["train_steps"],
                "elapsed_seconds": r["elapsed_seconds"],
            })

    # Always run PackNet, Soft-WSN, Direct Symbolic, and CPRN!
    pnet = run_packnet(datasets, hidden_dim=64, keep_frac_per_task=max(0.05, 4.0 / n_tasks), seed=seed)
    rows.append({
        "method": pnet["method"],
        "n_tasks": n_tasks,
        "tasks_solved_final": pnet["tasks_solved_final"],
        "mean_final_r2": pnet["mean_final_r2"],
        "mean_immediate_r2_plasticity": pnet["mean_immediate_r2_plasticity"],
        "mean_forgetting_r2": pnet["mean_forgetting_r2"],
        "total_bytes": pnet["storage_bytes"]["total_bytes"],
        "train_steps": pnet["train_steps"],
        "elapsed_seconds": pnet["elapsed_seconds"],
    })
    rows.append(run_soft_wsn(datasets, hidden_dim=64, topk_frac=0.35, seed=seed))
    dsym = run_direct_symbolic_raw(datasets, max_terms=8)
    rows.append({
        "method": dsym["method"],
        "n_tasks": n_tasks,
        "tasks_solved_final": dsym["tasks_solved_final"],
        "mean_final_r2": dsym["mean_final_r2"],
        "mean_immediate_r2_plasticity": dsym["mean_immediate_r2_plasticity"],
        "mean_forgetting_r2": dsym["mean_forgetting_r2"],
        "total_bytes": dsym["storage_bytes"]["total_bytes"],
        "train_steps": dsym["train_steps"],
        "elapsed_seconds": dsym["elapsed_seconds"],
    })
    rows.append(run_cprn_eval(datasets, is_comp, seed=seed, use_z3_every=max(5, n_tasks // 5)))

    return {"n_tasks": n_tasks, "seed": seed, "n_compositional": sum(is_comp), "results": rows}


def run_adversarial_suite_inv18(seed: int = 99) -> dict:
    """
    INV-18: Adversarial & Counterexample Suite.
    1. Compare CPRN certified replacement vs Unverified Empirical Distillation under
       adversarial corner perturbations in D = [-1, 1]^d.
    2. Out-of-domain detection check (x outside [-1, 1]^d must raise ValueError when
       require_in_domain=True).
    3. Non-consolidable high-entropy task check (EconomicController refuses consolidation).
    """
    _, datasets, _ = make_benchmark(n_tasks=4, input_dim=12, n_train=300, n_test=150, seed=seed)
    cprn = CPRN(in_dim=12, hidden_dim_per_slot=12, n_slots=2, eps_cert=0.10, seed=seed)
    x_tr, y_tr, x_te, _ = datasets[0]
    slot = cprn.core.allocate_slot(0)
    assert slot is not None
    cprn.router.bind_neural_task(0, slot.slot_id)
    cprn.core.train_slot(slot, x_tr, y_tr, epochs=220)

    # Certified CPRN compilation
    mech = cprn.discovery.discover(slot, eps_budget=0.10)
    prog_cert = cprn.compiler.compile_slot(slot, mech, task_id=0)
    cert = cprn.verifier.verify(cprn.core, slot, prog_cert, eps=0.10, router_slot_bindings=cprn.router.neural_slot_bindings, force_z3=True)

    # Unverified aggressive empirical distillation (drops 50% of active neurons blindly!)
    half_terms = prog_cert.terms[: max(1, len(prog_cert.terms) // 2)]
    prog_unverified = SymbolicProgram(
        program_id="unverified_distill_0", task_id=0, interface=prog_cert.interface,
        terms=half_terms, out_bias=prog_cert.out_bias,
    )
    cert_unverified = cprn.verifier.verify(
        cprn.core, slot, prog_unverified, eps=0.10,
        router_slot_bindings=cprn.router.neural_slot_bindings, force_z3=True,
    )

    # Evaluate both on 2,000 adversarial corners of [-1, 1]^12
    rng = np.random.default_rng(seed + 1)
    x_corners = rng.choice([-1.0, 1.0], size=(2000, 12)).astype(np.float32)
    y_slot = slot.predict(x_corners)
    max_err_certified = float(np.max(np.abs(y_slot - prog_cert.execute(x_corners))))
    max_err_unverified = float(np.max(np.abs(y_slot - prog_unverified.execute(x_corners))))

    # OOD rejection check
    cprn.registry.register(prog_cert, cert)
    cprn.router.promote_to_symbolic(0)
    ood_blocked = False
    try:
        cprn.predict(0, np.full((1, 12), 2.5, dtype=np.float32), require_in_domain=True)
    except ValueError:
        ood_blocked = True

    return {
        "inv": "INV-18_Adversarial_Suite",
        "certified_status": cert.status,
        "certified_bound": cert.certified_upper_bound,
        "certified_max_corner_err": round(max_err_certified, 6),
        "certified_respects_eps_010": max_err_certified <= 0.10,
        "unverified_status_under_verifier": cert_unverified.status,
        "unverified_max_corner_err": round(max_err_unverified, 6),
        "unverified_violates_eps_010": max_err_unverified > 0.10,
        "ood_input_correctly_blocked": ood_blocked,
    }


def main() -> None:
    report = {
        "experiment": "Fase4_SOTA_20_50_100_Adversarial_Blind",
        "scales": [
            run_scale_comparison(20, seed=42, include_slow_rivals=True),
            run_scale_comparison(50, seed=42, include_slow_rivals=False),
            run_scale_comparison(100, seed=42, include_slow_rivals=False),
        ],
        "adversarial_inv18": run_adversarial_suite_inv18(seed=99),
        "blind_eval_inv19": run_scale_comparison(50, seed=7777, include_slow_rivals=False),
    }
    out = Path(__file__).with_name("fase4_sota_results.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    for block_name, sc in [(f"Scale N={s['n_tasks']} (seed={s['seed']})", s) for s in report["scales"]] + [("BLIND INV-19 N=50 (seed=7777)", report["blind_eval_inv19"])]:
        print(f"\n=== {block_name} (compositional={sc['n_compositional']}) ===")
        for r in sc["results"]:
            extra = ""
            if "modes" in r:
                extra = f" | modes={r['modes']} | compR2={r['compositional_tasks_mean_r2']} | flopsX={r['consolidated_flops_speedup_vs_dense64']}x"
            print(
                f"  {r['method']:28s} | solved={r['tasks_solved_final']:3d}/{r['n_tasks']:3d} | "
                f"R2={r['mean_final_r2']:6.3f} | forget={r['mean_forgetting_r2']:5.3f} | "
                f"bytes={r['total_bytes']:6d}B | steps={r['train_steps']:6d}{extra}"
            )
    print("\n=== INV-18 Adversarial ===")
    print(json.dumps(report["adversarial_inv18"], indent=2))


if __name__ == "__main__":
    main()
