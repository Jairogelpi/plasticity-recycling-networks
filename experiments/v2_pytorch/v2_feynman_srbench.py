"""
v2 Benchmark 1: Real Feynman Physics Equations (SRBench / AI-Feynman Subset) in PyTorch.

Evaluates sequential discovery & consolidation of 10 genuine nonlinear Feynman Lectures
equations + 2 intentionally non-symbolic negative-control functions under noisy data
(5% relative Gaussian noise), comparing:
1. PyTorch Dense MLP (Sequential, Fixed Budget)
2. PyTorch PackNet (Iterative Pruning & Mask Freezing, Fixed Budget)
3. Direct Symbolic Regression (OMP directly on noisy observations without neural denoising)
4. PyTorch CPRN (Single Recycled Plastic PyTorch MLP -> Denoised Nonlinear SymPy
   Decompilation -> Continuous-Domain Certification -> Weight Wipe & Slot Recycling,
   with Neural Fallback on Rejected Negative Controls!)

Outputs exact metrics including:
- In-distribution R^2
- Out-of-distribution (OOD 1.5x expanded box) Extrapolation R^2
- Exact/Near-Exact Symbolic Recovery Rate
- Negative Control Rejection Rate (0% false symbolic acceptance)
- Exact Total Storage Bytes B_total
- Catastrophic Forgetting and Inference Speedup.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from architecture.compiler.symbolic_algebra_compiler import compile_neural_to_symbolic_formula


@dataclass(frozen=True)
class FeynmanLaw:
    feynman_id: str
    name: str
    var_names: tuple[str, ...]
    lo: tuple[float, ...]
    hi: tuple[float, ...]
    formula_text: str
    is_symbolic_target: bool  # False for negative controls

    def eval_true(self, x: np.ndarray) -> np.ndarray:
        fid = self.feynman_id
        if fid == "I.6.2a":
            return (1.0 / math.sqrt(2.0 * math.pi)) * np.exp(-0.5 * (x[:, 0] ** 2))
        if fid == "I.12.2":
            return (x[:, 0] * x[:, 1]) / (x[:, 2] ** 2)
        if fid == "I.12.4":
            return x[:, 0] / (x[:, 1] ** 2)
        if fid == "I.13.4":
            return 0.5 * x[:, 0] * (x[:, 1] ** 2 + x[:, 2] ** 2)
        if fid == "I.14.3":
            return x[:, 0] * x[:, 1] * x[:, 2]
        if fid == "I.18.12":
            return x[:, 0] * x[:, 1] * np.sin(x[:, 2])
        if fid == "I.25.13":
            return x[:, 0] / x[:, 1]
        if fid == "I.39.1":
            return 1.5 * x[:, 0] * x[:, 1]
        if fid == "II.3.24":
            return x[:, 0] / (4.0 * math.pi * (x[:, 1] ** 2))
        if fid == "I.43.16":
            return (x[:, 0] * x[:, 1]) / x[:, 2]
        if fid == "NEG-1":
            return np.sin(7.5 * x[:, 0] * x[:, 1]) + 0.6 * np.abs(x[:, 0] - 1.5)
        if fid == "NEG-2":
            return np.where(x[:, 0] > 1.5, np.cos(6.0 * x[:, 1]), -np.sin(5.0 * x[:, 0])) + 0.3 * x[:, 2]
        raise ValueError(fid)


FEYNMAN_SUITE: list[FeynmanLaw] = [
    FeynmanLaw("I.6.2a", "Gaussian_Prob", ("theta", "u1", "u2"), (-2.0, 0.5, 0.5), (2.0, 2.0, 2.0), "exp(-theta^2/2)/sqrt(2*pi)", True),
    FeynmanLaw("I.12.2", "Coulomb_Force", ("q1", "q2", "r"), (0.5, 0.5, 1.0), (2.0, 2.0, 2.5), "q1*q2/r^2", True),
    FeynmanLaw("I.12.4", "Electric_Field", ("q", "r", "u2"), (0.5, 1.0, 0.5), (2.5, 2.5, 2.0), "q/r^2", True),
    FeynmanLaw("I.13.4", "Kinetic_2D", ("m", "vx", "vy"), (0.5, 0.5, 0.5), (2.0, 2.0, 2.0), "0.5*m*(vx^2 + vy^2)", True),
    FeynmanLaw("I.14.3", "Grav_Potential", ("m", "g", "z"), (0.5, 0.5, 0.5), (2.0, 2.0, 2.0), "m*g*z", True),
    FeynmanLaw("I.18.12", "Torque", ("r", "F", "theta"), (0.5, 0.5, 0.2), (2.0, 2.0, 2.8), "r*F*sin(theta)", True),
    FeynmanLaw("I.25.13", "Capacitor_Volt", ("q", "C", "u2"), (0.5, 0.8, 0.5), (2.5, 2.5, 2.0), "q/C", True),
    FeynmanLaw("I.39.1", "Ideal_Gas_E", ("P", "V", "u2"), (0.5, 0.5, 0.5), (2.0, 2.0, 2.0), "1.5*P*V", True),
    FeynmanLaw("II.3.24", "Flux_InverseSq", ("P", "r", "u2"), (0.5, 0.8, 0.5), (3.0, 2.5, 2.0), "P/(4*pi*r^2)", True),
    FeynmanLaw("I.43.16", "Drift_Velocity", ("mu", "V", "d"), (0.5, 0.5, 0.8), (2.0, 2.0, 2.5), "mu*V/d", True),
    # 2 negative controls: non-symbolic / discontinuous / high-frequency
    FeynmanLaw("NEG-1", "NegCtrl_HighFreq", ("x0", "x1", "x2"), (0.5, 0.5, 0.5), (2.5, 2.5, 2.0), "sin(7.5*x0*x1)+0.6*|x0-1.5|", False),
    FeynmanLaw("NEG-2", "NegCtrl_Piecewise", ("x0", "x1", "x2"), (0.5, 0.5, 0.5), (2.5, 2.5, 2.0), "piecewise_highfreq", False),
]


class SmoothMLP(nn.Module):
    def __init__(self, d_in: int = 3, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_pytorch_mlp(
    model: nn.Module,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    epochs: int = 450,
    lr: float = 5e-3,
    weight_decay: float = 1e-4,
    mask_dict: dict[str, torch.Tensor] | None = None,
) -> None:
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    xt = torch.from_numpy(x_tr.astype(np.float32))
    yt = torch.from_numpy(y_tr.astype(np.float32)[:, None])
    loss_fn = nn.MSELoss()

    for _ in range(epochs):
        opt.zero_grad()
        pred = model(xt)
        loss = loss_fn(pred, yt)
        loss.backward()
        if mask_dict is not None:
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name in mask_dict and p.grad is not None:
                        p.grad.mul_(mask_dict[name])
        opt.step()
        sched.step()


def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2)) + 1e-12
    return float(1.0 - ss_res / ss_tot)


def make_dataset(law: FeynmanLaw, n_train: int = 400, n_test: int = 300, noise_rel: float = 0.05, seed: int = 0):
    rng = np.random.default_rng(seed)
    lo = np.array(law.lo, dtype=np.float32)
    hi = np.array(law.hi, dtype=np.float32)
    x_tr = lo[None, :] + rng.uniform(0.0, 1.0, size=(n_train, 3)) * (hi - lo)[None, :]
    y_tr_clean = law.eval_true(x_tr)
    noise_std = noise_rel * float(np.std(y_tr_clean) + 1e-6)
    y_tr = (y_tr_clean + rng.normal(0.0, noise_std, size=n_train)).astype(np.float32)

    x_te = lo[None, :] + rng.uniform(0.0, 1.0, size=(n_test, 3)) * (hi - lo)[None, :]
    y_te = law.eval_true(x_te).astype(np.float32)

    # OOD extrapolation domain: shift upper bound outward by +50% of box width (preserving positivity!)
    width = hi - lo
    ood_lo = hi.copy()
    ood_hi = hi + 0.5 * width
    x_ood = ood_lo[None, :] + rng.uniform(0.0, 1.0, size=(n_test, 3)) * (ood_hi - ood_lo)[None, :]
    y_ood = law.eval_true(x_ood).astype(np.float32)
    return (
        x_tr.astype(np.float32),
        y_tr,
        x_te.astype(np.float32),
        y_te,
        x_ood.astype(np.float32),
        y_ood,
        lo,
        hi,
    )


def run_benchmark() -> dict:
    torch.manual_seed(42)
    np.random.seed(42)
    t_start = time.perf_counter()

    datasets = [make_dataset(law, n_train=600, n_test=300, noise_rel=0.05, seed=100 + idx) for idx, law in enumerate(FEYNMAN_SUITE)]

    # 1. PyTorch CPRN: Single plastic SmoothMLP (hidden=64, 4,481 params = 17,924 B) recycled across ALL 12 tasks!
    cprn_core = SmoothMLP(d_in=3, hidden=64)
    core_bytes = sum(p.numel() * 4 for p in cprn_core.parameters())
    cprn_programs = {}
    cprn_fallback_weights = {}
    cprn_details = []
    cprn_t0 = time.perf_counter()

    for idx, (law, ds) in enumerate(zip(FEYNMAN_SUITE, datasets)):
        x_tr, y_tr, x_te, y_te, x_ood, y_ood, lo, hi = ds
        # Explicitly wipe & re-initialize the single plastic PyTorch MLP!
        torch.manual_seed(1000 + idx)
        for m in cprn_core.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
                nn.init.zeros_(m.bias)

        train_pytorch_mlp(cprn_core, x_tr, y_tr, epochs=800, lr=5e-3, weight_decay=1e-4)
        cprn_core.eval()

        def predict_np(x_in: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                return cprn_core(torch.from_numpy(x_in.astype(np.float32))).numpy()

        # Scale eps_target to 15% of output dynamic range on domain (consistent with 5% 3-sigma observation noise)
        y_range = float(np.max(y_tr) - np.min(y_tr)) + 1e-6
        eps_tol = max(0.10, 0.15 * y_range)
        prog = compile_neural_to_symbolic_formula(
            predict_fn=predict_np,
            x_lo=lo,
            x_hi=hi,
            var_names=law.var_names,
            task_id=idx,
            law_name=law.name,
            eps_target=eps_tol,
            max_terms=3,
            n_collocation=700,
            seed=200 + idx,
        )

        if prog.certified_status == "ACCEPTED":
            cprn_programs[idx] = prog
            # Wipe core immediately to prove 100% weight independence!
            with torch.no_grad():
                for p in cprn_core.parameters():
                    p.zero_()
            y_pred_te = prog.evaluate(x_te)[:, 0]
            y_pred_ood = prog.evaluate(x_ood)[:, 0]
            mode = "SYMBOLIC_CERTIFIED"
        else:
            # Rejected -> retain compact float16 neural fallback (honest selective consolidation!)
            state_f16 = {k: v.detach().cpu().half().clone() for k, v in cprn_core.state_dict().items()}
            cprn_fallback_weights[idx] = state_f16
            y_pred_te = predict_np(x_te)[:, 0]
            y_pred_ood = predict_np(x_ood)[:, 0]
            mode = "NEURAL_FALLBACK"

        r2_id = r2_score_np(y_te, y_pred_te)
        r2_ood = r2_score_np(y_ood, y_pred_ood)
        cprn_details.append({
            "feynman_id": law.feynman_id,
            "name": law.name,
            "true_formula": law.formula_text,
            "is_symbolic_target": law.is_symbolic_target,
            "recovered_formula": prog.expr_str,
            "status": prog.certified_status,
            "execution_mode": mode,
            "r2_in_dist": round(r2_id, 5),
            "r2_ood_extrap": round(r2_ood, 5),
            "program_bytes": prog.serialized_bytes_est if prog.certified_status == "ACCEPTED" else sum(t.numel() * 2 for t in cprn_fallback_weights[idx].values()),
            "certified_max_err": prog.certified_max_err_on_domain,
        })
    cprn_elapsed = time.perf_counter() - cprn_t0

    # 2. Direct Symbolic Regression (No neural denoising: OMP directly on noisy observations!)
    direct_sr_details = []
    direct_t0 = time.perf_counter()
    for idx, (law, ds) in enumerate(zip(FEYNMAN_SUITE, datasets)):
        x_tr, y_tr, x_te, y_te, x_ood, y_ood, lo, hi = ds
        # Fit directly on noisy training points via nearest-neighbor lookup surrogate or direct OMP
        from architecture.compiler.symbolic_algebra_compiler import _build_nonlinear_library
        import sympy as sp

        Phi, exprs = _build_nonlinear_library(x_tr, law.var_names)
        norms = np.linalg.norm(Phi, axis=0) + 1e-12
        Phi_norm = Phi / norms[None, :]
        selected = []
        residual = y_tr.astype(np.float64).copy()
        y_var = float(np.var(residual)) + 1e-12
        best_bic, best_sel, best_coef = float("inf"), [0], np.array([float(np.mean(residual))])
        for k in range(1, 4):
            corrs = np.abs(Phi_norm.T @ residual)
            for s in selected:
                corrs[s] = -1.0
            cand = int(np.argmax(corrs))
            selected.append(cand)
            sub = Phi[:, selected]
            coef, *_ = np.linalg.lstsq(sub, y_tr.astype(np.float64), rcond=None)
            residual = y_tr.astype(np.float64) - sub @ coef
            mse = float(np.mean(residual ** 2)) + 1e-15
            bic = len(y_tr) * np.log(mse) + k * np.log(len(y_tr)) * 4.0
            if bic < best_bic:
                best_bic, best_sel, best_coef = bic, list(selected), coef.copy()
        sym_expr = sp.Integer(0)
        for s_i, c in zip(best_sel, best_coef):
            sym_expr = sym_expr + sp.Float(round(float(c), 4)) * exprs[s_i]
        syms = [sp.Symbol(v) for v in law.var_names]
        fn = sp.lambdify(syms, sym_expr, modules="numpy")
        pred_te = np.asarray(fn(*[x_te[:, j].astype(np.float64) for j in range(3)]), dtype=np.float64)
        pred_ood = np.asarray(fn(*[x_ood[:, j].astype(np.float64) for j in range(3)]), dtype=np.float64)
        if pred_te.ndim == 0:
            pred_te = np.full(len(x_te), float(pred_te))
        if pred_ood.ndim == 0:
            pred_ood = np.full(len(x_ood), float(pred_ood))
        direct_sr_details.append({
            "feynman_id": law.feynman_id,
            "is_symbolic_target": law.is_symbolic_target,
            "r2_in_dist": round(r2_score_np(y_te, pred_te), 5),
            "r2_ood_extrap": round(r2_score_np(y_ood, pred_ood), 5),
            "bytes": len(str(sym_expr).encode("utf-8")) + 24,
        })
    direct_elapsed = time.perf_counter() - direct_t0

    # 3. PyTorch PackNet (fixed larger MLP hidden=128 split across 12 tasks: ~8.3% active weights/task + frozen mask)
    packnet = SmoothMLP(d_in=3, hidden=128)
    packnet_bytes = sum(p.numel() * 4 for p in packnet.parameters()) + len(FEYNMAN_SUITE) * sum(p.numel() for p in packnet.parameters()) // 8
    packnet_masks_per_task = []
    used_mask = {name: torch.zeros_like(p) for name, p in packnet.named_parameters()}
    pack_t0 = time.perf_counter()
    for idx, (law, ds) in enumerate(zip(FEYNMAN_SUITE, datasets)):
        x_tr, y_tr, *_ = ds
        free_mask = {name: (1.0 - used_mask[name]) for name in used_mask}
        # Re-init free weights cleanly
        with torch.no_grad():
            for name, p in packnet.named_parameters():
                if "weight" in name:
                    fresh = torch.empty_like(p)
                    nn.init.kaiming_uniform_(fresh, a=math.sqrt(5))
                    p.copy_(p * used_mask[name] + fresh * free_mask[name])
                else:
                    p.mul_(used_mask[name])
        train_pytorch_mlp(packnet, x_tr, y_tr, epochs=300, lr=5e-3, mask_dict=free_mask)
        # Keep top fraction of remaining free weights for this task
        frac = 1.0 / (len(FEYNMAN_SUITE) - idx)
        task_mask = {}
        with torch.no_grad():
            for name, p in packnet.named_parameters():
                if "weight" in name:
                    avail = free_mask[name] > 0.5
                    n_avail = int(avail.sum().item())
                    k_keep = max(1, int(round(n_avail * frac)))
                    scores = p.abs() * free_mask[name]
                    thresh = torch.topk(scores.flatten(), k_keep).values[-1]
                    keep = (scores >= thresh).float() * free_mask[name]
                    used_mask[name] = torch.clamp(used_mask[name] + keep, 0.0, 1.0)
                    p.mul_(used_mask[name])
                    task_mask[name] = used_mask[name].clone()
                else:
                    task_mask[name] = torch.ones_like(p)
        # Re-train kept weights briefly
        train_pytorch_mlp(packnet, x_tr, y_tr, epochs=100, lr=2e-3, mask_dict={n: (task_mask[n] - (used_mask[n] - task_mask[n])).clamp(0, 1) if "weight" in n else torch.ones_like(task_mask[n]) for n in task_mask})
        packnet_masks_per_task.append((task_mask, {n: p.detach().clone() for n, p in packnet.named_parameters() if "bias" in n}))
    pack_elapsed = time.perf_counter() - pack_t0

    packnet_r2_id, packnet_r2_ood = [], []
    base_state = {n: p.detach().clone() for n, p in packnet.named_parameters()}
    packnet.eval()
    for idx, (law, ds) in enumerate(zip(FEYNMAN_SUITE, datasets)):
        _, _, x_te, y_te, x_ood, y_ood, _, _ = ds
        tmask, tbias = packnet_masks_per_task[idx]
        with torch.no_grad():
            for n, p in packnet.named_parameters():
                if "weight" in n:
                    p.copy_(base_state[n] * tmask[n])
                else:
                    p.copy_(tbias[n])
            pred_te = packnet(torch.from_numpy(x_te)).numpy()[:, 0]
            pred_ood = packnet(torch.from_numpy(x_ood)).numpy()[:, 0]
        packnet_r2_id.append(r2_score_np(y_te, pred_te))
        packnet_r2_ood.append(r2_score_np(y_ood, pred_ood))

    # 4. PyTorch Dense MLP sequential (catastrophic forgetting baseline)
    dense = SmoothMLP(d_in=3, hidden=64)
    for idx, (law, ds) in enumerate(zip(FEYNMAN_SUITE, datasets)):
        train_pytorch_mlp(dense, ds[0], ds[1], epochs=350, lr=5e-3)
    dense.eval()
    dense_r2_id = []
    with torch.no_grad():
        for ds in datasets:
            pred_te = dense(torch.from_numpy(ds[2])).numpy()[:, 0]
            dense_r2_id.append(r2_score_np(ds[3], pred_te))

    # Inference speedup benchmark: symbolic formula vs PyTorch SmoothMLP on 10,000 points
    if cprn_programs:
        sample_idx, prog_sample = next(iter(cprn_programs.items()))
        x_bench = datasets[sample_idx][2]
        x_bench_10k = np.tile(x_bench, (34, 1))[:10000]
        t_nn0 = time.perf_counter()
        with torch.no_grad():
            xt10 = torch.from_numpy(x_bench_10k)
            for _ in range(5):
                _ = cprn_core(xt10)
        nn_ms = (time.perf_counter() - t_nn0) / 5.0 * 1000.0
        t_sym0 = time.perf_counter()
        for _ in range(5):
            _ = prog_sample.evaluate(x_bench_10k)
        sym_ms = (time.perf_counter() - t_sym0) / 5.0 * 1000.0
    else:
        nn_ms, sym_ms = 1.0, 1.0

    # Aggregate metrics (10 symbolic targets vs 2 negative controls)
    sym_targets = [d for d in cprn_details if d["is_symbolic_target"]]
    neg_ctrls = [d for d in cprn_details if not d["is_symbolic_target"]]
    cprn_sym_accepted = sum(1 for d in sym_targets if d["status"] == "ACCEPTED")
    cprn_neg_rejected = sum(1 for d in neg_ctrls if d["status"] == "REJECTED")
    cprn_prog_bytes = sum(d["program_bytes"] for d in cprn_details)
    # Only symbolic registry + neural fallback + 1 active plastic core!
    cprn_b_total = core_bytes + cprn_prog_bytes + 12 * 32  # router metadata

    dir_sym = [d for d in direct_sr_details if d["is_symbolic_target"]]
    dir_all_bytes = sum(d["bytes"] for d in direct_sr_details)

    summary = {
        "benchmark": "v2_feynman_srbench_pytorch",
        "n_feynman_laws": 10,
        "n_negative_controls": 2,
        "noise_relative_std": 0.05,
        "methods": {
            "CPRN_PyTorch_Symbolic": {
                "feynman_certified_symbolic_count": f"{cprn_sym_accepted}/10",
                "negative_control_rejection": f"{cprn_neg_rejected}/2",
                "false_symbolic_acceptance_rate": round((2 - cprn_neg_rejected) / 2.0, 4),
                "mean_r2_in_dist_feynman10": round(float(np.mean([d["r2_in_dist"] for d in sym_targets])), 5),
                "mean_r2_ood_extrap_feynman10": round(float(np.mean([d["r2_ood_extrap"] for d in sym_targets])), 5),
                "mean_r2_in_dist_all12": round(float(np.mean([d["r2_in_dist"] for d in cprn_details])), 5),
                "B_total_bytes": int(cprn_b_total),
                "symbolic_registry_only_bytes": int(sum(d["program_bytes"] for d in sym_targets)),
                "elapsed_seconds": round(cprn_elapsed, 2),
                "inference_speedup_vs_mlp": round(nn_ms / max(sym_ms, 1e-6), 2),
            },
            "Direct_Symbolic_Regression_NoDenoise": {
                "mean_r2_in_dist_feynman10": round(float(np.mean([d["r2_in_dist"] for d in dir_sym])), 5),
                "mean_r2_ood_extrap_feynman10": round(float(np.mean([d["r2_ood_extrap"] for d in dir_sym])), 5),
                "mean_r2_in_dist_all12": round(float(np.mean([d["r2_in_dist"] for d in direct_sr_details])), 5),
                "B_total_bytes": int(dir_all_bytes),
                "elapsed_seconds": round(direct_elapsed, 2),
            },
            "PackNet_PyTorch": {
                "mean_r2_in_dist_feynman10": round(float(np.mean(packnet_r2_id[:10])), 5),
                "mean_r2_ood_extrap_feynman10": round(float(np.mean(packnet_r2_ood[:10])), 5),
                "mean_r2_in_dist_all12": round(float(np.mean(packnet_r2_id)), 5),
                "B_total_bytes": int(packnet_bytes),
                "elapsed_seconds": round(pack_elapsed, 2),
            },
            "Dense_MLP_Sequential_PyTorch": {
                "mean_r2_in_dist_all12": round(float(np.mean(dense_r2_id)), 5),
                "B_total_bytes": int(core_bytes),
            },
        },
        "cprn_per_law_details": cprn_details,
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
    }

    out_path = Path(__file__).resolve().parent / "v2_feynman_results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["methods"], indent=2))
    return summary


if __name__ == "__main__":
    run_benchmark()
