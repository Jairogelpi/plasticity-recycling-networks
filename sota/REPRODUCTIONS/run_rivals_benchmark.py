# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy>=1.26",
# ]
# ///
"""
INV-00.02: Equalized-Total-Budget Reproduction of Main Continual Learning Rivals.

Faithfully reproduces the core dynamics audited in the official repositories:
1. Dense Sequential MLP (Adam): catastrophic forgetting control.
2. PackNet (arunmallya/packnet): iterative magnitude pruning + frozen weights ->
   0% forgetting on learned tasks, monotonic capacity exhaustion on later tasks.
3. ReDo / Continual Backprop (timoklein/redo & shibhansh/loss-of-plasticity):
   dormant/low-utility neuron reset -> preserves plasticity on current task,
   forgets prior tasks because active skills are not offloaded symbolically.
4. Direct Symbolic Library Baseline (fixed-basis sparse regression on raw inputs
   without neural feature discovery): zero forgetting & tiny byte footprint, but
   struggles when tasks require nonlinear/latent feature composition.

All baselines are evaluated on the SAME 20-task sequential benchmark with strict
byte-level storage accounting:
    B_total = B_weights + B_masks + B_library + B_router
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class TaskSpec:
    task_id: int
    kind: str  # "linear_latent" | "relu_gated" | "bilinear_latent"
    indices: tuple[int, int, int]
    coeffs: tuple[float, float, float]
    threshold: float


def make_benchmark(
    n_tasks: int = 20,
    input_dim: int = 12,
    n_train: int = 320,
    n_test: int = 160,
    seed: int = 42,
) -> tuple[list[TaskSpec], list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], np.ndarray]:
    """Generate 20 structured algorithmic tasks behind an unknown orthogonal projection."""
    rng = np.random.default_rng(seed)
    # Unknown orthogonal rotation R (models continuous perceptual/latent mixing)
    mat = rng.standard_normal((input_dim, input_dim))
    q, _ = np.linalg.qr(mat)
    rot = q.astype(np.float32)

    specs: list[TaskSpec] = []
    datasets: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    kinds = ("relu_gated", "bilinear_latent", "relu_gated")

    for t in range(n_tasks):
        kind = kinds[t % len(kinds)]
        idx = tuple(int(i) for i in rng.choice(input_dim, size=3, replace=False))
        coeffs = tuple(float(np.round(c, 2)) for c in rng.uniform(0.6, 1.4, size=3) * rng.choice([-1.0, 1.0], size=3))
        thresh = float(np.round(rng.uniform(-0.3, 0.3), 2))
        spec = TaskSpec(task_id=t, kind=kind, indices=idx, coeffs=coeffs, threshold=thresh)
        specs.append(spec)

        x_tr = rng.uniform(-1.0, 1.0, size=(n_train, input_dim)).astype(np.float32)
        x_te = rng.uniform(-1.0, 1.0, size=(n_test, input_dim)).astype(np.float32)

        def eval_task(x: np.ndarray, sp: TaskSpec) -> np.ndarray:
            z = x @ rot  # hidden continuous representation
            i0, i1, i2 = sp.indices
            c0, c1, c2 = sp.coeffs
            if sp.kind == "relu_gated":
                y = c0 * np.maximum(0.0, z[:, i0] - sp.threshold) + c1 * np.maximum(0.0, -z[:, i1] + sp.threshold) + 0.5 * c2 * z[:, i2]
            else:  # bilinear_latent
                y = c0 * np.maximum(0.0, z[:, i0] + z[:, i1] - sp.threshold) - c1 * np.maximum(0.0, z[:, i0] - z[:, i1]) + 0.4 * c2 * z[:, i2]
            return y.astype(np.float32)[:, None]

        y_tr = eval_task(x_tr, spec) + rng.normal(0.0, 0.02, size=(n_train, 1)).astype(np.float32)
        y_te = eval_task(x_te, spec)
        datasets.append((x_tr, y_tr, x_te, y_te))

    return specs, datasets, rot


class TwoLayerMLP:
    """Minimal deterministic NumPy 2-layer ReLU MLP for controlled rival reproductions."""

    def __init__(self, in_dim: int, hidden_dim: int, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.W1 = (self.rng.standard_normal((in_dim, hidden_dim)) * np.sqrt(2.0 / in_dim)).astype(np.float32)
        self.b1 = np.zeros((1, hidden_dim), dtype=np.float32)
        self.W2 = (self.rng.standard_normal((hidden_dim, 1)) * np.sqrt(2.0 / hidden_dim)).astype(np.float32)
        self.b2 = np.zeros((1, 1), dtype=np.float32)

    def forward(self, x: np.ndarray, mask1: np.ndarray | None = None, mask2: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        w1 = self.W1 if mask1 is None else self.W1 * mask1
        w2 = self.W2 if mask2 is None else self.W2 * mask2
        pre = x @ w1 + self.b1
        h = np.maximum(0.0, pre)
        out = h @ w2 + self.b2
        return out, h

    def predict(self, x: np.ndarray, mask1: np.ndarray | None = None, mask2: np.ndarray | None = None) -> np.ndarray:
        return self.forward(x, mask1, mask2)[0]

    def param_count(self) -> int:
        return self.W1.size + self.b1.size + self.W2.size + self.b2.size

    def weights_bytes(self) -> int:
        return self.param_count() * 4  # float32


def mse_r2(y_pred: np.ndarray, y_true: np.ndarray) -> tuple[float, float]:
    mse = float(np.mean((y_pred - y_true) ** 2))
    var = float(np.var(y_true)) + 1e-12
    r2 = 1.0 - mse / var
    return mse, r2


def train_adam(
    net: TwoLayerMLP,
    x: np.ndarray,
    y: np.ndarray,
    epochs: int = 120,
    lr: float = 0.02,
    grad_mask1: np.ndarray | None = None,
    grad_mask2: np.ndarray | None = None,
    active_mask1: np.ndarray | None = None,
    active_mask2: np.ndarray | None = None,
    redo_tau: float | None = None,
    redo_every: int = 40,
) -> int:
    """Train with Adam; optionally enforce PackNet masks or ReDo dormant resets. Returns FLOP proxy (steps)."""
    params = [net.W1, net.b1, net.W2, net.b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    b1_c, b2_c, eps = 0.9, 0.999, 1e-8
    n = x.shape[0]
    steps = 0

    for ep in range(1, epochs + 1):
        out, h = net.forward(x, active_mask1, active_mask2)
        diff = (out - y) * (2.0 / n)

        w2_eff = net.W2 if active_mask2 is None else net.W2 * active_mask2
        gW2 = h.T @ diff
        gb2 = np.sum(diff, axis=0, keepdims=True)
        dh = diff @ w2_eff.T
        dpre = dh * (h > 0.0)
        gW1 = x.T @ dpre
        gb1 = np.sum(dpre, axis=0, keepdims=True)

        if grad_mask1 is not None:
            gW1 *= grad_mask1
        if grad_mask2 is not None:
            gW2 *= grad_mask2

        grads = [gW1, gb1, gW2, gb2]
        steps += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            m[i] = b1_c * m[i] + (1.0 - b1_c) * g
            v[i] = b2_c * v[i] + (1.0 - b2_c) * (g * g)
            mh = m[i] / (1.0 - b1_c**steps)
            vh = v[i] / (1.0 - b2_c**steps)
            p -= lr * mh / (np.sqrt(vh) + eps)

        if active_mask1 is not None:
            net.W1 *= active_mask1
        if active_mask2 is not None:
            net.W2 *= active_mask2

        # ReDo dormant neuron recycling (Sokar et al. 2023, timoklein/redo formula)
        if redo_tau is not None and ep % redo_every == 0 and ep < epochs:
            score = np.mean(np.abs(h), axis=0)
            norm_score = score / (float(np.mean(score)) + 1e-9)
            dormant = norm_score <= redo_tau
            if np.any(dormant):
                k = int(np.sum(dormant))
                net.W1[:, dormant] = (
                    net.rng.standard_normal((net.in_dim, k)) * np.sqrt(2.0 / net.in_dim)
                ).astype(np.float32)
                net.b1[:, dormant] = 0.0
                net.W2[dormant, :] = 0.0
                # Reset Adam moments for recycled neurons
                m[0][:, dormant] = 0.0
                v[0][:, dormant] = 0.0
                m[1][:, dormant] = 0.0
                v[1][:, dormant] = 0.0
                m[2][dormant, :] = 0.0
                v[2][dormant, :] = 0.0

    return steps


def run_dense_sequential(datasets: list, hidden_dim: int = 48, seed: int = 0) -> dict:
    t0 = time.perf_counter()
    net = TwoLayerMLP(in_dim=datasets[0][0].shape[1], hidden_dim=hidden_dim, seed=seed)
    n_tasks = len(datasets)
    r2_matrix = np.zeros((n_tasks, n_tasks), dtype=np.float64)
    total_steps = 0

    for t, (x_tr, y_tr, _, _) in enumerate(datasets):
        total_steps += train_adam(net, x_tr, y_tr, epochs=140, lr=0.02)
        for j in range(t + 1):
            _, r2 = mse_r2(net.predict(datasets[j][2]), datasets[j][3])
            r2_matrix[t, j] = r2

    return _summarize_neural_run("Dense_Sequential_Adam", r2_matrix, net.weights_bytes(), 0, 0, total_steps, time.perf_counter() - t0)


def run_redo_continual(datasets: list, hidden_dim: int = 48, tau: float = 0.10, seed: int = 0) -> dict:
    t0 = time.perf_counter()
    net = TwoLayerMLP(in_dim=datasets[0][0].shape[1], hidden_dim=hidden_dim, seed=seed)
    n_tasks = len(datasets)
    r2_matrix = np.zeros((n_tasks, n_tasks), dtype=np.float64)
    total_steps = 0

    for t, (x_tr, y_tr, _, _) in enumerate(datasets):
        total_steps += train_adam(net, x_tr, y_tr, epochs=140, lr=0.02, redo_tau=tau, redo_every=35)
        for j in range(t + 1):
            _, r2 = mse_r2(net.predict(datasets[j][2]), datasets[j][3])
            r2_matrix[t, j] = r2

    return _summarize_neural_run("ReDo_Dormant_Recycling", r2_matrix, net.weights_bytes(), 0, 0, total_steps, time.perf_counter() - t0)


def run_packnet(datasets: list, hidden_dim: int = 64, keep_frac_per_task: float = 0.22, seed: int = 0) -> dict:
    """
    Faithful PackNet (arunmallya/packnet):
    Shared hidden backbone W1 is iteratively pruned and frozen per task;
    each task has a lightweight readout head (W2_t, b2_t) and bias b1_t
    whose exact bytes are counted in masks_bytes.
    """
    t0 = time.perf_counter()
    in_dim = datasets[0][0].shape[1]
    net = TwoLayerMLP(in_dim=in_dim, hidden_dim=hidden_dim, seed=seed)
    n_tasks = len(datasets)

    # owner1: 0 = free, 1..n_tasks = owning task id (matches packnet/src/prune.py)
    owner1 = np.zeros_like(net.W1, dtype=np.int32)
    saved_heads: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    r2_matrix = np.zeros((n_tasks, n_tasks), dtype=np.float64)
    free_fraction_curve: list[float] = []
    total_steps = 0

    for t, (x_tr, y_tr, _, _) in enumerate(datasets):
        tid = t + 1
        free1 = (owner1 == 0).astype(np.float32)
        free_fraction_curve.append(round(float(free1.mean()), 4))

        # Re-initialize free shared weights + fresh per-task readout head
        net.W1[owner1 == 0] = (
            net.rng.standard_normal(int(np.sum(owner1 == 0))) * np.sqrt(2.0 / in_dim)
        ).astype(np.float32)
        net.W2 = (
            net.rng.standard_normal((hidden_dim, 1)) * np.sqrt(2.0 / hidden_dim)
        ).astype(np.float32)
        net.b1 = np.zeros_like(net.b1)
        net.b2 = np.zeros_like(net.b2)

        active1 = np.ones_like(net.W1, dtype=np.float32)
        full_head_mask = np.ones_like(net.W2, dtype=np.float32)

        # Phase 1: train only free shared weights + current readout head
        if np.any(owner1 == 0):
            total_steps += train_adam(
                net, x_tr, y_tr, epochs=110, lr=0.02,
                grad_mask1=free1, grad_mask2=full_head_mask,
                active_mask1=active1, active_mask2=full_head_mask,
            )

            # Phase 2: magnitude prune among free shared weights in W1
            free_idx = np.where(owner1 == 0)
            n_free = len(free_idx[0])
            k_keep = max(1, int(round(keep_frac_per_task * n_free)))
            mags = np.abs(net.W1[free_idx])
            order = np.argsort(mags)[::-1]
            keep_sel = order[:k_keep]
            prune_sel = order[k_keep:]
            owner1[free_idx[0][keep_sel], free_idx[1][keep_sel]] = tid
            net.W1[free_idx[0][prune_sel], free_idx[1][prune_sel]] = 0.0

            # Phase 3: retrain kept shared weights + readout under exact inference mask
            task_grad1 = (owner1 == tid).astype(np.float32)
            eval_act1 = ((owner1 > 0) & (owner1 <= tid)).astype(np.float32)
            total_steps += train_adam(
                net, x_tr, y_tr, epochs=90, lr=0.02,
                grad_mask1=task_grad1, grad_mask2=full_head_mask,
                active_mask1=eval_act1, active_mask2=full_head_mask,
            )
        else:
            # Backbone completely saturated: only readout head can train on frozen features
            eval_act1 = (owner1 > 0).astype(np.float32)
            total_steps += train_adam(
                net, x_tr, y_tr, epochs=90, lr=0.02,
                grad_mask1=np.zeros_like(net.W1, dtype=np.float32),
                grad_mask2=full_head_mask,
                active_mask1=eval_act1, active_mask2=full_head_mask,
            )

        saved_heads.append((net.b1.copy(), net.W2.copy(), net.b2.copy()))

        # Evaluate all tasks 0..t using PackNet's apply_mask(dataset_idx)
        for j in range(t + 1):
            jid = j + 1
            m1 = ((owner1 > 0) & (owner1 <= jid)).astype(np.float32)
            net.b1 = saved_heads[j][0].copy()
            net.W2 = saved_heads[j][1].copy()
            net.b2 = saved_heads[j][2].copy()
            _, r2 = mse_r2(net.predict(datasets[j][2], m1, None), datasets[j][3])
            r2_matrix[t, j] = r2

    # Exact PackNet storage accounting:
    # shared W1 (float32) + owner1 mask (uint8) + per-task (b1, W2, b2) (float32)
    shared_w_bytes = net.W1.size * 4
    masks_and_heads_bytes = owner1.size * 1 + sum((b1.size + w2.size + b2.size) * 4 for b1, w2, b2 in saved_heads)
    res = _summarize_neural_run("PackNet_Frozen_Subnetworks", r2_matrix, shared_w_bytes, masks_and_heads_bytes, 0, total_steps, time.perf_counter() - t0)
    res["free_weight_fraction_by_task"] = free_fraction_curve
    return res


def run_direct_symbolic_raw(datasets: list, max_terms: int = 8) -> dict:
    """
    Direct symbolic baseline on RAW inputs x (no learned neural latent projection):
    fits a sparse symbolic basis {1, x_i, |x_i|, x_i^2} via orthogonal matching pursuit
    (OMP) up to max_terms per task. Stores exact symbolic AST bytes in library K_t.
    """
    t0 = time.perf_counter()
    n_tasks = len(datasets)
    r2_matrix = np.zeros((n_tasks, n_tasks), dtype=np.float64)
    programs: list[tuple[list[int], np.ndarray]] = []
    lib_bytes = 0

    def build_basis(x: np.ndarray) -> np.ndarray:
        feats = [np.ones((x.shape[0], 1), dtype=np.float64)]
        feats.append(x.astype(np.float64))
        feats.append(np.maximum(0.0, x.astype(np.float64)))
        feats.append(np.maximum(0.0, -x.astype(np.float64)))
        return np.hstack(feats)

    for t, (x_tr, y_tr, _, _) in enumerate(datasets):
        phi = build_basis(x_tr)
        y = y_tr[:, 0].astype(np.float64)
        selected: list[int] = []
        residual = y.copy()
        for _ in range(max_terms):
            corrs = np.abs(phi.T @ residual)
            for s in selected:
                corrs[s] = -1.0
            best = int(np.argmax(corrs))
            selected.append(best)
            sub = phi[:, selected]
            coef, *_ = np.linalg.lstsq(sub, y, rcond=None)
            residual = y - sub @ coef
        programs.append((selected, coef))
        # Exact compact symbolic storage: 1 byte op/index + 4 bytes float32 coeff per term
        lib_bytes += len(selected) * 5 + 4

        for j in range(t + 1):
            sel_j, coef_j = programs[j]
            pred_j = (build_basis(datasets[j][2])[:, sel_j] @ coef_j)[:, None]
            _, r2 = mse_r2(pred_j, datasets[j][3])
            r2_matrix[t, j] = r2

    return _summarize_neural_run("Direct_Symbolic_Raw_OMP", r2_matrix, 0, 0, lib_bytes, n_tasks * max_terms, time.perf_counter() - t0)


def _summarize_neural_run(
    name: str,
    r2_matrix: np.ndarray,
    weights_bytes: int,
    masks_bytes: int,
    library_bytes: int,
    steps: int,
    elapsed_s: float,
    solve_threshold: float = 0.80,
) -> dict:
    n_tasks = r2_matrix.shape[0]
    final_r2 = r2_matrix[-1, :]
    diag_r2 = np.diag(r2_matrix)  # plasticity: performance right after learning task t
    forgetting = np.maximum(0.0, diag_r2 - final_r2)

    return {
        "method": name,
        "n_tasks": n_tasks,
        "solve_threshold_r2": solve_threshold,
        "tasks_solved_final": int(np.sum(final_r2 >= solve_threshold)),
        "mean_final_r2": round(float(np.mean(final_r2)), 4),
        "mean_immediate_r2_plasticity": round(float(np.mean(diag_r2)), 4),
        "early_tasks_0_4_final_r2": round(float(np.mean(final_r2[:5])), 4),
        "late_tasks_15_19_immediate_r2": round(float(np.mean(diag_r2[-5:])), 4),
        "mean_forgetting_r2": round(float(np.mean(forgetting)), 4),
        "max_forgetting_r2": round(float(np.max(forgetting)), 4),
        "storage_bytes": {
            "weights_bytes": weights_bytes,
            "masks_bytes": masks_bytes,
            "library_bytes": library_bytes,
            "total_bytes": weights_bytes + masks_bytes + library_bytes,
        },
        "train_steps": steps,
        "elapsed_seconds": round(elapsed_s, 3),
        "immediate_r2_per_task": [round(float(v), 3) for v in diag_r2],
        "final_r2_per_task": [round(float(v), 3) for v in final_r2],
    }


def run_benchmark(n_tasks: int = 20, hidden_dim: int = 64, seed: int = 42) -> dict:
    specs, datasets, _ = make_benchmark(n_tasks=n_tasks, seed=seed)
    results = [
        run_dense_sequential(datasets, hidden_dim=hidden_dim, seed=seed),
        run_redo_continual(datasets, hidden_dim=hidden_dim, tau=0.10, seed=seed),
        run_packnet(datasets, hidden_dim=hidden_dim, keep_frac_per_task=0.22, seed=seed),
        run_direct_symbolic_raw(datasets, max_terms=8),
    ]
    # Theoretical reference: exact bytes needed to store all 20 ground-truth latent laws + shared rotation
    # 12x12 float32 rotation (576 B) + 20 tasks x (3 uint8 indices + 4 float32 params + 1 uint8 kind = 20 B) = 976 B
    theoretical_compressed_bytes = 12 * 12 * 4 + n_tasks * 20
    return {
        "benchmark": "INV-00.02_20_Task_Rotated_Algorithmic_Stream",
        "seed": seed,
        "n_tasks": n_tasks,
        "hidden_dim": hidden_dim,
        "theoretical_ground_truth_bytes_reference": theoretical_compressed_bytes,
        "results": results,
    }


def main() -> None:
    report = run_benchmark()
    out_path = Path(__file__).with_name("reproduction_results.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    for r in report["results"]:
        b = r["storage_bytes"]["total_bytes"]
        print(
            f"{r['method']:28s} | solved={r['tasks_solved_final']:2d}/20 | "
            f"final_R2={r['mean_final_r2']:6.3f} | imm_R2={r['mean_immediate_r2_plasticity']:6.3f} | "
            f"late5_R2={r['late_tasks_15_19_immediate_r2']:6.3f} | forget={r['mean_forgetting_r2']:6.3f} | "
            f"bytes={b:6d} B"
        )


if __name__ == "__main__":
    main()
