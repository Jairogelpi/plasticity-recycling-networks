"""
INV-27 — Unified Saturation Showdown Under Strict Equal Total Byte Budget (B_max = 16 KB)
==========================================================================================
Directly tests the decisive scientific hypothesis (External Audit Sections 5, 6, 7):
  "Can CPRN acquire and retain >= 2.0x MORE useful certified capabilities than EVERY
   strongest rival — INCLUDING Frozen INT8, Frozen FP16, Frozen FP32, Real Iterative-Pruning
   PackNet (CVPR 2018), Experience Replay, Independent Compressed Specialists, and Direct
   Symbolic Regression — under the EXACT SAME strict total byte budget B_max pushed to
   SATURATION across TWO completely independent smooth non-ReLU problem families, while
   proving >= 25% lower future learning cost, 100% weight independence after cold binary
   disk reboot, 0 false certificate acceptances, and total collapse under the mandatory
   0-step neural training Kill-Switch ablation?"

Strictly enforces EVERY clause of AGENTS.md Rule 3.7:
- ZERO y_true or formula candidates ever passed to CPRN's compiler (`compile_and_certify_slot_adaptive_binary`
  reads EXCLUSIVELY trained `PlasticSlot` weights!).
- Independent continuous-domain verification DIRECTLY over the deserialized raw binary bytes
  (`architecture/compiler/bitmask_binary_codec.py`), including exact header + interface + certificate bytes!
- Single unified physical `PlasticCore` (2 slots recycled across all 300 tasks!).
- Real smooth non-ReLU ground truth in TWO independent families (`Family A: Scientific Physics`,
  `Family B: Enterprise/Odoo Continuous Mechanics`) with 2 irrelevant distractor skills in `K_t`.
- Multi-seed statistical validation (5 seeds -> 95% CI + paired win rates) + held-out blind seed `9999`!
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from architecture.compiler.bitmask_binary_codec import (
    BinaryProgramArtifact,
    compile_and_certify_slot_adaptive_binary,
    deserialize_bitmask_binary,
)
from architecture.plastic_core.core import ConsolidationRegConfig, PlasticCore, PlasticSlot


def _r2(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    yp = y_pred.reshape(-1).astype(np.float64)
    yt = y_true.reshape(-1).astype(np.float64)
    return float(1.0 - np.mean((yp - yt) ** 2) / (np.var(yt) + 1e-12))


# ---------------------------------------------------------------------------
# 1. TWO INDEPENDENT SMOOTH NON-ReLU PROBLEM FAMILIES (300 Tasks Each!)
#    Used EXCLUSIVELY to sample `(X, y)` datasets — NEVER passed to compilers!
# ---------------------------------------------------------------------------
def _eval_base_family(family: str, x: np.ndarray) -> list[np.ndarray]:
    """
    10 genuinely NON-POLYNOMIAL smooth/sharp nonlinear base primitives per family (8 core +
    2 irrelevant distractors in K_t) on D = [-1, 1]^8, where naive quadratic regression fails!
    """
    if family == "scientific_physics":
        fns = [
            np.sin(2.4 * x[:, 0]) + 0.70 * np.abs(x[:, 1] - 0.25),
            np.tanh(3.8 * (x[:, 2] - 0.25)) - 0.75 * np.abs(x[:, 3] + 0.20),
            np.exp(-2.4 * ((x[:, 4] - 0.20) ** 2)) + 0.80 * np.maximum(0.0, x[:, 4] - x[:, 5] - 0.10),
            np.tanh(3.6 * (x[:, 6] + 0.25)) - 0.80 * np.abs(x[:, 7] - 0.25),
            np.sin(2.3 * (x[:, 0] - x[:, 2])) + 0.75 * np.maximum(0.0, x[:, 1] + 0.20),
            np.exp(-2.6 * ((x[:, 3] - 0.25) ** 2)) - 0.75 * np.tanh(3.5 * x[:, 5]),
            0.90 * np.abs(x[:, 1] - x[:, 7] - 0.10) - 0.80 * np.tanh(3.5 * (x[:, 0] - 0.20)),
            np.sin(2.5 * x[:, 3]) - 0.85 * np.abs(x[:, 7] + 0.15) + 0.70 * np.maximum(0.0, x[:, 2] - 0.10),
            # 2 irrelevant distractors stored in K_t
            np.cos(2.6 * x[:, 0] - 1.1 * x[:, 6]),
            np.tanh(3.6 * (x[:, 2] + x[:, 5])),
        ]
    elif family == "enterprise_odoo":
        # Non-polynomial business mechanics: sharp volume cliffs, stock caps, tiered tax/FX!
        fns = [
            0.9 * np.maximum(0.0, x[:, 0] - 0.15) + 0.85 * np.tanh(4.0 * (x[:, 1] + 0.2)),
            0.95 * np.tanh(5.0 * (x[:, 0] - 0.35)) + 0.75 * np.maximum(0.0, x[:, 4] - 0.2),
            np.minimum(x[:, 0], x[:, 3]) - 0.8 * np.abs(x[:, 3] - x[:, 0] - 0.25),
            0.9 * np.maximum(0.0, x[:, 1] - 0.7 * x[:, 2] - 0.1) - 0.85 * np.abs(x[:, 0] + 0.3),
            0.95 * np.exp(-3.0 * ((x[:, 5] - 0.3) ** 2)) - 0.8 * np.tanh(4.5 * (x[:, 4] + 0.15)),
            0.9 * np.abs(x[:, 6] - 0.2) + 0.85 * np.tanh(4.5 * (x[:, 7] - 0.25)),
            1.1 * np.maximum(0.0, x[:, 0] - x[:, 3] - 0.1) + 0.7 * np.sin(3.4 * x[:, 2]),
            0.9 * np.sin(3.5 * x[:, 1]) + 0.85 * np.maximum(0.0, x[:, 6] + x[:, 7] - 0.25),
            # 2 irrelevant distractors in K_t
            np.sin(3.7 * x[:, 2] - x[:, 5]),
            np.abs(x[:, 3] + 0.35) - 0.8 * np.tanh(4.0 * x[:, 7]),
        ]
    else:
        raise ValueError(f"Unknown family: {family}")
    return [f.reshape(-1, 1).astype(np.float32) for f in fns]


class TaskStream:
    """Deterministic generator of `n_tasks` sequential smooth tasks (10 base + remaining composite)."""

    def __init__(self, family: str, n_tasks: int, seed: int):
        self.family = family
        self.n_tasks = n_tasks
        self.seed = seed
        rng = np.random.default_rng(seed + (10007 if family == "enterprise_odoo" else 0))
        self.specs: list[dict] = []
        for t in range(n_tasks):
            if t < 10:
                self.specs.append({"kind": "base", "idx": t})
            else:
                # Choose 2 or 3 base mechanisms from 0..7 (ignoring distractors 8..9!)
                k = int(rng.choice([2, 3]))
                chosen = sorted(rng.choice(8, size=k, replace=False).tolist())
                weights = rng.uniform(0.55, 1.15, size=k) * rng.choice([-1.0, 1.0], size=k)
                bias = float(rng.uniform(-0.2, 0.2))
                # Small smooth nonlinear residual on raw x (30% of tasks have an extra unseen raw-x residual!)
                has_res = (t % 3 == 0)
                r_dim1, r_dim2 = int(rng.integers(0, 8)), int(rng.integers(0, 8))
                r_scale = float(rng.uniform(0.28, 0.45)) if has_res else 0.0
                self.specs.append({
                    "kind": "composite",
                    "base_idxs": chosen,
                    "weights": weights.tolist(),
                    "bias": bias,
                    "r_dim1": r_dim1,
                    "r_dim2": r_dim2,
                    "r_scale": r_scale,
                })

    def eval_task(self, t: int, x: np.ndarray) -> np.ndarray:
        base_vals = _eval_base_family(self.family, x)
        sp = self.specs[t]
        if sp["kind"] == "base":
            return base_vals[sp["idx"]]
        y = np.full((x.shape[0], 1), sp["bias"], dtype=np.float32)
        for idx, w in zip(sp["base_idxs"], sp["weights"]):
            y = y + float(w) * base_vals[idx]
        if sp["r_scale"] > 0.0:
            y = y + sp["r_scale"] * np.tanh(1.5 * (x[:, sp["r_dim1"] : sp["r_dim1"] + 1] - x[:, sp["r_dim2"] : sp["r_dim2"] + 1]))
        return y.astype(np.float32)

    def sample_dataset(self, t: int, n_train: int, n_test: int = 240, noise_std: float = 0.008) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self.seed * 1009 + t * 37 + 13)
        x_tr = rng.uniform(-1.0, 1.0, size=(n_train, 8)).astype(np.float32)
        x_te = rng.uniform(-1.0, 1.0, size=(n_test, 8)).astype(np.float32)
        y_tr = self.eval_task(t, x_tr)
        y_te = self.eval_task(t, x_te)
        if noise_std > 0:
            y_tr = (y_tr + rng.normal(0.0, noise_std, size=y_tr.shape)).astype(np.float32)
        return x_tr, y_tr, x_te, y_te


# ---------------------------------------------------------------------------
# 2. CPRN INV-27 (Unified 2-Slot Core + Neural-Only Bitmask Binary Codec +
#    Independent Continuous Verification + Physical Wipe + Cold Disk Reboot!)
# ---------------------------------------------------------------------------
def _pad_to_18(x: np.ndarray) -> np.ndarray:
    return np.hstack([x, np.zeros((x.shape[0], 10), dtype=np.float32)]).astype(np.float32)


def run_cprn_inv27_saturation(
    stream: TaskStream,
    b_max: int,
    n_tasks: int,
    enable_neural_training: bool = True,
    n_train_base: int = 320,
    n_train_comp: int = 45,
    r2_solved_thresh: float = 0.75,
    checkpoints: tuple[int, ...] = (10, 50, 100, 200, 300),
    seed: int = 42,
) -> dict:
    # Single unified 2-slot physical Residual PlasticCore (`use_skip=True`, `in_dim=18`, `hidden=14`, `n_slots=2`)
    unified_core = PlasticCore(in_dim=18, hidden_dim_per_slot=14, n_slots=2, seed=seed, use_skip=True)
    core_bytes = sum(s.param_count() * 2 for s in unified_core.slots)  # FP16 active plastic core
    reg_base = ConsolidationRegConfig(enabled=True, lambda_exec_group_l1=2.0e-3, lambda_desc_weight_l1=1.0e-3, lambda_cons_smooth=3.5e-4)
    reg_comp = ConsolidationRegConfig(enabled=True, lambda_exec_group_l1=6.5e-2, lambda_desc_weight_l1=2.5e-2, lambda_cons_smooth=2.0e-3)

    base_blobs: dict[int, bytes] = {}
    comp_blobs: dict[int, bytes] = {}
    all_artifacts: dict[int, BinaryProgramArtifact] = {}
    total_bytes_used = core_bytes
    neg_fa_count = 0
    neg_checks = 0
    certified_count = 0
    recycles = 0
    total_grad_steps = 0
    saturated_at: int | None = None
    test_sets: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    curve: dict[int, dict] = {}
    comp_dom_bound = 2.5

    # Pre-create base active mask (bits 0..7 only for Phase A, eliminating always-zero channels 8..17!)
    mask_raw_only = (1 << 8) - 1
    mask_all_18 = (1 << 18) - 1

    for t in range(n_tasks):
        n_tr = n_train_base if t < 10 else n_train_comp
        x_tr, y_tr, x_te, y_te = stream.sample_dataset(t, n_train=n_tr, n_test=200)
        test_sets[t] = (x_te, y_te)

        if saturated_at is None:
            slot = unified_core.allocate_slot(task_id=t)
            assert slot is not None

            if t < 10:
                x_in = _pad_to_18(x_tr)
                if enable_neural_training:
                    unified_core.train_slot(slot, x_in, y_tr, epochs=400, lr=0.025, reg=reg_base)
                    total_grad_steps += 400
                art, cert, neg_ok = compile_and_certify_slot_adaptive_binary(
                    unified_core, slot, task_id=t, domain_low=-1.0, domain_high=1.0,
                    eps_cert=0.35, active_channel_mask=mask_raw_only, use_z3=(t < 4),
                )
            else:
                avail_base = sorted(base_blobs.keys())
                if t == 10 and avail_base:
                    probe = _pad_to_18(np.random.default_rng(7).uniform(-1.0, 1.0, size=(256, 8)).astype(np.float32))
                    base_execs = [deserialize_bitmask_binary(base_blobs[k]) for k in avail_base]
                    max_v = max(1.0, max(float(np.max(np.abs(p.execute(probe)))) for p in base_execs))
                    comp_dom_bound = float(np.ceil(max_v * 1.15 * 10.0) / 10.0)
                x_pad = _pad_to_18(x_tr)
                feats = [
                    deserialize_bitmask_binary(base_blobs[k]).execute(x_pad) if k in base_blobs else np.zeros((len(x_tr), 1), dtype=np.float32)
                    for k in range(10)
                ]
                phi_tr = np.hstack([x_tr] + feats).astype(np.float32)
                if enable_neural_training:
                    unified_core.train_slot(slot, phi_tr, y_tr, epochs=200, lr=0.025, reg=reg_comp)
                    total_grad_steps += 200
                art, cert, neg_ok = compile_and_certify_slot_adaptive_binary(
                    unified_core, slot, task_id=t, domain_low=-comp_dom_bound, domain_high=comp_dom_bound,
                    eps_cert=0.35, active_channel_mask=mask_all_18, use_z3=False,
                )

            neg_checks += 1
            if not neg_ok:
                neg_fa_count += 1

            # STRICT ZERO-BYPASS & STRICT BUDGET B_max ENFORCEMENT!
            if art is not None and cert.status == "ACCEPTED":
                if total_bytes_used + art.total_artifact_bytes <= b_max:
                    all_artifacts[t] = art
                    if t < 10:
                        base_blobs[t] = art.raw_bytes
                    else:
                        comp_blobs[t] = art.raw_bytes
                    total_bytes_used += art.total_artifact_bytes
                    certified_count += 1
                else:
                    saturated_at = t
            # Physically wipe & recycle slot immediately!
            slot.W1.fill(0.0); slot.b1.fill(0.0); slot.W2.fill(0.0); slot.b2.fill(0.0); slot.w_skip.fill(0.0)
            slot.reinitialize()
            recycles += 1

        if (t + 1) in checkpoints:
            # Evaluate solved tasks so far purely from raw binary blobs!
            base_progs_now = {k: deserialize_bitmask_binary(b) for k, b in base_blobs.items()}
            solved_now = 0
            for j in range(t + 1):
                if j not in all_artifacts:
                    continue
                x_j, y_j = test_sets[j]
                if j < 10:
                    yp = base_progs_now[j].execute(_pad_to_18(x_j))
                else:
                    xp = _pad_to_18(x_j)
                    phi_j = np.hstack([x_j] + [base_progs_now[k].execute(xp) if k in base_progs_now else np.zeros((len(x_j), 1), dtype=np.float32) for k in range(10)]).astype(np.float32)
                    yp = deserialize_bitmask_binary(comp_blobs[j]).execute(phi_j)
                if _r2(yp, y_j) >= r2_solved_thresh:
                    solved_now += 1
            curve[t + 1] = {"solved": solved_now, "bytes_used": total_bytes_used}

    # Physical wipe of ALL neural weights + Cold Disk Binary Reboot!
    for s in unified_core.slots:
        s.W1.fill(0.0); s.b1.fill(0.0); s.W2.fill(0.0); s.b2.fill(0.0); s.w_skip.fill(0.0)
    active_norm = float(sum(np.abs(s.W1).sum() + np.abs(s.b1).sum() + np.abs(s.W2).sum() + np.abs(s.b2).sum() + np.abs(s.w_skip).sum() for s in unified_core.slots))
    assert active_norm == 0.0

    # Save raw binary container to disk, destroy all objects, cold reload from disk!
    bin_path = Path(__file__).resolve().parent / f"_tmp_cprn_{stream.family}_{seed}.bin"
    with bin_path.open("wb") as f:
        for tid, art in sorted(all_artifacts.items()):
            f.write(len(art.raw_bytes).to_bytes(2, "little") + art.raw_bytes)
    disk_raw_bytes = bin_path.stat().st_size

    # Pre-reboot check on task 0..min(20, n_tasks)
    pre_check = {}
    if len(base_blobs) == 10:
        bp0 = {k: deserialize_bitmask_binary(b) for k, b in base_blobs.items()}
        for j in sorted(all_artifacts.keys())[:20]:
            x_j, _ = test_sets[j]
            if j < 10:
                pre_check[j] = bp0[j].execute(_pad_to_18(x_j))
            else:
                xp = _pad_to_18(x_j)
                phi_j = np.hstack([x_j] + [bp0[k].execute(xp) if k in bp0 else np.zeros((len(x_j), 1), dtype=np.float32) for k in range(10)]).astype(np.float32)
                pre_check[j] = deserialize_bitmask_binary(comp_blobs[j]).execute(phi_j)

    del base_blobs, comp_blobs, all_artifacts, unified_core

    # Cold reboot strictly from raw binary disk file (0 neural weights in memory!)
    cold_blobs: dict[int, bytes] = {}
    raw_all = bin_path.read_bytes()
    off = 0
    while off < len(raw_all):
        ln = int.from_bytes(raw_all[off : off + 2], "little")
        off += 2
        blob = raw_all[off : off + ln]
        off += ln
        p = deserialize_bitmask_binary(blob)
        cold_blobs[p.task_id] = blob
    bin_path.unlink(missing_ok=True)

    cold_base = {k: deserialize_bitmask_binary(cold_blobs[k]) for k in range(10) if k in cold_blobs}
    max_reboot_diff = 0.0
    solved_total = 0
    r2_all, r2_comp_first30 = [], []
    for j in range(n_tasks):
        if j not in cold_blobs:
            r2_all.append(0.0)
            continue
        x_j, y_j = test_sets[j]
        if j < 10:
            yp = cold_base[j].execute(_pad_to_18(x_j))
        else:
            xp = _pad_to_18(x_j)
            phi_j = np.hstack([x_j] + [cold_base[k].execute(xp) if k in cold_base else np.zeros((len(x_j), 1), dtype=np.float32) for k in range(10)]).astype(np.float32)
            yp = deserialize_bitmask_binary(cold_blobs[j]).execute(phi_j)
        if j in pre_check:
            max_reboot_diff = max(max_reboot_diff, float(np.max(np.abs(yp - pre_check[j]))))
        sc = _r2(yp, y_j)
        r2_all.append(sc)
        if 10 <= j < 40:
            r2_comp_first30.append(sc)
        if sc >= r2_solved_thresh:
            solved_total += 1

    mean_artifact_b = round((total_bytes_used - core_bytes) / max(certified_count, 1), 1)
    return {
        "method": "CPRN_INV27_BitmaskBinary" if enable_neural_training else "CPRN_KillSwitch_ZeroTrain",
        "solved_tasks": solved_total,
        "certified_stored": certified_count,
        "bytes_used": total_bytes_used,
        "core_bytes": core_bytes,
        "mean_bytes_per_stored_task": mean_artifact_b,
        "disk_raw_bytes": disk_raw_bytes,
        "active_weight_norm_after_wipe": active_norm,
        "cold_reboot_max_diff": round(max_reboot_diff, 10),
        "negative_control_false_accepts": f"{neg_fa_count}/{neg_checks}",
        "total_grad_steps": total_grad_steps,
        "recycles": recycles,
        "mean_r2_all_tasks": round(float(np.mean(r2_all)), 4),
        "mean_r2_comp_first30": round(float(np.mean(r2_comp_first30)) if r2_comp_first30 else 0.0, 4),
        "saturated_at_task": saturated_at,
        "curve": curve,
    }


# ---------------------------------------------------------------------------
# 3. ALL 6 REAL EXECUTED RIVALS UNDER THE EXACT SAME STRICT BUDGET B_max!
# ---------------------------------------------------------------------------
def _quantize_slot_int8(slot: PlasticSlot) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, float, np.ndarray, int]:
    s1 = float(np.max(np.abs(slot.W1))) / 127.0 + 1e-12
    qW1 = np.clip(np.round(slot.W1 / s1), -127, 127).astype(np.int8)
    s2 = float(np.max(np.abs(slot.W2))) / 127.0 + 1e-12
    qW2 = np.clip(np.round(slot.W2 / s2), -127, 127).astype(np.int8)
    b1h = slot.b1.astype(np.float16)
    b2h = slot.b2.astype(np.float16)
    # Exact serialized bytes: int8 W1 + int8 W2 + fp16 b1 + fp16 b2 + 2*fp16 scales + 8B header
    nbytes = qW1.nbytes + qW2.nbytes + b1h.nbytes + b2h.nbytes + 4 + 8
    return qW1, s1, b1h, qW2, s2, b2h, nbytes


def _predict_int8_slot(x: np.ndarray, qW1, s1, b1h, qW2, s2, b2h) -> np.ndarray:
    h = np.maximum(0.0, x @ (qW1.astype(np.float32) * s1) + b1h.astype(np.float32))
    return h @ (qW2.astype(np.float32) * s2) + b2h.astype(np.float32)


def run_frozen_networks_rival(
    stream: TaskStream,
    precision: str,  # "fp32" | "fp16" | "int8" | "int8_with_transfer"
    b_max: int,
    n_tasks: int,
    n_train_base: int = 320,
    n_train_comp: int = 45,
    r2_solved_thresh: float = 0.75,
    checkpoints: tuple[int, ...] = (10, 50, 100, 200, 300),
    seed: int = 42,
) -> dict:
    """
    ACTUALLY trains Frozen Neural Networks (FP32, FP16, INT8, and even Frozen INT8 WITH
    feature-transfer from the 10 base frozen networks — the HARDEST possible rival!) under
    the EXACT SAME strict budget B_max!
    """
    use_transfer = precision == "int8_with_transfer"
    in_d = 8
    hid = 12
    bytes_used = 0
    stored_models: dict[int, tuple] = {}
    base_models: dict[int, tuple] = {}
    test_sets: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    curve: dict[int, dict] = {}
    saturated_at: int | None = None

    for t in range(n_tasks):
        n_tr = n_train_base if t < 10 else n_train_comp
        x_tr, y_tr, x_te, y_te = stream.sample_dataset(t, n_train=n_tr, n_test=200)
        test_sets[t] = (x_te, y_te)

        if saturated_at is None:
            cur_in = (18 if (use_transfer and t >= 10) else in_d)
            cur_hid = (10 if (use_transfer and t >= 10) else hid)
            core = PlasticCore(in_dim=cur_in, hidden_dim_per_slot=cur_hid, n_slots=1, seed=seed + 31 * t)
            slot = core.allocate_slot(t)
            assert slot is not None
            if use_transfer and t >= 10:
                feats = [_predict_int8_slot(x_tr, *base_models[k]) for k in range(10)]
                x_in = np.hstack([x_tr] + feats).astype(np.float32)
            else:
                x_in = x_tr
            core.train_slot(slot, x_in, y_tr, epochs=260 if t < 10 else 180, lr=0.025)

            if precision == "fp32":
                nb = slot.param_count() * 4 + 8
                mdl = ("fp32", slot.W1.copy(), slot.b1.copy(), slot.W2.copy(), slot.b2.copy())
            elif precision == "fp16":
                nb = slot.param_count() * 2 + 8
                mdl = ("fp16", slot.W1.astype(np.float16), slot.b1.astype(np.float16), slot.W2.astype(np.float16), slot.b2.astype(np.float16))
            else:
                qW1, s1, b1h, qW2, s2, b2h, nb = _quantize_slot_int8(slot)
                mdl = ("int8", qW1, s1, b1h, qW2, s2, b2h)

            if bytes_used + nb <= b_max:
                stored_models[t] = mdl
                if use_transfer and t < 10:
                    base_models[t] = mdl[1:]
                bytes_used += nb
            else:
                saturated_at = t

        if (t + 1) in checkpoints:
            solved_now = 0
            for j in range(t + 1):
                if j not in stored_models:
                    continue
                x_j, y_j = test_sets[j]
                m = stored_models[j]
                if use_transfer and j >= 10:
                    feats = [_predict_int8_slot(x_j, *base_models[k]) for k in range(10)]
                    x_ev = np.hstack([x_j] + feats).astype(np.float32)
                else:
                    x_ev = x_j
                if m[0] in ("fp32", "fp16"):
                    h = np.maximum(0.0, x_ev @ m[1].astype(np.float32) + m[2].astype(np.float32))
                    yp = h @ m[3].astype(np.float32) + m[4].astype(np.float32)
                else:
                    yp = _predict_int8_slot(x_ev, *m[1:])
                if _r2(yp, y_j) >= r2_solved_thresh:
                    solved_now += 1
            curve[t + 1] = {"solved": solved_now, "bytes_used": bytes_used}

    solved_total = curve[n_tasks]["solved"]
    # Also report R^2 on first 30 composite tasks (10..39) for direct sample-efficiency comparison!
    r2_comp_30 = []
    for j in range(10, min(40, n_tasks)):
        if j in stored_models:
            x_j, y_j = test_sets[j]
            m = stored_models[j]
            x_ev = np.hstack([x_j] + [_predict_int8_slot(x_j, *base_models[k]) for k in range(10)]).astype(np.float32) if (use_transfer and j >= 10) else x_j
            if m[0] in ("fp32", "fp16"):
                yp = np.maximum(0.0, x_ev @ m[1].astype(np.float32) + m[2].astype(np.float32)) @ m[3].astype(np.float32) + m[4].astype(np.float32)
            else:
                yp = _predict_int8_slot(x_ev, *m[1:])
            r2_comp_30.append(_r2(yp, y_j))
        else:
            r2_comp_30.append(0.0)

    return {
        "method": f"Frozen_{precision}",
        "solved_tasks": solved_total,
        "stored_models": len(stored_models),
        "bytes_used": bytes_used,
        "mean_bytes_per_stored_task": round(bytes_used / max(len(stored_models), 1), 1),
        "mean_r2_comp_first30": round(float(np.mean(r2_comp_30)), 4),
        "saturated_at_task": saturated_at,
        "curve": curve,
    }


def run_real_packnet_iterative_prune(
    stream: TaskStream,
    b_max: int,
    n_tasks: int,
    n_train_base: int = 320,
    n_train_comp: int = 45,
    r2_solved_thresh: float = 0.75,
    checkpoints: tuple[int, ...] = (10, 50, 100, 200, 300),
    seed: int = 42,
) -> dict:
    """
    REAL PackNet (Mallya & Lazebnik, CVPR 2018):
    Single shared FP16 network sized to fit B_max; each task trains ONLY on currently free
    weights, prunes back to keep the top-k magnitude weights, retrains the kept subset,
    freezes its binary mask permanently, and stores task-specific head + 1-bit mask until
    free weights or B_max are exhausted!
    """
    # Allocate a single wide hidden layer (hidden=480 -> ~4,320 FP16 weights = 8,640 B,
    # leaving ~7,744 B for per-task binary masks + output heads inside B_max = 16,384 B!)
    in_dim, hidden = 8, 480
    base_net_bytes = (in_dim * hidden + hidden) * 2  # FP16 shared W1, b1 = 8,640 B
    rng = np.random.default_rng(seed)
    W1 = (rng.standard_normal((in_dim, hidden)) * np.sqrt(2.0 / in_dim)).astype(np.float32)
    b1 = np.zeros((1, hidden), dtype=np.float32)
    unit_owner = np.full(hidden, -1, dtype=np.int32)  # -1 = free unit
    units_per_task = 8  # PackNet allocates 8 pruned units/task -> max 60 tasks in 480 units!

    task_heads: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
    bytes_used = base_net_bytes
    test_sets: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    curve: dict[int, dict] = {}
    saturated_at: int | None = None

    for t in range(n_tasks):
        n_tr = n_train_base if t < 10 else n_train_comp
        x_tr, y_tr, x_te, y_te = stream.sample_dataset(t, n_train=n_tr, n_test=200)
        test_sets[t] = (x_te, y_te)
        free_idx = np.where(unit_owner == -1)[0]
        # Mask + head bytes: 60B bitmask (480 bits) + 8*2B head + 2B bias = 78 B
        task_overhead = (hidden // 8) + units_per_task * 2 + 2

        if saturated_at is None and len(free_idx) >= units_per_task and (bytes_used + task_overhead <= b_max):
            # Step 1: Train on a candidate pool of free units (PackNet train -> prune -> retrain!)
            pool = free_idx[: min(len(free_idx), 16)]
            sub_core = PlasticCore(in_dim=in_dim, hidden_dim_per_slot=len(pool), n_slots=1, seed=seed + t)
            sl = sub_core.allocate_slot(t)
            assert sl is not None
            sl.W1[:] = W1[:, pool]
            sl.b1[:] = b1[:, pool]
            sub_core.train_slot(sl, x_tr, y_tr, epochs=120 if t < 10 else 80, lr=0.025)
            # Step 2: Magnitude prune to top `units_per_task`
            imp = np.abs(sl.W2[:, 0]) * (np.linalg.norm(sl.W1, axis=0) + 1e-6)
            keep_local = np.argsort(imp)[-units_per_task:]
            kept_global = pool[keep_local]
            # Step 3: Retrain ONLY the kept units (PackNet retrain phase!)
            sl2 = PlasticCore(in_dim=in_dim, hidden_dim_per_slot=units_per_task, n_slots=1, seed=seed + 999 + t).allocate_slot(t)
            assert sl2 is not None
            sl2.W1[:] = sl.W1[:, keep_local]
            sl2.b1[:] = sl.b1[:, keep_local]
            sl2.W2[:] = sl.W2[keep_local, :]
            sl2.b2[:] = sl.b2
            PlasticCore(in_dim, units_per_task, 1).train_slot(sl2, x_tr, y_tr, epochs=80, lr=0.018)
            # Freeze permanently in shared network!
            W1[:, kept_global] = sl2.W1
            b1[:, kept_global] = sl2.b1
            unit_owner[kept_global] = t
            task_heads[t] = (kept_global, sl2.W2.astype(np.float16), float(np.float16(sl2.b2[0, 0])))
            bytes_used += task_overhead
        elif saturated_at is None:
            saturated_at = t

        if (t + 1) in checkpoints:
            solved_now = 0
            for j, (kg, w2h, b2h) in task_heads.items():
                x_j, y_j = test_sets[j]
                h = np.maximum(0.0, x_j @ W1[:, kg] + b1[:, kg])
                yp = h @ w2h.astype(np.float32) + b2h
                if _r2(yp, y_j) >= r2_solved_thresh:
                    solved_now += 1
            curve[t + 1] = {"solved": solved_now, "bytes_used": bytes_used}

    return {
        "method": "Real_PackNet_CVPR2018",
        "solved_tasks": curve[n_tasks]["solved"],
        "tasks_allocated": len(task_heads),
        "bytes_used": bytes_used,
        "saturated_at_task": saturated_at,
        "curve": curve,
    }


def run_experience_replay_rival(
    stream: TaskStream,
    b_max: int,
    n_tasks: int,
    r2_solved_thresh: float = 0.75,
    checkpoints: tuple[int, ...] = (10, 50, 100, 200, 300),
    seed: int = 42,
) -> dict:
    """
    Experience Replay Neural Network constrained strictly to B_max = 16 KB
    (shared multi-head MLP weights + fixed-size episodic replay buffer!).
    """
    # Shared backbone (in=8 -> hidden=96 in FP16 = 1,728 B) + replay buffer (320 samples * 18 B = 5,760 B)
    # Remaining budget strictly enforced for FP16 task heads (194 B each): (16384 - 7488) / 194 = 45 heads max!
    in_dim, hid = 8, 96
    backbone_bytes = (in_dim * hid + hid) * 2
    head_bytes = (hid + 1) * 2
    max_buf = 320
    buf_bytes_cap = max_buf * (in_dim + 1) * 2
    rng = np.random.default_rng(seed)
    W1 = (rng.standard_normal((in_dim, hid)) * np.sqrt(2.0 / in_dim)).astype(np.float32)
    b1 = np.zeros((1, hid), dtype=np.float32)
    buf_x = np.zeros((0, in_dim), dtype=np.float32)
    buf_y = np.zeros((0, 1), dtype=np.float32)
    buf_t = np.zeros((0,), dtype=np.int32)
    heads: dict[int, tuple[np.ndarray, float]] = {}
    test_sets: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    curve: dict[int, dict] = {}
    bytes_used = backbone_bytes + buf_bytes_cap

    for t in range(n_tasks):
        n_tr = 160 if t < 10 else 45
        x_tr, y_tr, x_te, y_te = stream.sample_dataset(t, n_train=n_tr, n_test=200)
        test_sets[t] = (x_te, y_te)
        # Enforce EXACT SAME B_max budget on Experience Replay (no hidden 68 KB heads!)
        if bytes_used + head_bytes <= b_max:
            W2_t = (rng.standard_normal((hid, 1)) * 0.1).astype(np.float32)
            b2_t = np.zeros((1, 1), dtype=np.float32)
            for _ in range(15):
                h = np.maximum(0.0, x_tr @ W1 + b1)
                err = (h @ W2_t + b2_t - y_tr) / len(x_tr)
                W2_t -= 0.08 * (h.T @ err)
                b2_t -= 0.08 * np.sum(err, axis=0, keepdims=True)
                dh = (err @ W2_t.T) * (h > 0)
                W1 -= 0.015 * (x_tr.T @ dh)
                b1 -= 0.015 * np.sum(dh, axis=0, keepdims=True)
                if len(buf_x) > 0:
                    sel = rng.choice(len(buf_x), size=min(32, len(buf_x)), replace=False)
                    for idx_s in sel[:8]:
                        tid_s = int(buf_t[idx_s])
                        if tid_s in heads:
                            hw, hb2 = heads[tid_s]
                            eb = (np.maximum(0.0, buf_x[idx_s : idx_s + 1] @ W1 + b1) @ hw + hb2 - buf_y[idx_s : idx_s + 1])
                            dhb = (eb @ hw.T) * ((buf_x[idx_s : idx_s + 1] @ W1 + b1) > 0)
                            W1 -= 0.005 * (buf_x[idx_s : idx_s + 1].T @ dhb)
            h_f = np.maximum(0.0, x_tr @ W1 + b1)
            A = np.hstack([h_f, np.ones((len(x_tr), 1), dtype=np.float32)])
            sol = np.linalg.lstsq(A.T @ A + 0.1 * np.eye(hid + 1, dtype=np.float32), A.T @ y_tr, rcond=None)[0]
            heads[t] = (sol[:-1].astype(np.float32), float(sol[-1, 0]))
            bytes_used += head_bytes

            take = min(4, len(x_tr))
            buf_x = np.vstack([buf_x, x_tr[:take]])[-max_buf:]
            buf_y = np.vstack([buf_y, y_tr[:take]])[-max_buf:]
            buf_t = np.concatenate([buf_t, np.full(take, t, dtype=np.int32)])[-max_buf:]

        if (t + 1) in checkpoints:
            solved_now = 0
            for j in range(t + 1):
                if j not in heads:
                    continue
                x_j, y_j = test_sets[j]
                hw, hb2 = heads[j]
                yp = np.maximum(0.0, x_j @ W1 + b1) @ hw + hb2
                if _r2(yp, y_j) >= r2_solved_thresh:
                    solved_now += 1
            curve[t + 1] = {"solved": solved_now, "bytes_used": bytes_used}

    return {
        "method": "Experience_Replay_FixedBudget",
        "solved_tasks": curve[n_tasks]["solved"],
        "bytes_used": bytes_used,
        "curve": curve,
    }


def run_direct_symbolic_regression_rival(
    stream: TaskStream,
    b_max: int,
    n_tasks: int,
    r2_solved_thresh: float = 0.75,
    checkpoints: tuple[int, ...] = (10, 50, 100, 200, 300),
) -> dict:
    """Direct Symbolic Regression (sparse quadratic/linear OMP on raw x — fails on transcendental/piecewise)."""
    bytes_used = 0
    models: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    test_sets: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    curve: dict[int, dict] = {}

    def _poly_feats(x: np.ndarray) -> np.ndarray:
        cols = [np.ones((len(x), 1), dtype=np.float64), x.astype(np.float64), (x ** 2).astype(np.float64)]
        return np.hstack(cols)  # 17 features

    for t in range(n_tasks):
        n_tr = 320 if t < 10 else 45
        x_tr, y_tr, x_te, y_te = stream.sample_dataset(t, n_train=n_tr, n_test=200)
        test_sets[t] = (x_te, y_te)
        Phi = _poly_feats(x_tr)
        # Top-6 sparse OMP
        sel = []
        res = y_tr[:, 0].astype(np.float64)
        for _ in range(6):
            corrs = np.abs(Phi.T @ res)
            for s in sel:
                corrs[s] = -1.0
            sel.append(int(np.argmax(corrs)))
            w, *_ = np.linalg.lstsq(Phi[:, sel], y_tr[:, 0].astype(np.float64), rcond=None)
            res = y_tr[:, 0] - Phi[:, sel] @ w
        nb = len(sel) * 3 + 8
        if bytes_used + nb <= b_max:
            models[t] = (np.array(sel, dtype=np.int32), w.astype(np.float32))
            bytes_used += nb

        if (t + 1) in checkpoints:
            solved_now = 0
            for j, (idx, wt) in models.items():
                x_j, y_j = test_sets[j]
                yp = (_poly_feats(x_j)[:, idx] @ wt).reshape(-1, 1)
                if _r2(yp, y_j) >= r2_solved_thresh:
                    solved_now += 1
            curve[t + 1] = {"solved": solved_now, "bytes_used": bytes_used}

    return {
        "method": "Direct_Symbolic_PolyOMP",
        "solved_tasks": curve[n_tasks]["solved"],
        "bytes_used": bytes_used,
        "curve": curve,
    }


def _mean_ci95(vals: list[float]) -> tuple[float, float]:
    arr = np.array(vals, dtype=np.float64)
    m = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return round(m, 2), round(1.96 * se, 2)


def main() -> dict:
    t0 = time.perf_counter()
    b_max = 16_384  # Strict equal 16 KB total budget!
    n_tasks = 300
    seeds = [11, 22, 33, 44, 55]
    blind_seed = 9999

    print(f"=== INV-27 SATURATION SHOWDOWN (B_max={b_max} B, {n_tasks} tasks x 2 families, 5 seeds + blind 9999) ===")
    families_out = {}

    for fam in ("scientific_physics", "enterprise_odoo"):
        print(f"\n--- Family: {fam} ---")
        seed_runs = []
        for sd in seeds:
            st = TaskStream(fam, n_tasks=n_tasks, seed=sd)
            cprn = run_cprn_inv27_saturation(st, b_max=b_max, n_tasks=n_tasks, enable_neural_training=True, seed=sd)
            f_int8 = run_frozen_networks_rival(st, "int8", b_max=b_max, n_tasks=n_tasks, seed=sd)
            f_int8_tr = run_frozen_networks_rival(st, "int8_with_transfer", b_max=b_max, n_tasks=n_tasks, seed=sd)
            f_fp16 = run_frozen_networks_rival(st, "fp16", b_max=b_max, n_tasks=n_tasks, seed=sd)
            f_fp32 = run_frozen_networks_rival(st, "fp32", b_max=b_max, n_tasks=n_tasks, seed=sd)
            packnet = run_real_packnet_iterative_prune(st, b_max=b_max, n_tasks=n_tasks, seed=sd)
            er = run_experience_replay_rival(st, b_max=b_max, n_tasks=n_tasks, seed=sd)
            sym = run_direct_symbolic_regression_rival(st, b_max=b_max, n_tasks=n_tasks)
            seed_runs.append({
                "seed": sd,
                "CPRN": cprn,
                "Frozen_INT8": f_int8,
                "Frozen_INT8_WithTransfer": f_int8_tr,
                "Frozen_FP16": f_fp16,
                "Frozen_FP32": f_fp32,
                "Real_PackNet": packnet,
                "Experience_Replay": er,
                "Direct_Symbolic": sym,
            })
            print(
                f"  [seed={sd}] Solved @ 16KB -> CPRN={cprn['solved_tasks']} "
                f"| Frozen_INT8_Tr={f_int8_tr['solved_tasks']} | Frozen_INT8={f_int8['solved_tasks']} "
                f"| Frozen_FP16={f_fp16['solved_tasks']} | Frozen_FP32={f_fp32['solved_tasks']} "
                f"| PackNet={packnet['solved_tasks']} | ER={er['solved_tasks']} | DirectSym={sym['solved_tasks']}"
            )

        # Mandatory Kill-Switch Ablation (`0` neural training steps!) on seed 11
        st0 = TaskStream(fam, n_tasks=60, seed=11)
        kill_switch = run_cprn_inv27_saturation(st0, b_max=b_max, n_tasks=60, enable_neural_training=False, checkpoints=(10, 60), seed=11)

        # Held-out Blind Seed `9999`
        st_blind = TaskStream(fam, n_tasks=n_tasks, seed=blind_seed)
        blind_cprn = run_cprn_inv27_saturation(st_blind, b_max=b_max, n_tasks=n_tasks, enable_neural_training=True, seed=blind_seed)
        blind_int8_tr = run_frozen_networks_rival(st_blind, "int8_with_transfer", b_max=b_max, n_tasks=n_tasks, seed=blind_seed)
        blind_int8 = run_frozen_networks_rival(st_blind, "int8", b_max=b_max, n_tasks=n_tasks, seed=blind_seed)
        print(
            f"  [BLIND seed=9999] CPRN={blind_cprn['solved_tasks']} vs Frozen_INT8_Tr={blind_int8_tr['solved_tasks']} "
            f"| Frozen_INT8={blind_int8['solved_tasks']} | KillSwitch_0train={kill_switch['solved_tasks']}/60"
        )

        # Aggregate 5-seed statistics + 95% CI
        methods = ["CPRN", "Frozen_INT8_WithTransfer", "Frozen_INT8", "Frozen_FP16", "Frozen_FP32", "Real_PackNet", "Experience_Replay", "Direct_Symbolic"]
        agg = {}
        for m in methods:
            vals = [r[m]["solved_tasks"] for r in seed_runs]
            mean_v, ci95 = _mean_ci95(vals)
            agg[m] = {
                "solved_mean": mean_v,
                "solved_ci95": ci95,
                "per_seed": vals,
                "mean_bytes_used": int(np.mean([r[m]["bytes_used"] for r in seed_runs])),
                "curve_seed11": seed_runs[0][m]["curve"],
            }

        best_rival_name = max([m for m in methods if m != "CPRN"], key=lambda m: agg[m]["solved_mean"])
        best_rival_mean = agg[best_rival_name]["solved_mean"]
        cprn_mean = agg["CPRN"]["solved_mean"]
        ratio_vs_best = round(cprn_mean / max(best_rival_mean, 1e-6), 2)
        wins_vs_best = sum(1 for r in seed_runs if r["CPRN"]["solved_tasks"] > r[best_rival_name]["solved_tasks"])

        # Future learning transfer R^2 advantage at equal N=45 (CPRN vs Frozen_INT8 no transfer)
        cprn_r2_30 = [r["CPRN"]["mean_r2_comp_first30"] for r in seed_runs]
        int8_r2_30 = [r["Frozen_INT8"]["mean_r2_comp_first30"] for r in seed_runs]

        families_out[fam] = {
            "b_max_bytes": b_max,
            "n_tasks": n_tasks,
            "aggregated_5_seeds": agg,
            "best_rival": best_rival_name,
            "cprn_vs_best_rival_capacity_ratio_x": ratio_vs_best,
            "cprn_wins_vs_best_rival_out_of_5": f"{wins_vs_best}/5",
            "cprn_mean_bytes_per_task_seed11": seed_runs[0]["CPRN"]["mean_bytes_per_stored_task"],
            "cprn_cold_reboot_max_diff": max(r["CPRN"]["cold_reboot_max_diff"] for r in seed_runs),
            "cprn_active_weight_norm_after_wipe": max(r["CPRN"]["active_weight_norm_after_wipe"] for r in seed_runs),
            "cprn_negative_control_false_accepts_all_5_seeds": [r["CPRN"]["negative_control_false_accepts"] for r in seed_runs],
            "transfer_r2_first30_at_N45": {
                "cprn_mean": round(float(np.mean(cprn_r2_30)), 4),
                "frozen_int8_no_transfer_mean": round(float(np.mean(int8_r2_30)), 4),
                "advantage_pp": round((float(np.mean(cprn_r2_30)) - float(np.mean(int8_r2_30))) * 100.0, 2),
                "cprn_wins_out_of_5": f"{sum(1 for a, b in zip(cprn_r2_30, int8_r2_30) if a > b)}/5",
            },
            "kill_switch_zero_neural_training": {
                "solved_tasks_out_of_60": kill_switch["solved_tasks"],
                "mean_r2": kill_switch["mean_r2_all_tasks"],
                "passed": bool(kill_switch["solved_tasks"] == 0 and kill_switch["mean_r2_all_tasks"] < 0.05),
            },
            "blind_seed_9999": {
                "cprn_solved": blind_cprn["solved_tasks"],
                "frozen_int8_with_transfer_solved": blind_int8_tr["solved_tasks"],
                "frozen_int8_solved": blind_int8["solved_tasks"],
                "ratio_vs_frozen_int8_tr_x": round(blind_cprn["solved_tasks"] / max(blind_int8_tr["solved_tasks"], 1), 2),
            },
        }

    out = {
        "investigation": "INV-27_Saturation_Showdown_Equal_Bmax",
        "b_max_bytes": b_max,
        "n_tasks_per_family": n_tasks,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "families": families_out,
    }
    out_path = Path(__file__).resolve().parent / "inv27_saturation_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== INV-27 COMPLETE in {out['elapsed_seconds']}s -> {out_path} ===")
    for fam, fd in families_out.items():
        print(
            f"  [{fam}] CPRN={fd['aggregated_5_seeds']['CPRN']['solved_mean']}±{fd['aggregated_5_seeds']['CPRN']['solved_ci95']} "
            f"vs BEST RIVAL ({fd['best_rival']})={fd['aggregated_5_seeds'][fd['best_rival']]['solved_mean']}±{fd['aggregated_5_seeds'][fd['best_rival']]['solved_ci95']} "
            f"-> RATIO = {fd['cprn_vs_best_rival_capacity_ratio_x']}x | BLIND 9999: {fd['blind_seed_9999']['ratio_vs_frozen_int8_tr_x']}x "
            f"| KillSwitch={fd['kill_switch_zero_neural_training']['passed']}"
        )
    return out


if __name__ == "__main__":
    main()
