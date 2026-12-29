"""
Bloque 4.3: Stateful / Recurrent Certified CPRN Mechanisms (All-Length Contraction Invariant).

Connects CPRN to stateful dynamical systems & neural-decompilation-lab's Cascade.lean / Gates.lean:
A leaky contractive ReLU recurrent slot:
    h_{t+1} = (1 - alpha) * h_t + alpha * ReLU(W_x x_t + W_h h_t + b_h)
    y_t     = c^T h_{t+1} + d

Theorem (proved formally in Lean 4 in theory/lean/CPRN/Stateful.lean):
If contraction factor rho = (1 - alpha) + alpha * ||W_h||_inf < 1,
and one-step compilation discrepancy over bounded states & inputs satisfies
    ||F_net(h, x) - F_prog(h, x)||_inf <= delta_step,
then for EVERY sequence length L >= 1 and EVERY input stream x_1..x_L in D^L:
    ||h_L^net - h_L^prog||_inf <= delta_step / (1 - rho)
    |y_L^net - y_L^prog|       <= ||c||_1 * delta_step / (1 - rho) + delta_out
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class StatefulCertificate:
    status: str  # "ACCEPTED" | "REJECTED"
    contraction_rho: float
    step_error_bound: float
    all_length_state_bound: float
    all_length_output_bound: float
    eps_target: float
    reason: str


@dataclass(frozen=True)
class StatefulSymbolicProgram:
    """Standalone quantized contractive recurrent program (ZERO dependency on neural slot)."""
    program_id: str
    task_id: int
    alpha: float
    W_x: np.ndarray   # (H, d) float16
    W_h: np.ndarray   # (H, H) float16
    b_h: np.ndarray   # (H,) float16
    c_out: np.ndarray # (H,) float16
    d_out: float

    def rollout(self, x_seq: np.ndarray) -> np.ndarray:
        """Roll out over (batch, L, d) -> (batch, L)."""
        b_size, seq_len, _ = x_seq.shape
        h_dim = self.b_h.shape[0]
        h = np.zeros((b_size, h_dim), dtype=np.float64)
        ys = np.zeros((b_size, seq_len), dtype=np.float64)
        wx = self.W_x.astype(np.float64)
        wh = self.W_h.astype(np.float64)
        bh = self.b_h.astype(np.float64)
        co = self.c_out.astype(np.float64)
        for t in range(seq_len):
            pre = x_seq[:, t, :].astype(np.float64) @ wx.T + h @ wh.T + bh
            h = (1.0 - self.alpha) * h + self.alpha * np.maximum(0.0, pre)
            ys[:, t] = h @ co + self.d_out
        return ys.astype(np.float32)

    def serialized_bytes(self) -> int:
        # Header (6B) + float16 arrays (only non-zero entries or compact dense f16)
        n_params = self.W_x.size + self.W_h.size + self.b_h.size + self.c_out.size + 1
        return 6 + n_params * 2


class ContractiveRecurrentSlot:
    """
    Isolated plastic recurrent slot with explicit contraction projection ||W_h||_inf <= rho_max < 1
    so formal all-length certification is guaranteed tractable (lesson from NDL INV-04/05/06).
    """

    def __init__(self, slot_id: int, in_dim: int, state_dim: int = 4, alpha: float = 0.5, seed: int = 0) -> None:
        self.slot_id = slot_id
        self.in_dim = in_dim
        self.state_dim = state_dim
        self.alpha = alpha
        self.rng = np.random.default_rng(seed)
        self.reinitialize()

    def reinitialize(self) -> None:
        self.W_x = (self.rng.standard_normal((self.state_dim, self.in_dim)) * 0.4).astype(np.float32)
        self.W_h = (self.rng.standard_normal((self.state_dim, self.state_dim)) * 0.15).astype(np.float32)
        self._project_contractive(max_row_l1=0.6)
        self.b_h = np.zeros(self.state_dim, dtype=np.float32)
        self.c_out = (self.rng.standard_normal(self.state_dim) * 0.4).astype(np.float32)
        self.d_out = np.float32(0.0)

    def _project_contractive(self, max_row_l1: float = 0.65) -> None:
        """Project rows of W_h into L1 ball <= max_row_l1 so rho = (1-alpha) + alpha*||W_h||_inf < 1."""
        row_l1 = np.sum(np.abs(self.W_h), axis=1, keepdims=True)
        scale = np.minimum(1.0, max_row_l1 / (row_l1 + 1e-12))
        self.W_h *= scale.astype(np.float32)

    def rollout(self, x_seq: np.ndarray) -> np.ndarray:
        b_size, seq_len, _ = x_seq.shape
        h = np.zeros((b_size, self.state_dim), dtype=np.float32)
        ys = np.zeros((b_size, seq_len), dtype=np.float32)
        for t in range(seq_len):
            pre = x_seq[:, t, :] @ self.W_x.T + h @ self.W_h.T + self.b_h
            h = (1.0 - self.alpha) * h + self.alpha * np.maximum(0.0, pre)
            ys[:, t] = h @ self.c_out + self.d_out
        return ys

    def train_bptt(self, x_seq: np.ndarray, y_seq: np.ndarray, epochs: int = 180, lr: float = 0.025) -> float:
        """BPTT with Adam + contractive projection after every step."""
        b_size, seq_len, _ = x_seq.shape
        params = [self.W_x, self.W_h, self.b_h, self.c_out]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        md, vd = 0.0, 0.0
        final_mse = 0.0

        for step in range(1, epochs + 1):
            hs = [np.zeros((b_size, self.state_dim), dtype=np.float32)]
            pres = []
            ys = np.zeros((b_size, seq_len), dtype=np.float32)
            for t in range(seq_len):
                pre = x_seq[:, t, :] @ self.W_x.T + hs[-1] @ self.W_h.T + self.b_h
                pres.append(pre)
                h_next = (1.0 - self.alpha) * hs[-1] + self.alpha * np.maximum(0.0, pre)
                hs.append(h_next)
                ys[:, t] = h_next @ self.c_out + self.d_out

            err = ys - y_seq
            final_mse = float(np.mean(err * err))
            dy = (2.0 / (b_size * seq_len)) * err

            gWx = np.zeros_like(self.W_x)
            gWh = np.zeros_like(self.W_h)
            gbh = np.zeros_like(self.b_h)
            gc = np.zeros_like(self.c_out)
            gd = float(np.sum(dy))
            dh_next = np.zeros((b_size, self.state_dim), dtype=np.float32)

            for t in range(seq_len - 1, -1, -1):
                dh = dh_next + dy[:, t : t + 1] * self.c_out[None, :]
                gc += np.sum(dy[:, t : t + 1] * hs[t + 1], axis=0)
                drelu = dh * self.alpha * (pres[t] > 0.0)
                gWx += drelu.T @ x_seq[:, t, :]
                gWh += drelu.T @ hs[t]
                gbh += np.sum(drelu, axis=0)
                dh_next = (1.0 - self.alpha) * dh + drelu @ self.W_h

            grads = [gWx, gWh, gbh, gc]
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * (g * g)
                mh = m[i] / (1.0 - 0.9**step)
                vh = v[i] / (1.0 - 0.999**step)
                p -= lr * mh / (np.sqrt(vh) + 1e-8)

            md = 0.9 * md + 0.1 * gd
            vd = 0.999 * vd + 0.001 * (gd * gd)
            self.d_out = np.float32(float(self.d_out) - lr * (md / (1.0 - 0.9**step)) / (np.sqrt(vd / (1.0 - 0.999**step)) + 1e-8))
            self._project_contractive(max_row_l1=0.65)

        return final_mse

    def storage_bytes(self) -> int:
        return (self.W_x.size + self.W_h.size + self.b_h.size + self.c_out.size + 1) * 4


def compile_and_certify_stateful(
    slot: ContractiveRecurrentSlot,
    task_id: int,
    eps_target: float = 0.05,
    input_bound: float = 1.0,
) -> tuple[StatefulSymbolicProgram, StatefulCertificate]:
    """
    Compiles a contractive recurrent slot to float16 standalone StatefulSymbolicProgram
    and formally certifies the ALL-LENGTH output discrepancy bound over x_t in [-input_bound, input_bound]^d.
    """
    wx_q = slot.W_x.astype(np.float16)
    wh_q = slot.W_h.astype(np.float16)
    bh_q = slot.b_h.astype(np.float16)
    co_q = slot.c_out.astype(np.float16)
    do_q = float(np.float16(slot.d_out))

    prog = StatefulSymbolicProgram(
        program_id=f"stateful_prog_{task_id}",
        task_id=task_id,
        alpha=slot.alpha,
        W_x=wx_q,
        W_h=wh_q,
        b_h=bh_q,
        c_out=co_q,
        d_out=do_q,
    )

    # 1. Exact contraction constant rho = (1 - alpha) + alpha * ||W_h||_inf
    wh_inf = float(np.max(np.sum(np.abs(slot.W_h.astype(np.float64)), axis=1)))
    rho = (1.0 - slot.alpha) + slot.alpha * wh_inf
    if rho >= 1.0:
        return prog, StatefulCertificate(
            status="REJECTED", contraction_rho=rho, step_error_bound=float("inf"),
            all_length_state_bound=float("inf"), all_length_output_bound=float("inf"),
            eps_target=eps_target, reason=f"Loop not contractive: rho={rho:.4f} >= 1.0.",
        )

    # 2. Exact sound state invariant box ||h_t||_inf <= H_max for all t >= 0 (starting from h_0 = 0):
    #    |h_{t+1}| <= (1 - alpha)|h_t| + alpha * (||W_x||_inf * M_x + ||W_h||_inf * |h_t| + |b_h|_inf)
    #    => H_max = alpha * (||W_x||_inf * M_x + |b_h|_inf) / (1 - rho)
    wx_inf = float(np.max(np.sum(np.abs(slot.W_x.astype(np.float64)), axis=1)))
    bh_inf = float(np.max(np.abs(slot.b_h.astype(np.float64))))
    h_max = slot.alpha * (wx_inf * input_bound + bh_inf) / (1.0 - rho)

    # 3. Exact 1-step discrepancy bound over ALL h in [-H_max, H_max]^H and x in [-M_x, M_x]^d:
    d_wx = float(np.max(np.sum(np.abs(slot.W_x.astype(np.float64) - wx_q.astype(np.float64)), axis=1)))
    d_wh = float(np.max(np.sum(np.abs(slot.W_h.astype(np.float64) - wh_q.astype(np.float64)), axis=1)))
    d_bh = float(np.max(np.abs(slot.b_h.astype(np.float64) - bh_q.astype(np.float64))))
    delta_step = slot.alpha * (d_wx * input_bound + d_wh * h_max + d_bh)

    # 4. All-length geometric series invariant (proved in Lean 4: Stateful.lean!)
    state_bound_all_L = delta_step / (1.0 - rho)
    c_l1 = float(np.sum(np.abs(slot.c_out.astype(np.float64))))
    dc_l1 = float(np.sum(np.abs(slot.c_out.astype(np.float64) - co_q.astype(np.float64))))
    dd = abs(float(slot.d_out) - do_q)
    out_bound_all_L = c_l1 * state_bound_all_L + dc_l1 * (h_max + state_bound_all_L) + dd

    status = "ACCEPTED" if out_bound_all_L <= eps_target else "REJECTED"
    return prog, StatefulCertificate(
        status=status,
        contraction_rho=round(rho, 6),
        step_error_bound=round(delta_step, 6),
        all_length_state_bound=round(state_bound_all_L, 6),
        all_length_output_bound=round(out_bound_all_L, 6),
        eps_target=eps_target,
        reason=f"All-length bound {out_bound_all_L:.6f} {'<=' if status == 'ACCEPTED' else '>'} eps={eps_target:.6f} (rho={rho:.4f}).",
    )
