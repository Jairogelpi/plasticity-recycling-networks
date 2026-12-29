"""
Plastic Core (INV-09 & INV-10): Slot-isolated modular neural core with
consolidation-oriented regularization (neuron group sparsity + weight L1 +
interval-sensitivity smoothness).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class ConsolidationRegConfig:
    """Hyperparameters for consolidation-oriented training (INV-10)."""
    enabled: bool = True
    lambda_exec_group_l1: float = 1.5e-3   # C_ejecucion: drives redundant neurons to 0
    lambda_desc_weight_l1: float = 8.0e-4  # C_descripcion: sparse input support per neuron
    lambda_cons_smooth: float = 4.0e-4     # C_consolidacion: tightens formal interval bounds


class PlasticSlot:
    """
    A single structurally isolated plastic neural slot (Theorem 3, INV-01.02).
    Owns a disjoint parameter set (W1, b1, W2, b2) so retiring and resetting it
    has provably delta_g == 0 causal interference with all other slots.
    """

    def __init__(self, slot_id: int, in_dim: int, hidden_dim: int, seed: int = 0) -> None:
        self.slot_id = slot_id
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.rng = np.random.default_rng(seed)
        self.owner_task_id: int | None = None
        self.recycle_count: int = 0
        self.W1 = np.zeros((in_dim, hidden_dim), dtype=np.float32)
        self.b1 = np.zeros((1, hidden_dim), dtype=np.float32)
        self.W2 = np.zeros((hidden_dim, 1), dtype=np.float32)
        self.b2 = np.zeros((1, 1), dtype=np.float32)
        self.reinitialize()

    def reinitialize(self) -> None:
        """Fresh Kaiming initialization (identical distribution to t=0, Theorem 6)."""
        self.W1 = (self.rng.standard_normal((self.in_dim, self.hidden_dim)) * np.sqrt(2.0 / self.in_dim)).astype(np.float32)
        self.b1 = np.zeros((1, self.hidden_dim), dtype=np.float32)
        self.W2 = (self.rng.standard_normal((self.hidden_dim, 1)) * np.sqrt(2.0 / self.hidden_dim)).astype(np.float32)
        self.b2 = np.zeros((1, 1), dtype=np.float32)
        self.owner_task_id = None

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pre = x @ self.W1 + self.b1
        h = np.maximum(0.0, pre)
        out = h @ self.W2 + self.b2
        return out, h

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x)[0]

    def param_count(self) -> int:
        return self.W1.size + self.b1.size + self.W2.size + self.b2.size

    def storage_bytes(self) -> int:
        return self.param_count() * 4  # float32


class PlasticCore:
    """
    Fixed-capacity slot-isolated plastic neural core N_{theta_t}.
    Contains K_slots disjoint PlasticSlot modules.
    """

    def __init__(self, in_dim: int, hidden_dim_per_slot: int = 12, n_slots: int = 4, seed: int = 42) -> None:
        self.in_dim = in_dim
        self.hidden_dim_per_slot = hidden_dim_per_slot
        self.n_slots = n_slots
        self.slots: list[PlasticSlot] = [
            PlasticSlot(slot_id=i, in_dim=in_dim, hidden_dim=hidden_dim_per_slot, seed=seed + 101 * i)
            for i in range(n_slots)
        ]

    def free_slots(self) -> list[PlasticSlot]:
        return [s for s in self.slots if s.owner_task_id is None]

    def allocate_slot(self, task_id: int) -> PlasticSlot | None:
        free = self.free_slots()
        if not free:
            return None
        slot = free[0]
        slot.owner_task_id = task_id
        return slot

    def get_slot_for_task(self, task_id: int) -> PlasticSlot | None:
        for s in self.slots:
            if s.owner_task_id == task_id:
                return s
        return None

    def total_bytes(self) -> int:
        return sum(s.storage_bytes() for s in self.slots)

    def train_slot(
        self,
        slot: PlasticSlot,
        x: np.ndarray,
        y: np.ndarray,
        epochs: int = 240,
        lr: float = 0.025,
        reg: ConsolidationRegConfig | None = None,
    ) -> dict:
        """
        Train a single isolated slot with Adam + optional consolidation-oriented
        regularization (INV-10: L_task + lambda1*C_exec + lambda2*C_desc + lambda3*C_cons).
        """
        if reg is None:
            reg = ConsolidationRegConfig()

        params = [slot.W1, slot.b1, slot.W2, slot.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1_c, b2_c, eps = 0.9, 0.999, 1e-8
        n = x.shape[0]
        final_mse = 0.0

        for step in range(1, epochs + 1):
            out, h = slot.forward(x)
            err = out - y
            final_mse = float(np.mean(err * err))
            diff = err * (2.0 / n)

            gW2 = h.T @ diff
            gb2 = np.sum(diff, axis=0, keepdims=True)
            dh = diff @ slot.W2.T
            dpre = dh * (h > 0.0)
            gW1 = x.T @ dpre
            gb1 = np.sum(dpre, axis=0, keepdims=True)

            if reg.enabled:
                # Ramp consolidation penalty gently after initial discovery (avoids NDL INV-06 accuracy collapse)
                ramp = min(1.0, max(0.0, (step - epochs * 0.25) / (epochs * 0.35)))
                if ramp > 0.0:
                    # C_ejecucion: group-lasso per neuron (W1 column + W2 row)
                    col_norms = np.sqrt(np.sum(slot.W1 * slot.W1, axis=0, keepdims=True) + slot.W2.T * slot.W2.T + 1e-8)
                    gW1 += (ramp * reg.lambda_exec_group_l1) * (slot.W1 / col_norms)
                    gW2 += (ramp * reg.lambda_exec_group_l1) * (slot.W2 / col_norms.T)

                    # C_descripcion: L1 sparsity on W1 entries for short symbolic descriptions
                    gW1 += (ramp * reg.lambda_desc_weight_l1) * np.sign(slot.W1)

                    # C_consolidacion: interval-sensitivity smoothness (bounds worst-case Lipschitz / reachable error)
                    w1_l1 = np.sum(np.abs(slot.W1), axis=0, keepdims=True)  # (1, H)
                    gW2 += (ramp * reg.lambda_cons_smooth) * np.sign(slot.W2) * w1_l1.T
                    gW1 += (ramp * reg.lambda_cons_smooth) * np.sign(slot.W1) * np.abs(slot.W2.T)

            grads = [gW1, gb1, gW2, gb2]
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = b1_c * m[i] + (1.0 - b1_c) * g
                v[i] = b2_c * v[i] + (1.0 - b2_c) * (g * g)
                mh = m[i] / (1.0 - b1_c**step)
                vh = v[i] / (1.0 - b2_c**step)
                p -= lr * mh / (np.sqrt(vh) + eps)

        return {"steps": epochs, "final_mse": final_mse}
