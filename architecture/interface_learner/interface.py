"""
Interface Learner (INV-02): Extracts explicit input/output/domain contracts
for candidate mechanisms discovered inside a PlasticSlot.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class MechanismInterface:
    input_dim: int
    active_input_indices: tuple[int, ...]
    output_dim: int
    domain_low: float
    domain_high: float
    is_stateful: bool = False

    def serialized_bytes(self) -> int:
        # 2 bytes header + 1 byte per active input index + 8 bytes domain bounds (2 float32)
        return 2 + len(self.active_input_indices) + 8


class InterfaceLearner:
    """Infers the minimal active input interface and certified box domain D = [low, high]^d."""

    def infer(
        self,
        W1_sparse: np.ndarray,
        active_neurons: list[int],
        domain_low: float = -1.0,
        domain_high: float = 1.0,
    ) -> MechanismInterface:
        in_dim = W1_sparse.shape[0]
        if not active_neurons:
            active_inputs: tuple[int, ...] = ()
        else:
            sub = W1_sparse[:, active_neurons]
            used = np.where(np.any(np.abs(sub) > 0.0, axis=1))[0]
            active_inputs = tuple(int(i) for i in used)
        return MechanismInterface(
            input_dim=in_dim,
            active_input_indices=active_inputs,
            output_dim=1,
            domain_low=domain_low,
            domain_high=domain_high,
            is_stateful=False,
        )
