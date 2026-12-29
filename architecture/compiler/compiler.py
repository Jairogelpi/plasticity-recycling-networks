"""
Knowledge Compiler (INV-03): Compiles a discovered neural mechanism into a
100% standalone, compact, binary-serializable SymbolicProgram (zero references
to PlasticCore or its weights).

Supports two compiled program forms:
1. Sparse Piecewise-Linear ReLU Program (compiled directly from active slot weights
   with float16 quantization + sparse coordinate encoding for exact byte compactness).
2. Compositional Linear/Affine Program over previously certified programs in K_t (INV-08).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
import numpy as np

from architecture.interface_learner.interface import InterfaceLearner, MechanismInterface
from architecture.mechanism_discovery.discovery import DiscoveredMechanism
from architecture.plastic_core.core import PlasticSlot


@dataclass(frozen=True)
class SparseReluTerm:
    """One symbolic term: w_out * ReLU(sum_{(j, c) in terms} c * x_j + bias)."""
    input_indices: tuple[int, ...]
    input_weights: tuple[float, ...]  # stored as float16 on wire
    bias: float                       # stored as float16 on wire
    out_weight: float                 # stored as float16 on wire


@dataclass(frozen=True)
class SymbolicProgram:
    """
    Standalone executable piecewise-linear program p(x) in K_t.
    Executes with ZERO access to any neural network weights.
    """
    program_id: str
    task_id: int
    interface: MechanismInterface
    terms: tuple[SparseReluTerm, ...]
    out_bias: float
    kind: str = "sparse_relu"  # "sparse_relu" | "composite"
    callee_ids: tuple[str, ...] = ()
    callee_weights: tuple[float, ...] = ()

    def execute(self, x: np.ndarray, registry_lookup: dict[str, "SymbolicProgram"] | None = None) -> np.ndarray:
        """Execute standalone program on batch x of shape (N, d)."""
        x_arr = np.asarray(x, dtype=np.float64)
        n = x_arr.shape[0]
        y = np.full((n, 1), self.out_bias, dtype=np.float64)

        if self.kind == "composite":
            if registry_lookup is None:
                raise ValueError("Composite program requires registry_lookup of callees")
            for cid, cw in zip(self.callee_ids, self.callee_weights):
                callee = registry_lookup[cid]
                y += cw * callee.execute(x_arr, registry_lookup)
            return y.astype(np.float32)

        for term in self.terms:
            pre = np.full(n, term.bias, dtype=np.float64)
            for j, w in zip(term.input_indices, term.input_weights):
                pre += w * x_arr[:, j]
            y[:, 0] += term.out_weight * np.maximum(0.0, pre)
        return y.astype(np.float32)

    def to_bytes(self) -> bytes:
        """Exact binary serialization (used for strict zero-cheat B_total accounting)."""
        buf = bytearray()
        if self.kind == "composite":
            # Magic 'C' (1B) + num_callees (1B) + out_bias (2B f16) + per callee: id_hash (2B) + weight (2B f16)
            buf += struct.pack("<BBe", ord("C"), len(self.callee_ids), float(np.float16(self.out_bias)))
            for cid, cw in zip(self.callee_ids, self.callee_weights):
                buf += struct.pack("<He", hash(cid) & 0xFFFF, float(np.float16(cw)))
            return bytes(buf)

        # Magic 'R' (1B) + num_terms (1B) + out_bias (2B f16)
        buf += struct.pack("<BBe", ord("R"), len(self.terms), float(np.float16(self.out_bias)))
        for term in self.terms:
            # nnz (1B) + bias (2B f16) + out_weight (2B f16) + per nz: idx (1B) + weight (2B f16)
            buf += struct.pack(
                "<Bee",
                len(term.input_indices),
                float(np.float16(term.bias)),
                float(np.float16(term.out_weight)),
            )
            for j, w in zip(term.input_indices, term.input_weights):
                buf += struct.pack("<Be", j, float(np.float16(w)))
        return bytes(buf)

    def serialized_bytes(self) -> int:
        return len(self.to_bytes()) + self.interface.serialized_bytes()

    def flops_per_eval(self) -> int:
        if self.kind == "composite":
            return 2 * len(self.callee_ids) + 1
        return sum(2 * len(t.input_indices) + 3 for t in self.terms) + 1


class KnowledgeCompiler:
    """Compiles a PlasticSlot + DiscoveredMechanism into a quantized sparse SymbolicProgram."""

    def __init__(self) -> None:
        self.interface_learner = InterfaceLearner()

    def compile_slot(
        self,
        slot: PlasticSlot,
        mech: DiscoveredMechanism,
        task_id: int,
        domain_low: float = -1.0,
        domain_high: float = 1.0,
        quantize_f16: bool = True,
    ) -> SymbolicProgram:
        def q(val: float) -> float:
            return float(np.float16(val)) if quantize_f16 else float(val)

        w1_sparse = np.zeros_like(slot.W1, dtype=np.float64)
        terms: list[SparseReluTerm] = []

        for idx in mech.active_neurons:
            col = slot.W1[:, idx].astype(np.float64)
            nz_indices: list[int] = []
            nz_weights: list[float] = []
            for j in range(slot.in_dim):
                if abs(col[j]) > mech.weight_prune_threshold:
                    qv = q(float(col[j]))
                    if qv != 0.0:
                        nz_indices.append(j)
                        nz_weights.append(qv)
                        w1_sparse[j, idx] = qv
            if nz_indices or float(slot.b1[0, idx]) > 0.0:
                terms.append(
                    SparseReluTerm(
                        input_indices=tuple(nz_indices),
                        input_weights=tuple(nz_weights),
                        bias=q(float(slot.b1[0, idx])),
                        out_weight=q(float(slot.W2[idx, 0])),
                    )
                )

        iface = self.interface_learner.infer(
            w1_sparse, list(mech.active_neurons), domain_low=domain_low, domain_high=domain_high
        )
        return SymbolicProgram(
            program_id=f"prog_task_{task_id}",
            task_id=task_id,
            interface=iface,
            terms=tuple(terms),
            out_bias=q(float(slot.b2[0, 0])),
            kind="sparse_relu",
        )
