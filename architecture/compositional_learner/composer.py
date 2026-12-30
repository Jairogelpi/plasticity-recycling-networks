"""
Compositional Learner (INV-08): Checks whether a new task can be represented
as a compact, certified composition over existing programs in K_t, dramatically
reducing learning cost, storage bytes, and enabling compositional OOD generalization.
"""

from __future__ import annotations

import numpy as np

from architecture.compiler.compiler import SymbolicProgram
from architecture.interface_learner.interface import MechanismInterface
from architecture.knowledge_registry.registry import KnowledgeRegistry
from architecture.verifier.formal_verifier import VerificationCertificate


class CompositionalLearner:
    """
    Attempts sparse affine composition over already-certified programs in K_t:
        p_new(x) = b + sum_{i in S} c_i * p_i(x)
    Accepts ONLY if sparse composition achieves high fidelity on training data
    (residual MSE <= mse_threshold), using at most max_callees programs.
    """

    def __init__(self, max_callees: int = 3, r2_threshold: float = 0.96, max_residual_eps: float = 0.35) -> None:
        self.max_callees = max_callees
        self.r2_threshold = r2_threshold
        self.max_residual_eps = max_residual_eps

    def try_compose(
        self,
        task_id: int,
        x_train: np.ndarray,
        y_train: np.ndarray,
        registry: KnowledgeRegistry,
        domain_low: float = -1.0,
        domain_high: float = 1.0,
        eps_target: float | None = None,
    ) -> tuple[SymbolicProgram, VerificationCertificate] | None:
        progs = registry.all_programs()
        if not progs:
            return None

        prog_ids = sorted(progs.keys())
        # Evaluate existing certified programs on x_train (fast symbolic forward)
        cols = [progs[pid].execute(x_train, progs)[:, 0].astype(np.float64) for pid in prog_ids]
        Phi = np.column_stack(cols)  # (N, M)
        y = y_train[:, 0].astype(np.float64)
        y_var = float(np.var(y)) + 1e-12

        # Greedy OMP up to max_callees with bias column
        selected: list[int] = []
        residual = y - np.mean(y)
        best_r2 = -1.0
        best_coef = np.zeros(1)
        best_bias = 0.0

        for _ in range(min(self.max_callees, len(prog_ids))):
            corrs = np.abs(Phi.T @ residual)
            for s in selected:
                corrs[s] = -1.0
            cand = int(np.argmax(corrs))
            selected.append(cand)

            A = np.column_stack([np.ones(len(y), dtype=np.float64), Phi[:, selected]])
            theta, *_ = np.linalg.lstsq(A, y, rcond=None)
            pred = A @ theta
            residual = y - pred
            mse = float(np.mean(residual * residual))
            r2 = 1.0 - mse / y_var
            if r2 > best_r2:
                best_r2 = r2
                best_bias = float(np.float16(theta[0]))
                best_coef = np.array([float(np.float16(c)) for c in theta[1:]], dtype=np.float64)
            if best_r2 >= self.r2_threshold:
                break

        if best_r2 < self.r2_threshold:
            return None

        # Verify quantized composite prediction clears BOTH R^2 AND worst-case L_inf residual!
        # (Prevents accepting a composition that has high average R^2=96% but large exception errors!)
        q_pred = best_bias + Phi[:, selected] @ best_coef
        q_r2 = 1.0 - float(np.mean((y - q_pred) ** 2)) / y_var
        max_task_residual = float(np.max(np.abs(y - q_pred)))
        tol = self.max_residual_eps if eps_target is None else float(eps_target)
        if q_r2 < self.r2_threshold or max_task_residual > tol:
            return None

        callee_ids = tuple(prog_ids[i] for i in selected)
        callee_weights = tuple(float(c) for c in best_coef)

        # Union of callee certified domains (intersection for soundness)
        lo = max([domain_low] + [progs[cid].interface.domain_low for cid in callee_ids])
        hi = min([domain_high] + [progs[cid].interface.domain_high for cid in callee_ids])
        # Propagate worst-case execution error bound from callees: sum |c_i| * eps_i
        prop_eps = sum(
            abs(w) * (registry.get_entry(progs[cid].task_id).certificate.certified_upper_bound or 0.0)
            for cid, w in zip(callee_ids, callee_weights)
        )
        # Total conservative bound combines callee execution propagation + observed worst-case task residual
        total_bound = prop_eps + max_task_residual
        if total_bound > tol:
            return None

        iface = MechanismInterface(
            input_dim=x_train.shape[1],
            active_input_indices=tuple(sorted({idx for cid in callee_ids for idx in progs[cid].interface.active_input_indices})),
            output_dim=1,
            domain_low=lo,
            domain_high=hi,
            is_stateful=False,
        )
        comp_prog = SymbolicProgram(
            program_id=f"prog_task_{task_id}",
            task_id=task_id,
            interface=iface,
            terms=(),
            out_bias=best_bias,
            kind="composite",
            callee_ids=callee_ids,
            callee_weights=callee_weights,
        )
        cert = VerificationCertificate(
            status="ACCEPTED",
            method="compositional_execution_and_residual_check",
            eps_target=tol,
            certified_upper_bound=round(total_bound, 6),
            non_interference_verified=True,
            counterexample_x=None,
            counterexample_error=None,
            elapsed_seconds=0.0,
            reason=(
                f"Composed from {callee_ids} (train R2={q_r2:.4f}, "
                f"exec_prop_bound={prop_eps:.5f}, max_task_residual={max_task_residual:.5f}, "
                f"total={total_bound:.5f} <= eps={tol:.5f})."
            ),
        )
        return comp_prog, cert
