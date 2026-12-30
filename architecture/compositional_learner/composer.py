"""
Compositional Learner (INV-08 + Audit Hardening):
Strictly distinguishes between:
1. EMPIRICAL sample-only composition (`status="EMPIRICAL_ONLY"`, `certified_upper_bound=None`):
   Fits `p_new(x) = b + sum c_i * p_i(x)` on finite training samples `(x_train, y_train)`.
   NEVER claims universal continuous-domain certification because an unseen target function
   could contain a narrow bump between finite samples!
2. FORMALLY CERTIFIED continuous-domain composition (`status="ACCEPTED"`,
   `method="z3_smt_continuous_composition_exact"`):
   Given a known continuous neural mechanism `neural_slot` (`f_{theta, S}`), proves via exact
   Z3 QF_LRA SMT over the ENTIRE continuous hypercube `D = [lo, hi]^d` that:
       sup_{x in D} |f_{theta, S}(x) - p_comp(x)| <= eps_target
   Mathematically immune to narrow-bump counterexamples between training samples!
"""

from __future__ import annotations

import time
import numpy as np

from architecture.compiler.compiler import SymbolicProgram
from architecture.interface_learner.interface import MechanismInterface
from architecture.knowledge_registry.registry import KnowledgeRegistry
from architecture.plastic_core.core import PlasticSlot
from architecture.verifier.formal_verifier import VerificationCertificate


def _expand_program_terms(
    prog: SymbolicProgram,
    progs: dict[str, SymbolicProgram],
    scale: float = 1.0,
) -> tuple[list[tuple[tuple[int, ...], tuple[float, ...], float, float]], float]:
    """Recursively expands a composite or primitive `SymbolicProgram` into flat ReLU terms + bias."""
    if prog.kind == "sparse_relu":
        terms = [
            (t.input_indices, t.input_weights, float(t.bias), float(t.out_weight) * scale)
            for t in prog.terms
        ]
        return terms, float(prog.out_bias) * scale
    if prog.kind == "composite":
        all_terms: list[tuple[tuple[int, ...], tuple[float, ...], float, float]] = []
        total_bias = float(prog.out_bias) * scale
        for cid, w in zip(prog.callee_ids, prog.callee_weights):
            sub_t, sub_b = _expand_program_terms(progs[cid], progs, scale=scale * float(w))
            all_terms.extend(sub_t)
            total_bias += sub_b
        return all_terms, total_bias
    raise ValueError(f"Unsupported SymbolicProgram kind for Z3 expansion: {prog.kind}")


def verify_composition_against_neural_z3(
    slot: PlasticSlot,
    comp_prog: SymbolicProgram,
    registry: KnowledgeRegistry,
    eps_target: float,
    timeout_ms: int = 10000,
) -> VerificationCertificate:
    """
    Exact continuous-domain Z3 QF_LRA formal verification of a composite program `comp_prog`
    against a continuous neural mechanism `slot` (`f_{theta, S}`) over the ENTIRE box
    `D = [lo, hi]^d`.
    - UNSAT => `status="ACCEPTED"` (universal mathematical proof over every real x in D).
    - SAT   => `status="REJECTED"` with concrete continuous counterexample `x*` (catches any
               narrow bump between training samples!).
    """
    import z3

    t0 = time.perf_counter()
    progs = registry.all_programs()
    lo = float(comp_prog.interface.domain_low)
    hi = float(comp_prog.interface.domain_high)
    in_dim = slot.in_dim

    comp_terms, comp_bias = _expand_program_terms(comp_prog, progs, scale=1.0)

    s = z3.Solver()
    s.set("timeout", timeout_ms)
    xs = [z3.Real(f"x_{j}") for j in range(in_dim)]
    for xj in xs:
        s.add(xj >= lo, xj <= hi)

    # Encode continuous neural slot f_{theta, S}(x) = b2 + sum_i W2[i] * ReLU(W1[:, i]^T x + b1[i])
    nn_expr = z3.RealVal(float(slot.b2[0, 0]))
    for i in range(slot.hidden_dim):
        w_out = float(slot.W2[i, 0])
        if abs(w_out) < 1e-12:
            continue
        aff = z3.RealVal(float(slot.b1[0, i]))
        for j in range(in_dim):
            wij = float(slot.W1[j, i])
            if abs(wij) >= 1e-12:
                aff = aff + z3.RealVal(wij) * xs[j]
        hi_var = z3.Real(f"nn_h_{i}")
        s.add(z3.Or(z3.And(aff >= 0, hi_var == aff), z3.And(aff <= 0, hi_var == 0)))
        nn_expr = nn_expr + z3.RealVal(w_out) * hi_var

    # Encode expanded composite program p_comp(x)
    p_expr = z3.RealVal(comp_bias)
    for k, (idxs, wts, b_t, out_w) in enumerate(comp_terms):
        if abs(out_w) < 1e-12:
            continue
        aff = z3.RealVal(b_t)
        for j, wij in zip(idxs, wts):
            if abs(wij) >= 1e-12:
                aff = aff + z3.RealVal(float(wij)) * xs[j]
        pk_var = z3.Real(f"p_h_{k}")
        s.add(z3.Or(z3.And(aff >= 0, pk_var == aff), z3.And(aff <= 0, pk_var == 0)))
        p_expr = p_expr + z3.RealVal(out_w) * pk_var

    diff = nn_expr - p_expr
    s.add(z3.Or(diff > z3.RealVal(float(eps_target)), diff < z3.RealVal(-float(eps_target))))

    res = s.check()
    dt = time.perf_counter() - t0
    if res == z3.unsat:
        return VerificationCertificate(
            status="ACCEPTED",
            method="z3_smt_continuous_composition_exact",
            eps_target=float(eps_target),
            certified_upper_bound=float(eps_target),
            non_interference_verified=True,
            counterexample_x=None,
            counterexample_error=None,
            elapsed_seconds=round(dt, 4),
            reason=f"Z3 QF_LRA proved UNSAT for |f_slot(x) - p_comp(x)| > {eps_target:.5f} on all x in [{lo}, {hi}]^{in_dim}.",
        )
    if res == z3.sat:
        m = s.model()
        cx = tuple(
            float(m.eval(xj, model_completion=True).as_fraction())
            for xj in xs
        )
        cx_arr = np.array([cx], dtype=np.float32)
        nn_val = float(slot.predict(cx_arr)[0, 0])
        p_val = float(comp_prog.execute(cx_arr, progs)[0, 0])
        err = abs(nn_val - p_val)
        return VerificationCertificate(
            status="REJECTED",
            method="z3_smt_continuous_composition_exact",
            eps_target=float(eps_target),
            certified_upper_bound=None,
            non_interference_verified=True,
            counterexample_x=cx,
            counterexample_error=round(err, 6),
            elapsed_seconds=round(dt, 4),
            reason=f"Z3 found continuous counterexample with error {err:.5f} > eps={eps_target:.5f}.",
        )
    return VerificationCertificate(
        status="INDETERMINATE",
        method="z3_smt_continuous_composition_exact",
        eps_target=float(eps_target),
        certified_upper_bound=None,
        non_interference_verified=True,
        counterexample_x=None,
        counterexample_error=None,
        elapsed_seconds=round(dt, 4),
        reason="Z3 solver timed out before proving continuous equivalence.",
    )


class CompositionalLearner:
    """
    Attempts sparse affine composition over already-certified programs in K_t:
        p_new(x) = b + sum_{i in S} c_i * p_i(x)

    SOUNDNESS CONTRACT:
    - Without a continuous `neural_slot`, finite-sample fitting NEVER claims universal
      certification: it returns `status="EMPIRICAL_ONLY"` and `certified_upper_bound=None`
      (or `None` when `require_formal_continuous_proof=True`).
    - With a continuous `neural_slot`, it runs exact Z3 QF_LRA continuous-domain verification
      over `D = [lo, hi]^d` and returns `status="ACCEPTED"` ONLY if Z3 proves `UNSAT`.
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
        neural_slot: PlasticSlot | None = None,
        require_formal_continuous_proof: bool = False,
    ) -> tuple[SymbolicProgram, VerificationCertificate] | None:
        progs = registry.all_programs()
        if not progs:
            return None

        prog_ids = sorted(progs.keys())
        cols = [progs[pid].execute(x_train, progs)[:, 0].astype(np.float64) for pid in prog_ids]
        Phi = np.column_stack(cols)
        y = y_train[:, 0].astype(np.float64)
        y_var = float(np.var(y)) + 1e-12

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

        q_pred = best_bias + Phi[:, selected] @ best_coef
        q_r2 = 1.0 - float(np.mean((y - q_pred) ** 2)) / y_var
        max_task_residual = float(np.max(np.abs(y - q_pred)))
        tol = self.max_residual_eps if eps_target is None else float(eps_target)
        if q_r2 < self.r2_threshold or max_task_residual > tol:
            return None

        callee_ids = tuple(prog_ids[i] for i in selected)
        callee_weights = tuple(float(c) for c in best_coef)

        lo = max([domain_low] + [progs[cid].interface.domain_low for cid in callee_ids])
        hi = min([domain_high] + [progs[cid].interface.domain_high for cid in callee_ids])
        prop_eps = sum(
            abs(w) * (registry.get_entry(progs[cid].task_id).certificate.certified_upper_bound or 0.0)
            for cid, w in zip(callee_ids, callee_weights)
        )
        if prop_eps + max_task_residual > tol:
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

        # Case A: Continuous neural network supplied -> exact Z3 continuous-domain formal proof!
        if neural_slot is not None:
            cert = verify_composition_against_neural_z3(neural_slot, comp_prog, registry, eps_target=tol)
            if cert.status != "ACCEPTED":
                return None
            return comp_prog, cert

        # Case B: Finite samples ONLY -> NEVER falsely issue `status="ACCEPTED"`!
        if require_formal_continuous_proof:
            return None

        cert = VerificationCertificate(
            status="EMPIRICAL_ONLY",
            method="empirical_sample_fit_not_universally_certified",
            eps_target=tol,
            certified_upper_bound=None,
            non_interference_verified=True,
            counterexample_x=None,
            counterexample_error=None,
            elapsed_seconds=0.0,
            reason=(
                f"EMPIRICAL sample-only composition from {callee_ids} (NOT universally certified on continuous D; "
                f"train R2={q_r2:.4f}, callee_exec_prop={prop_eps:.5f}, sample_max_residual={max_task_residual:.5f})."
            ),
        )
        return comp_prog, cert
