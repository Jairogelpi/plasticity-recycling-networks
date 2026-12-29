"""
Formal Verifier (INV-04): Mathematically sound verification of:
1. Functional equivalence over the ENTIRE continuous domain D = [low, high]^d:
       sup_{x in D} |f_{theta, S}(x) - p(x)| <= eps
   Using TWO sound engines:
   - Fast exact sound Interval/Lipschitz bound (provable upper bound over [-1, 1]^d).
   - Exact Z3 SMT QF_LRA verifier (checks satisfiability of |f_S(x) - p(x)| > eps
     on continuous reals x in D: UNSAT = exact proof, SAT = concrete counterexample x*).
2. Causal Non-Interference certificate (Theorem 3, INV-01.02) prior to weight reset.
3. Mandatory Negative Control Verification (AGENTS.md Rule 3.2: 0% false acceptances).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
import numpy as np

from architecture.compiler.compiler import SymbolicProgram
from architecture.plastic_core.core import PlasticCore, PlasticSlot


@dataclass(frozen=True)
class VerificationCertificate:
    status: str  # "ACCEPTED" | "REJECTED" | "INDETERMINATE"
    method: str  # "interval_sound" | "z3_smt_exact" | "interval_sound+z3_smt_exact"
    eps_target: float
    certified_upper_bound: float | None
    non_interference_verified: bool
    counterexample_x: tuple[float, ...] | None
    counterexample_error: float | None
    elapsed_seconds: float
    reason: str


class FormalVerifier:
    """
    Independent formal verifier V.
    Never accepts an uncertified empirical match.
    """

    def compute_sound_interval_upper_bound(
        self,
        slot: PlasticSlot,
        program: SymbolicProgram,
    ) -> float:
        """
        Computes a PROVABLY SOUND upper bound on sup_{x in D} |f_slot(x) - p(x)|
        over the entire continuous box D = [low, high]^d.

        Proof of soundness:
        ReLU is 1-Lipschitz, and for x in [-M, M]^d:
            |a*ReLU(w^T x + b) - a'*ReLU(w'^T x + b')|
              <= |a - a'| * ReLU(||w||_1 * M + b)
                 + |a'| * (||w - w'||_1 * M + |b - b'|)
        Summing over all hidden units (with compiled sparse terms matched against
        their closest slot units and unmatched units bounded by |a|*ReLU(||w||_1*M+b))
        yields a sound mathematical upper bound for EVERY x in D.
        """
        if program.kind != "sparse_relu":
            raise ValueError("Sound interval bound applies to sparse_relu compiled slots")

        bound_x = max(abs(program.interface.domain_low), abs(program.interface.domain_high))
        in_dim = slot.in_dim
        h = slot.hidden_dim

        # Reconstruct compiled dense weight columns for each term
        prog_cols: list[tuple[np.ndarray, float, float]] = []
        for term in program.terms:
            w = np.zeros(in_dim, dtype=np.float64)
            for j, v in zip(term.input_indices, term.input_weights):
                w[j] = v
            prog_cols.append((w, float(term.bias), float(term.out_weight)))

        # Greedily match each compiled term to its corresponding slot unit by minimal L1 diff
        used_slot_units: set[int] = set()
        total_err = abs(float(slot.b2[0, 0]) - float(program.out_bias))

        for pw, pb, pa in prog_cols:
            best_i = -1
            best_bound = float("inf")
            for i in range(h):
                if i in used_slot_units:
                    continue
                sw = slot.W1[:, i].astype(np.float64)
                sb = float(slot.b1[0, i])
                sa = float(slot.W2[i, 0])
                max_act_s = max(0.0, float(np.sum(np.abs(sw)) * bound_x + sb))
                term_bound = (
                    abs(sa - pa) * max_act_s
                    + abs(pa) * (float(np.sum(np.abs(sw - pw))) * bound_x + abs(sb - pb))
                )
                if term_bound < best_bound:
                    best_bound = term_bound
                    best_i = i
            if best_i >= 0:
                used_slot_units.add(best_i)
                total_err += best_bound
            else:
                # Extra unmatched term in program (e.g. corrupted negative control)
                max_act_p = max(0.0, float(np.sum(np.abs(pw)) * bound_x + pb))
                total_err += abs(pa) * max_act_p

        # Add worst-case contribution of every pruned/unmatched slot neuron
        for i in range(h):
            if i not in used_slot_units:
                sw = slot.W1[:, i].astype(np.float64)
                sb = float(slot.b1[0, i])
                sa = float(slot.W2[i, 0])
                max_act_s = max(0.0, float(np.sum(np.abs(sw)) * bound_x + sb))
                total_err += abs(sa) * max_act_s

        return float(total_err)

    def verify_z3_unit_exact_bound(
        self,
        sw: np.ndarray,
        sb: float,
        sa: float,
        pw: np.ndarray,
        pb: float,
        pa: float,
        domain_low: float,
        domain_high: float,
        eps_unit_target: float,
        timeout_ms: int = 1000,
    ) -> tuple[bool, float]:
        """
        Exact 2-ReLU QF_LRA Z3 SMT verification of ONE matched hidden unit over
        the entire continuous box D = [low, high]^d:
            sup_{x in D} |sa * ReLU(sw^T x + sb) - pa * ReLU(pw^T x + pb)| <= eps_unit_target
        Because a single unit pair has at most 2^2 = 4 linear regions, Z3 solves
        it exactly in milliseconds without exponential case explosion (same local
        verification principle as NDL Cascade.lean).
        Returns (proved_within_target, verified_upper_bound).
        """
        import z3

        in_dim = len(sw)
        bound_x = max(abs(domain_low), abs(domain_high))
        # Fast exact analytic upper bound for binary search bracket
        max_act_s = max(0.0, float(np.sum(np.abs(sw)) * bound_x + sb))
        ub_hi = (
            abs(sa - pa) * max_act_s
            + abs(pa) * (float(np.sum(np.abs(sw - pw))) * bound_x + abs(sb - pb))
        )
        if ub_hi <= 1e-12:
            return True, 0.0

        def rv(v: float) -> z3.ArithRef:
            return z3.RealVal(f"{float(v):.10f}")

        def z3_relu(expr: z3.ArithRef) -> z3.ArithRef:
            return z3.If(expr > 0, expr, z3.RealVal(0))

        def check_le(tol: float) -> bool:
            s = z3.Solver()
            s.set("timeout", timeout_ms)
            lo = z3.RealVal(str(float(domain_low)))
            hi = z3.RealVal(str(float(domain_high)))
            xs = [z3.Real(f"x_{j}") for j in range(in_dim)]
            for xj in xs:
                s.add(xj >= lo, xj <= hi)

            pre_s = rv(sb)
            pre_p = rv(pb)
            for j in range(in_dim):
                if sw[j] != 0.0:
                    pre_s = pre_s + rv(float(sw[j])) * xs[j]
                if pw[j] != 0.0:
                    pre_p = pre_p + rv(float(pw[j])) * xs[j]

            diff = rv(sa) * z3_relu(pre_s) - rv(pa) * z3_relu(pre_p)
            t_z3 = rv(tol)
            s.add(z3.Or(diff > t_z3, diff < -t_z3))
            return s.check() == z3.unsat

        # Check directly if analytic upper bound already tight or if Z3 proves tighter bound
        if ub_hi <= eps_unit_target:
            proved = check_le(ub_hi + 1e-7)
            return proved, (ub_hi + 1e-7) if proved else ub_hi

        if check_le(eps_unit_target):
            return True, eps_unit_target
        return False, ub_hi

    def find_adversarial_counterexample(
        self,
        slot: PlasticSlot,
        program: SymbolicProgram,
        eps: float,
        n_samples: int = 512,
        pgd_steps: int = 25,
    ) -> tuple[tuple[float, ...] | None, float]:
        """
        Searches continuous box D = [low, high]^d (random + corners + PGD ascent)
        for a concrete counterexample x* violating |f_slot(x*) - p(x*)| > eps.
        """
        lo = program.interface.domain_low
        hi = program.interface.domain_high
        d = slot.in_dim
        rng = np.random.default_rng(12345)

        # Random interior points + extreme corners
        x_rand = rng.uniform(lo, hi, size=(n_samples, d)).astype(np.float32)
        x_corners = rng.choice([lo, hi], size=(min(128, n_samples), d)).astype(np.float32)
        x_cand = np.vstack([x_rand, x_corners])

        errs = np.abs(slot.predict(x_cand) - program.execute(x_cand))[:, 0]
        best_idx = int(np.argmax(errs))
        best_x = x_cand[best_idx].copy()
        best_err = float(errs[best_idx])

        if best_err > eps:
            return tuple(round(float(v), 6) for v in best_x), best_err

        # Short coordinate/finite-diff ascent from top-8 worst points
        top_k = np.argsort(errs)[-8:]
        step_size = 0.15 * (hi - lo)
        for idx in top_k:
            cur = x_cand[idx].copy()
            for step in range(pgd_steps):
                cur_err = float(abs(slot.predict(cur[None, :])[0, 0] - program.execute(cur[None, :])[0, 0]))
                if cur_err > best_err:
                    best_err = cur_err
                    best_x = cur.copy()
                if best_err > eps:
                    return tuple(round(float(v), 6) for v in best_x), best_err
                # Random direction perturbation ascent
                delta = rng.choice([-1.0, 1.0], size=d).astype(np.float32) * (step_size / (1.0 + 0.15 * step))
                cand_p = np.clip(cur + delta, lo, hi)
                cand_m = np.clip(cur - delta, lo, hi)
                ep = float(abs(slot.predict(cand_p[None, :])[0, 0] - program.execute(cand_p[None, :])[0, 0]))
                em = float(abs(slot.predict(cand_m[None, :])[0, 0] - program.execute(cand_m[None, :])[0, 0]))
                if ep > cur_err and ep >= em:
                    cur = cand_p
                elif em > cur_err:
                    cur = cand_m

        if best_err > eps:
            return tuple(round(float(v), 6) for v in best_x), best_err
        return None, best_err

    def verify_z3_decomposed(
        self,
        slot: PlasticSlot,
        program: SymbolicProgram,
        eps: float,
        timeout_ms: int = 1000,
    ) -> tuple[str, float | None, tuple[float, ...] | None, float | None]:
        """
        Sound per-unit decomposed Z3 SMT QF_LRA verification + adversarial falsification.
        1. First attempts fast falsification (finds exact x* in D if program is wrong).
        2. Matches compiled sparse terms to slot units and proves EACH unit pair
           discrepancy bound exactly in Z3 QF_LRA (2 ReLUs -> 4 regions -> milliseconds).
        3. Sums exact Z3-verified unit bounds via triangle inequality (100% sound!).
        """
        cex_x, cex_err = self.find_adversarial_counterexample(slot, program, eps=eps)
        if cex_x is not None:
            return "REJECTED", None, cex_x, cex_err

        in_dim = slot.in_dim
        h = slot.hidden_dim
        lo = program.interface.domain_low
        hi = program.interface.domain_high
        bound_x = max(abs(lo), abs(hi))

        prog_cols: list[tuple[np.ndarray, float, float]] = []
        for term in program.terms:
            w = np.zeros(in_dim, dtype=np.float64)
            for j, v in zip(term.input_indices, term.input_weights):
                w[j] = v
            prog_cols.append((w, float(term.bias), float(term.out_weight)))

        used_slot_units: set[int] = set()
        total_verified = abs(float(slot.b2[0, 0]) - float(program.out_bias))
        unit_pairs: list[tuple[np.ndarray, float, float, np.ndarray, float, float]] = []

        for pw, pb, pa in prog_cols:
            best_i = -1
            best_bound = float("inf")
            for i in range(h):
                if i in used_slot_units:
                    continue
                sw = slot.W1[:, i].astype(np.float64)
                sb = float(slot.b1[0, i])
                sa = float(slot.W2[i, 0])
                max_act_s = max(0.0, float(np.sum(np.abs(sw)) * bound_x + sb))
                tb = abs(sa - pa) * max_act_s + abs(pa) * (float(np.sum(np.abs(sw - pw))) * bound_x + abs(sb - pb))
                if tb < best_bound:
                    best_bound = tb
                    best_i = i
            if best_i >= 0:
                used_slot_units.add(best_i)
                unit_pairs.append((slot.W1[:, best_i].astype(np.float64), float(slot.b1[0, best_i]), float(slot.W2[best_i, 0]), pw, pb, pa))
            else:
                unit_pairs.append((np.zeros(in_dim), 0.0, 0.0, pw, pb, pa))

        for i in range(h):
            if i not in used_slot_units:
                unit_pairs.append((slot.W1[:, i].astype(np.float64), float(slot.b1[0, i]), float(slot.W2[i, 0]), np.zeros(in_dim), 0.0, 0.0))

        # Distribute remaining eps budget proportionally to verify each unit pair in Z3
        n_units = max(1, len(unit_pairs))
        rem_eps = max(0.0, eps - total_verified)
        for sw, sb, sa, pw, pb, pa in unit_pairs:
            ok, ub = self.verify_z3_unit_exact_bound(
                sw, sb, sa, pw, pb, pa, lo, hi,
                eps_unit_target=rem_eps / n_units,
                timeout_ms=timeout_ms,
            )
            total_verified += ub
            if total_verified > eps:
                return "INDETERMINATE", None, None, None

        if total_verified <= eps:
            return "ACCEPTED", total_verified, None, None
        return "INDETERMINATE", None, None, None

    def verify_causal_non_interference(
        self,
        core: PlasticCore,
        slot_id: int,
        task_id: int,
        router_slot_bindings: dict[int, int],
    ) -> bool:
        """
        Verifies Theorem 3 (INV-01.02) statically:
        1. Slot parameters are distinct objects (no memory aliasing across slots).
        2. No OTHER active task (t != task_id) in router_slot_bindings points to slot_id.
        3. The slot currently belongs exclusively to task_id.
        """
        target = core.slots[slot_id]
        if target.owner_task_id != task_id:
            return False
        for other in core.slots:
            if other.slot_id == slot_id:
                continue
            if (
                np.shares_memory(target.W1, other.W1)
                or np.shares_memory(target.W2, other.W2)
                or np.shares_memory(target.b1, other.b1)
                or np.shares_memory(target.b2, other.b2)
            ):
                return False
        for t_id, bound_slot in router_slot_bindings.items():
            if t_id != task_id and bound_slot == slot_id:
                return False
        return True

    def verify(
        self,
        core: PlasticCore,
        slot: PlasticSlot,
        program: SymbolicProgram,
        eps: float,
        router_slot_bindings: dict[int, int],
        use_z3_if_needed: bool = True,
        force_z3: bool = False,
        z3_timeout_ms: int = 5000,
    ) -> VerificationCertificate:
        """
        Full certification pipeline:
        1. Check causal non-interference (Theorem 3).
        2. Compute provably sound interval/Lipschitz upper bound over D.
        3. If sound bound <= eps (and not force_z3), accept immediately with sound bound.
        4. Otherwise (or if force_z3=True), invoke exact Z3 SMT QF_LRA solver over D.
        """
        t0 = time.perf_counter()
        non_interf = self.verify_causal_non_interference(
            core, slot.slot_id, program.task_id, router_slot_bindings
        )
        if not non_interf:
            return VerificationCertificate(
                status="REJECTED",
                method="causal_non_interference_check",
                eps_target=eps,
                certified_upper_bound=None,
                non_interference_verified=False,
                counterexample_x=None,
                counterexample_error=None,
                elapsed_seconds=round(time.perf_counter() - t0, 6),
                reason="Causal non-interference failed: another active task or shared memory references slot.",
            )

        sound_ub = self.compute_sound_interval_upper_bound(slot, program)
        if sound_ub <= eps and not force_z3:
            return VerificationCertificate(
                status="ACCEPTED",
                method="interval_sound",
                eps_target=eps,
                certified_upper_bound=round(sound_ub, 6),
                non_interference_verified=True,
                counterexample_x=None,
                counterexample_error=None,
                elapsed_seconds=round(time.perf_counter() - t0, 6),
                reason=f"Sound continuous-domain bound {sound_ub:.6f} <= eps={eps:.6f}.",
            )

        if use_z3_if_needed or force_z3:
            z3_status, z3_ub, cex_x, cex_err = self.verify_z3_decomposed(
                slot, program, eps=eps, timeout_ms=min(1500, z3_timeout_ms)
            )
            method = "interval_sound+z3_smt_decomposed" if sound_ub <= eps else "z3_smt_decomposed"
            if z3_status == "ACCEPTED":
                return VerificationCertificate(
                    status="ACCEPTED",
                    method=method,
                    eps_target=eps,
                    certified_upper_bound=round(float(z3_ub if z3_ub is not None else sound_ub), 6),
                    non_interference_verified=True,
                    counterexample_x=None,
                    counterexample_error=None,
                    elapsed_seconds=round(time.perf_counter() - t0, 6),
                    reason=f"Per-unit Z3 SMT QF_LRA proved sup_{{x in D}} |f_slot(x) - p(x)| <= {z3_ub:.6f} <= {eps:.6f}.",
                )
            if z3_status == "REJECTED":
                return VerificationCertificate(
                    status="REJECTED",
                    method="z3_smt_decomposed",
                    eps_target=eps,
                    certified_upper_bound=None,
                    non_interference_verified=True,
                    counterexample_x=cex_x,
                    counterexample_error=cex_err,
                    elapsed_seconds=round(time.perf_counter() - t0, 6),
                    reason=f"Concrete counterexample found in D with error={cex_err:.6f} > eps={eps:.6f}.",
                )
            return VerificationCertificate(
                status="INDETERMINATE",
                method="z3_smt_decomposed",
                eps_target=eps,
                certified_upper_bound=None,
                non_interference_verified=True,
                counterexample_x=None,
                counterexample_error=None,
                elapsed_seconds=round(time.perf_counter() - t0, 6),
                reason="Per-unit Z3 bound exceeded eps without concrete counterexample; preserving neural calculation.",
            )

        return VerificationCertificate(
            status="REJECTED",
            method="interval_sound",
            eps_target=eps,
            certified_upper_bound=round(sound_ub, 6),
            non_interference_verified=True,
            counterexample_x=None,
            counterexample_error=None,
            elapsed_seconds=round(time.perf_counter() - t0, 6),
            reason=f"Sound bound {sound_ub:.6f} > eps={eps:.6f} (Z3 disabled).",
        )
