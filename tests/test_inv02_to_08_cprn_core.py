"""
Fase II Verification Tests (INV-02 through INV-08):
1. Exact Z3 SMT QF_LRA certification on continuous domain D = [-1, 1]^d.
2. Mandatory Negative Control Battery (AGENTS.md Rule 3.2): 0% false acceptances on
   genuinely corrupted programs whose violation is independently verified first.
3. Causal Non-Interference rejection control when a second task shares a slot.
4. Physical Active-Weight Wiping & Zero-Forgetting Independence (INV-05 to INV-07).
5. Economic Controller honest rejection of non-compressive / uncertified tasks.
6. Compositional Learning over certified K_t programs (INV-08).
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from architecture.compiler.compiler import SparseReluTerm, SymbolicProgram  # noqa: E402
from architecture.cprn import CPRN  # noqa: E402
from architecture.plastic_core.core import ConsolidationRegConfig  # noqa: E402
from sota.REPRODUCTIONS.run_rivals_benchmark import make_benchmark, mse_r2  # noqa: E402


def test_z3_exact_certification_and_zero_false_acceptances_negative_controls() -> None:
    """
    INV-04 + AGENTS.md Rule 3.2:
    - Certify a real trained neural slot with BOTH sound interval bound AND exact Z3 SMT.
    - Corrupt the compiled program in 6 genuinely violating ways (verified on real x in D first).
    - Assert FormalVerifier REJECTS 100% of genuinely wrong programs (0 false acceptances!).
    """
    _, datasets, _ = make_benchmark(n_tasks=3, input_dim=8, n_train=240, n_test=100, seed=11)
    x_tr, y_tr, x_te, _ = datasets[0]

    cprn = CPRN(in_dim=8, hidden_dim_per_slot=8, n_slots=2, eps_cert=0.08, seed=11)
    slot = cprn.core.allocate_slot(task_id=0)
    assert slot is not None
    cprn.router.bind_neural_task(0, slot.slot_id)
    cprn.core.train_slot(slot, x_tr, y_tr, epochs=240, lr=0.025, reg=ConsolidationRegConfig(enabled=True))

    mech = cprn.discovery.discover(slot, eps_budget=0.08)
    prog = cprn.compiler.compile_slot(slot, mech, task_id=0)

    # 1. Exact Z3 SMT verification over continuous [-1, 1]^8 must ACCEPT
    cert = cprn.verifier.verify(
        cprn.core, slot, prog, eps=0.08,
        router_slot_bindings=cprn.router.neural_slot_bindings,
        use_z3_if_needed=True, force_z3=True, z3_timeout_ms=8000,
    )
    assert cert.status == "ACCEPTED", f"Expected Z3 ACCEPTED, got {cert}"
    assert cert.non_interference_verified is True

    # 2. Mandatory negative control battery: build 6 GENUINELY WRONG programs
    bad_programs: list[SymbolicProgram] = []
    # (a) Corrupt output bias by +0.25 (> eps=0.08 everywhere)
    bad_programs.append(
        SymbolicProgram(
            program_id=prog.program_id, task_id=0, interface=prog.interface,
            terms=prog.terms, out_bias=prog.out_bias + 0.25,
        )
    )
    # (b) Corrupt output bias by -0.25
    bad_programs.append(
        SymbolicProgram(
            program_id=prog.program_id, task_id=0, interface=prog.interface,
            terms=prog.terms, out_bias=prog.out_bias - 0.25,
        )
    )
    # (c) Drop the strongest active ReLU term
    if len(prog.terms) >= 1:
        strongest = max(range(len(prog.terms)), key=lambda idx: abs(prog.terms[idx].out_weight))
        dropped = tuple(t for i, t in enumerate(prog.terms) if i != strongest)
        bad_programs.append(
            SymbolicProgram(
                program_id=prog.program_id, task_id=0, interface=prog.interface,
                terms=dropped, out_bias=prog.out_bias,
            )
        )
        # (d) Flip sign of strongest term's output weight
        t0 = prog.terms[strongest]
        flipped = SparseReluTerm(t0.input_indices, t0.input_weights, t0.bias, -t0.out_weight)
        terms_flip = tuple(flipped if i == strongest else t for i, t in enumerate(prog.terms))
        bad_programs.append(
            SymbolicProgram(
                program_id=prog.program_id, task_id=0, interface=prog.interface,
                terms=terms_flip, out_bias=prog.out_bias,
            )
        )
        # (e) Shift strongest term's bias by +0.6
        shifted = SparseReluTerm(t0.input_indices, t0.input_weights, t0.bias + 0.6, t0.out_weight)
        terms_shift = tuple(shifted if i == strongest else t for i, t in enumerate(prog.terms))
        bad_programs.append(
            SymbolicProgram(
                program_id=prog.program_id, task_id=0, interface=prog.interface,
                terms=terms_shift, out_bias=prog.out_bias,
            )
        )
    # (f) Constant zero program
    bad_programs.append(
        SymbolicProgram(
            program_id=prog.program_id, task_id=0, interface=prog.interface,
            terms=(), out_bias=0.0,
        )
    )

    # First verify every negative control ACTUALLY violates eps on x_te (lesson from NDL INV-07/08!)
    verified_violators = []
    for bp in bad_programs:
        max_emp_err = float(np.max(np.abs(slot.predict(x_te) - bp.execute(x_te))))
        if max_emp_err > 0.085:
            verified_violators.append(bp)
    assert len(verified_violators) >= 4, "Need at least 4 verified violating negative controls"

    # Now assert ZERO false acceptances!
    for bp in verified_violators:
        bad_cert = cprn.verifier.verify(
            cprn.core, slot, bp, eps=0.08,
            router_slot_bindings=cprn.router.neural_slot_bindings,
            use_z3_if_needed=True, force_z3=True, z3_timeout_ms=8000,
        )
        assert bad_cert.status == "REJECTED", f"FALSE ACCEPTANCE on genuinely wrong program: {bad_cert}"
        assert bad_cert.counterexample_x is not None
        assert bad_cert.counterexample_error is not None and bad_cert.counterexample_error > 0.079


def test_causal_non_interference_blocks_unsafe_recycle() -> None:
    """INV-04 + INV-01.02: If another active task binds to the same slot, verifier MUST reject."""
    _, datasets, _ = make_benchmark(n_tasks=2, input_dim=8, n_train=200, n_test=80, seed=5)
    cprn = CPRN(in_dim=8, hidden_dim_per_slot=8, n_slots=2, eps_cert=0.08, seed=5)
    slot = cprn.core.allocate_slot(task_id=0)
    assert slot is not None
    cprn.router.bind_neural_task(0, slot.slot_id)
    # Simulate an unsafe shared pointer from task 1 to slot 0!
    cprn.router.bind_neural_task(1, slot.slot_id)
    cprn.core.train_slot(slot, datasets[0][0], datasets[0][1], epochs=150)
    mech = cprn.discovery.discover(slot, eps_budget=0.08)
    prog = cprn.compiler.compile_slot(slot, mech, task_id=0)

    cert = cprn.verifier.verify(
        cprn.core, slot, prog, eps=0.08,
        router_slot_bindings=cprn.router.neural_slot_bindings,
    )
    assert cert.status == "REJECTED"
    assert cert.non_interference_verified is False


def test_active_weight_wiping_independence_and_zero_forgetting() -> None:
    """
    INV-05, INV-06, INV-07:
    Train 6 tasks sequentially using ONLY n_slots=2 (impossible without recycling!).
    Then ZERO OUT the entire PlasticCore and confirm all 6 consolidated tasks
    still execute independently with 0.000 degradation!
    """
    _, datasets, _ = make_benchmark(n_tasks=6, input_dim=12, n_train=320, n_test=160, seed=42)
    cprn = CPRN(
        in_dim=12, hidden_dim_per_slot=12, n_slots=2, eps_cert=0.10,
        enable_composition=False, enable_recycling=True, use_z3_verifier=True, force_z3_every_n=3, seed=42,
    )
    initial_r2s: list[float] = []
    for t in range(6):
        rec = cprn.learn_task(t, datasets[t][0], datasets[t][1], epochs=240)
        assert rec.mode == "consolidated_recycled", f"Task {t} failed to consolidate/recycle: {rec}"
        assert rec.free_slots_after == 2  # Both slots restored to FREE!
        _, r2 = mse_r2(cprn.predict(t, datasets[t][2]), datasets[t][3])
        assert r2 >= 0.85, f"Task {t} R2 too low: {r2}"
        initial_r2s.append(r2)

    # Destroy EVERY weight in PlasticCore (proving 100% independence of K_t from N_theta!)
    for s in cprn.core.slots:
        s.W1.fill(0.0)
        s.b1.fill(0.0)
        s.W2.fill(0.0)
        s.b2.fill(0.0)

    for t in range(6):
        _, r2_after = mse_r2(cprn.predict(t, datasets[t][2], require_in_domain=True), datasets[t][3])
        assert abs(r2_after - initial_r2s[t]) < 1e-9, f"Forgetting detected on task {t}!"


def test_economic_controller_retains_non_consolidable_task() -> None:
    """
    Theorem 2 (INV-01.01) & NON_GOALS:
    When eps is impossibly tight or compression ratio < threshold, CPRN MUST
    refuse consolidation and retain the task inside PlasticCore.
    """
    _, datasets, _ = make_benchmark(n_tasks=2, input_dim=12, n_train=200, n_test=80, seed=9)
    # Ask for unrealistically huge 20x compression -> EconomicController must decline!
    cprn = CPRN(
        in_dim=12, hidden_dim_per_slot=12, n_slots=2, eps_cert=0.08,
        min_compression_ratio=20.0, enable_recycling=True, use_z3_verifier=False, seed=9,
    )
    rec = cprn.learn_task(0, datasets[0][0], datasets[0][1], epochs=160)
    assert rec.mode == "retained_neural"
    assert rec.free_slots_after == 1
    assert cprn.registry.count() == 0
    # Must still predict accurately via PlasticCore
    _, r2 = mse_r2(cprn.predict(0, datasets[0][2]), datasets[0][3])
    assert r2 >= 0.80


def test_compositional_learner_reuses_certified_programs_zero_steps() -> None:
    """
    INV-08: Learn two primitive tasks into K_t, then present a 3rd task that is
    a novel affine composition y_2 = 1.5*y_0 - 0.75*y_1 + 0.2.
    Assert CPRN composes it with 0 neural gradient steps, tiny byte footprint,
    and high generalization on held-out test inputs!
    """
    _, datasets, _ = make_benchmark(n_tasks=2, input_dim=12, n_train=320, n_test=160, seed=42)
    cprn = CPRN(
        in_dim=12, hidden_dim_per_slot=12, n_slots=2, eps_cert=0.10,
        enable_composition=True, enable_recycling=True, use_z3_verifier=False, seed=42,
    )
    for t in range(2):
        rec = cprn.learn_task(t, datasets[t][0], datasets[t][1], epochs=240)
        assert rec.mode == "consolidated_recycled"

    # Build novel composite task from ground-truth tasks 0 and 1 on fresh random x
    rng = np.random.default_rng(999)
    x_comp_tr = rng.uniform(-1.0, 1.0, size=(200, 12)).astype(np.float32)
    x_comp_te = rng.uniform(-1.0, 1.0, size=(200, 12)).astype(np.float32)
    y_comp_tr = 1.5 * cprn.predict(0, x_comp_tr) - 0.75 * cprn.predict(1, x_comp_tr) + 0.2
    y_comp_te = 1.5 * cprn.predict(0, x_comp_te) - 0.75 * cprn.predict(1, x_comp_te) + 0.2

    rec2 = cprn.learn_task(2, x_comp_tr, y_comp_tr, epochs=240)
    assert rec2.mode == "composed"
    assert rec2.train_steps == 0
    assert rec2.program_bytes <= 40
    _, r2_comp = mse_r2(cprn.predict(2, x_comp_te), y_comp_te)
    assert r2_comp >= 0.99
