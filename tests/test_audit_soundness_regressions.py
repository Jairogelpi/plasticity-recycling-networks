"""Adversarial regression tests reproducing the exact two soundness counterexamples
found in external code review (2026-12-30):
1. Single-neuron tanh-GELU minimum location bug (z* = -0.752461422 vs old -0.7518)
   in `deep_crown_verifier.py` (both coupled differential and decomposed pathways).
2. CompositionalLearner accepting a function with high average R^2 (96%) but a large
   local exception (error 0.8935 >> eps 0.08) in `composer.py`.
"""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from architecture.verifier.deep_crown_verifier import (
    _act_ibp,
    _gelu_np,
    crown_bounds_mlp,
    verify_siamese_deep_equivalence,
)
from architecture.compiler.compiler import SymbolicProgram, SparseReluTerm
from architecture.compositional_learner.composer import CompositionalLearner
from architecture.interface_learner.interface import MechanismInterface
from architecture.knowledge_registry.registry import KnowledgeRegistry
from architecture.verifier.formal_verifier import VerificationCertificate


def test_gelu_ibp_exact_tanh_minimum_soundness_regression():
    """
    Reproduces the exact 1-neuron tanh-GELU minimum bracket around z* = -0.752461422
    where old code checked -0.7518 and missed the true minimum!
    """
    z_star = -0.7524614220710162
    g_star = float(_gelu_np(np.array([z_star]))[0])

    # Bracket strictly containing z_star with p_hi < -0.7518 (old code failed here!)
    p_lo = np.array([-0.7600], dtype=np.float64)
    p_hi = np.array([-0.7519], dtype=np.float64)
    lo, hi = _act_ibp(p_lo, p_hi, "gelu")
    assert float(lo[0]) <= g_star, f"Unsound GELU IBP lower bound: {lo[0]} > {g_star}"

    # 1-neuron network comparing full vs pruned (0-neuron) with bias calibrated near boundary
    W1 = np.array([[1.0]], dtype=np.float64)
    b1 = np.array([0.0], dtype=np.float64)
    W2 = np.array([[2.0]], dtype=np.float64)
    b2 = np.array([0.0], dtype=np.float64)
    net = [(W1, b1, "gelu"), (W2, b2, "linear")]

    # Pruned replacement: zeroed neuron with constant output offset creating exact error > eps
    prog_same_shape = [
        (np.array([[1.0]], dtype=np.float64), np.array([0.0], dtype=np.float64), "gelu"),
        (np.array([[0.0]], dtype=np.float64), np.array([0.0], dtype=np.float64), "linear"),
    ]
    true_max_err = abs(2.0 * g_star)  # ~0.34008150114
    tight_eps = true_max_err - 1e-7

    # 1) Coupled differential pathway MUST REJECT (delta_upper >= true_max_err > tight_eps)
    cert_diff = verify_siamese_deep_equivalence(net, prog_same_shape, p_lo, p_hi, eps_target=tight_eps)
    assert cert_diff.delta_upper_certified >= true_max_err, (
        f"Unsound coupled diff bound {cert_diff.delta_upper_certified} < true {true_max_err}"
    )
    assert cert_diff.status == "REJECTED"

    # 2) Decomposed differential pathway (pruned 1 -> 0) MUST ALSO REJECT!
    prog_pruned = [
        (np.zeros((0, 1), dtype=np.float64), np.zeros((0,), dtype=np.float64), "gelu"),
        (np.zeros((1, 0), dtype=np.float64), np.array([0.0], dtype=np.float64), "linear"),
    ]
    cert_decomp = verify_siamese_deep_equivalence(
        net, prog_pruned, p_lo, p_hi, eps_target=tight_eps, matched_hidden_indices=np.array([], dtype=int)
    )
    assert cert_decomp.delta_upper_certified >= true_max_err, (
        f"Unsound decomposed bound {cert_decomp.delta_upper_certified} < true {true_max_err}"
    )
    assert cert_decomp.status == "REJECTED"


def test_compositional_learner_rejects_high_r2_task_with_large_exception():
    """
    Reproduces the exact CompositionalLearner counterexample: a function with ~96% R^2
    overall but a single local exception whose error is ~0.90 >> eps=0.08 MUST BE REJECTED!
    """
    reg = KnowledgeRegistry()
    iface = MechanismInterface(
        input_dim=2, active_input_indices=(0,), output_dim=1, domain_low=-1.0, domain_high=1.0, is_stateful=False
    )
    # Base certified program: p_0(x) = relu(x_0) with tight certificate 0.001
    p0 = SymbolicProgram(
        program_id="prog_task_0",
        task_id=0,
        interface=iface,
        terms=(SparseReluTerm(input_indices=(0,), input_weights=(1.0,), bias=0.0, out_weight=1.0),),
        out_bias=0.0,
    )
    cert0 = VerificationCertificate(
        status="ACCEPTED",
        method="z3_smt_decomposed_exact",
        eps_target=0.05,
        certified_upper_bound=0.001,
        non_interference_verified=True,
        counterexample_x=None,
        counterexample_error=None,
        elapsed_seconds=0.01,
        reason="base",
    )
    reg.register(p0, cert0)

    # Construct target matching p_0(x) on 99 points (R^2 > 96%), but with ONE big exception (+0.90)!
    rng = np.random.default_rng(7)
    x = rng.uniform(0.0, 2.0, size=(100, 2)).astype(np.float32)
    y = x[:, 0:1].copy()
    y[0, 0] += 0.90  # Local exception: error ~ 0.90 >> eps = 0.08 while R^2 stays > 0.96!

    composer = CompositionalLearner(max_callees=3, r2_threshold=0.95, max_residual_eps=0.08)
    result = composer.try_compose(task_id=1, x_train=x, y_train=y, registry=reg, eps_target=0.08)
    assert result is None, "CompositionalLearner falsely accepted a task with a 0.90 exception (> eps=0.08)!"


def test_compositional_learner_forbids_universal_cert_on_narrow_bump_between_samples():
    """
    Reproduces the exact 2nd external audit counterexample (2026-12-30):
    A target function with a narrow bump of height 1.00 strictly BETWEEN training samples
    (R^2_train = 100%, sample error = 0.00, true error between samples = 1.00 >> eps = 0.35):
    1. Finite-sample `try_compose` MUST NEVER return `status="ACCEPTED"` (`EMPIRICAL_ONLY`
       with `certified_upper_bound=None`, and `None` when `require_formal_continuous_proof=True`).
    2. Continuous Z3 verification (`verify_composition_against_neural_z3`) on the exact ReLU
       neural network implementing that narrow bump MUST return `REJECTED` and automatically
       discover the hidden counterexample `x* ~= 0.55` with error >= 0.95!
    """
    from architecture.compositional_learner.composer import verify_composition_against_neural_z3
    from architecture.plastic_core.core import PlasticCore

    reg = KnowledgeRegistry()
    iface = MechanismInterface(
        input_dim=1, active_input_indices=(0,), output_dim=1, domain_low=0.0, domain_high=1.0, is_stateful=False
    )
    p0 = SymbolicProgram(
        program_id="prog_task_0",
        task_id=0,
        interface=iface,
        terms=(SparseReluTerm(input_indices=(0,), input_weights=(1.0,), bias=0.0, out_weight=1.0),),
        out_bias=0.0,
    )
    cert0 = VerificationCertificate(
        status="ACCEPTED",
        method="z3_smt_decomposed_exact",
        eps_target=0.05,
        certified_upper_bound=0.001,
        non_interference_verified=True,
        counterexample_x=None,
        counterexample_error=None,
        elapsed_seconds=0.01,
        reason="base",
    )
    reg.register(p0, cert0)

    # Training grid spaced by 0.2: bump sits strictly inside (0.50, 0.60), invisible to samples!
    x_grid = np.array([[0.0], [0.2], [0.4], [0.6], [0.8], [1.0]], dtype=np.float32)
    y_grid = x_grid.copy()  # R^2_train = 1.0000, max sample error = 0.0000!

    composer = CompositionalLearner(max_callees=2, r2_threshold=0.95, max_residual_eps=0.35)
    # 1) Strict continuous proof mode without neural model MUST refuse!
    assert composer.try_compose(1, x_grid, y_grid, reg, 0.0, 1.0, eps_target=0.35, require_formal_continuous_proof=True) is None

    # 2) Sample-only mode MUST explicitly tag EMPIRICAL_ONLY (NEVER "ACCEPTED"!)
    res = composer.try_compose(1, x_grid, y_grid, reg, 0.0, 1.0, eps_target=0.35)
    assert res is not None
    comp_prog, emp_cert = res
    assert emp_cert.status == "EMPIRICAL_ONLY"
    assert emp_cert.certified_upper_bound is None

    # 3) Construct exact ReLU PlasticSlot with narrow bump of height 1.0 at x=0.55:
    #    f(x) = x + 20*ReLU(x - 0.50) - 40*ReLU(x - 0.55) + 20*ReLU(x - 0.60)
    #    Matches y_grid EXACTLY on all 6 samples, yet has error 1.00 at x=0.55!
    slot = PlasticCore(in_dim=1, hidden_dim_per_slot=4, n_slots=1, seed=0).slots[0]
    slot.W1[:] = np.array([[1.0, 1.0, 1.0, 1.0]], dtype=np.float32)
    slot.b1[:] = np.array([[0.0, -0.50, -0.55, -0.60]], dtype=np.float32)
    slot.W2[:] = np.array([[1.0], [20.0], [-40.0], [20.0]], dtype=np.float32)
    slot.b2[:] = np.array([[0.0]], dtype=np.float32)
    assert float(np.max(np.abs(slot.predict(x_grid) - y_grid))) < 1e-6  # Invisible on samples!

    # Z3 continuous verification MUST catch the bump and REJECT!
    z3_cert = verify_composition_against_neural_z3(slot, comp_prog, reg, eps_target=0.35)
    assert z3_cert.status == "REJECTED", f"Z3 missed narrow bump between samples: {z3_cert}"
    assert z3_cert.counterexample_x is not None
    assert 0.50 < z3_cert.counterexample_x[0] < 0.60
    assert z3_cert.counterexample_error is not None and z3_cert.counterexample_error > 0.35
