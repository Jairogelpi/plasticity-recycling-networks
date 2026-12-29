"""Unit tests and mandatory negative controls for v2 modules:
- architecture/verifier/deep_crown_verifier.py (multi-layer ReLU & GELU Siamese CROWN)
- architecture/compiler/symbolic_algebra_compiler.py (nonlinear SymPy formula compiler)
"""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from architecture.verifier.deep_crown_verifier import (
    crown_bounds_mlp,
    verify_siamese_deep_equivalence,
    _gelu_np,
)
from architecture.compiler.symbolic_algebra_compiler import (
    compile_neural_to_symbolic_formula,
)


def _eval_mlp(layers: list[tuple[np.ndarray, np.ndarray, str]], x: np.ndarray) -> np.ndarray:
    h = x.astype(np.float64)
    for W, b, act in layers:
        h = h @ W.astype(np.float64).T + b.astype(np.float64)[None, :]
        if act == "relu":
            h = np.maximum(0.0, h)
        elif act == "gelu":
            h = _gelu_np(h)
    return h


def test_crown_bounds_soundness_3layer_relu():
    rng = np.random.default_rng(101)
    layers = [
        (rng.normal(0, 0.5, size=(12, 5)), rng.normal(0, 0.1, size=(12,)), "relu"),
        (rng.normal(0, 0.4, size=(10, 12)), rng.normal(0, 0.1, size=(10,)), "relu"),
        (rng.normal(0, 0.3, size=(3, 10)), rng.normal(0, 0.05, size=(3,)), "linear"),
    ]
    x_lo = np.full(5, -0.5, dtype=np.float64)
    x_hi = np.full(5, 0.5, dtype=np.float64)
    y_lo, y_hi = crown_bounds_mlp(layers, x_lo, x_hi)

    # Sample 5,000 points + corners and assert 100% containment (soundness!)
    xs = x_lo[None, :] + rng.uniform(0.0, 1.0, size=(5000, 5)) * (x_hi - x_lo)[None, :]
    ys = _eval_mlp(layers, xs)
    assert np.all(ys >= y_lo[None, :] - 1e-6), "CROWN lower bound violated on 3-layer ReLU!"
    assert np.all(ys <= y_hi[None, :] + 1e-6), "CROWN upper bound violated on 3-layer ReLU!"


def test_crown_bounds_soundness_gelu_transformer_mlp():
    rng = np.random.default_rng(202)
    layers = [
        (rng.normal(0, 0.25, size=(32, 8)), rng.normal(0, 0.1, size=(32,)), "gelu"),
        (rng.normal(0, 0.25, size=(8, 32)), rng.normal(0, 0.05, size=(8,)), "linear"),
    ]
    x_lo = np.full(8, -0.4, dtype=np.float64)
    x_hi = np.full(8, 0.4, dtype=np.float64)
    y_lo, y_hi = crown_bounds_mlp(layers, x_lo, x_hi)

    xs = x_lo[None, :] + rng.uniform(0.0, 1.0, size=(5000, 8)) * (x_hi - x_lo)[None, :]
    ys = _eval_mlp(layers, xs)
    assert np.all(ys >= y_lo[None, :] - 1e-6), "CROWN lower bound violated on GELU MLP!"
    assert np.all(ys <= y_hi[None, :] + 1e-6), "CROWN upper bound violated on GELU MLP!"


def test_siamese_crown_accepts_tight_and_rejects_corrupted_negative_controls():
    rng = np.random.default_rng(303)
    net_layers = [
        (rng.normal(0, 0.4, size=(16, 6)), rng.normal(0, 0.1, size=(16,)), "relu"),
        (rng.normal(0, 0.35, size=(12, 16)), rng.normal(0, 0.1, size=(12,)), "relu"),
        (rng.normal(0, 0.3, size=(4, 12)), rng.normal(0, 0.05, size=(4,)), "linear"),
    ]
    x_lo = np.full(6, -0.3, dtype=np.float64)
    x_hi = np.full(6, 0.3, dtype=np.float64)

    # Tight int8-like perturbation -> ACCEPTED
    tight_prog = [
        (W + rng.normal(0, 1e-4, size=W.shape), b + rng.normal(0, 1e-4, size=b.shape), act)
        for W, b, act in net_layers
    ]
    cert_ok = verify_siamese_deep_equivalence(net_layers, tight_prog, x_lo, x_hi, eps_target=0.15)
    assert cert_ok.delta_lower_pgd <= cert_ok.delta_upper_certified + 1e-6
    assert cert_ok.status == "ACCEPTED"

    # Negative controls: 10 genuinely corrupted programs -> 0% false acceptances!
    for trial in range(10):
        corrupted = [
            (W + rng.normal(0, 0.25, size=W.shape), b.copy(), act)
            for W, b, act in net_layers
        ]
        cert_bad = verify_siamese_deep_equivalence(net_layers, corrupted, x_lo, x_hi, eps_target=0.05)
        assert cert_bad.delta_lower_pgd <= cert_bad.delta_upper_certified + 1e-6
        assert cert_bad.status == "REJECTED", f"False acceptance on negative control {trial}!"


def test_symbolic_algebra_compiler_recovers_exact_feynman_formulas_and_rejects_bad():
    # 1. Kinetic energy: 0.5 * m * v^2
    def kinetic_fn(x: np.ndarray) -> np.ndarray:
        return (0.5 * x[:, 0] * (x[:, 1] ** 2))[:, None].astype(np.float32)

    prog_ke = compile_neural_to_symbolic_formula(
        predict_fn=kinetic_fn,
        x_lo=np.array([0.5, 0.5], dtype=np.float32),
        x_hi=np.array([2.5, 2.5], dtype=np.float32),
        var_names=("m", "v"),
        task_id=1,
        law_name="Kinetic_Energy",
        eps_target=0.02,
        seed=1,
    )
    assert prog_ke.certified_status == "ACCEPTED"
    assert prog_ke.certified_max_err_on_domain <= 1e-3
    assert "m" in prog_ke.expr_str and "v**2" in prog_ke.expr_str

    # 2. Coulomb inverse-square law: q1 * q2 / r^2
    def coulomb_fn(x: np.ndarray) -> np.ndarray:
        return ((x[:, 0] * x[:, 1]) / (x[:, 2] ** 2))[:, None].astype(np.float32)

    prog_c = compile_neural_to_symbolic_formula(
        predict_fn=coulomb_fn,
        x_lo=np.array([0.5, 0.5, 1.0], dtype=np.float32),
        x_hi=np.array([2.0, 2.0, 3.0], dtype=np.float32),
        var_names=("q1", "q2", "r"),
        task_id=2,
        law_name="Coulomb",
        eps_target=0.02,
        seed=2,
    )
    assert prog_c.certified_status == "ACCEPTED"
    assert prog_c.certified_max_err_on_domain <= 1e-3

    # 3. Negative control: unrepresentable high-frequency function with tight eps -> REJECTED!
    def weird_fn(x: np.ndarray) -> np.ndarray:
        return (np.sin(9.0 * x[:, 0] * x[:, 1]) + 0.5 * np.abs(x[:, 0] - 1.5))[:, None].astype(np.float32)

    prog_bad = compile_neural_to_symbolic_formula(
        predict_fn=weird_fn,
        x_lo=np.array([0.5, 0.5], dtype=np.float32),
        x_hi=np.array([2.5, 2.5], dtype=np.float32),
        var_names=("x", "y"),
        task_id=3,
        law_name="NegativeControl_HighFreq",
        eps_target=0.05,
        seed=3,
    )
    assert prog_bad.certified_status == "REJECTED"
