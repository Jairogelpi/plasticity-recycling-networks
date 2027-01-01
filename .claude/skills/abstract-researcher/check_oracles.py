# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["sympy", "z3-solver"]
# ///
"""Cada verificador debe aceptar una verdad y rechazar una falsedad. PyTorch: uv run --with torch."""
import importlib.util
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def check_sympy():
    import sympy as s
    x = s.symbols("x", real=True)
    good = s.simplify(s.sin(x) ** 2 + s.cos(x) ** 2 - 1) == 0
    return good, s.simplify(s.sin(2 * x) - 2 * s.sin(x)) != 0


def check_z3():
    import z3
    a, b = z3.Reals("a b")

    def holds(claim):
        s = z3.Solver()
        s.add(z3.Not(claim))
        return s.check()

    return holds(a * a + b * b >= 2 * a * b) == z3.unsat, holds(a * a >= a) == z3.sat


def check_lean():
    lean = shutil.which("lean") or shutil.which("lean", path=str(Path.home() / ".elan/bin"))
    if not lean:
        return None
    # Sin versión global de Lean, elan usa la que fija el proyecto.
    root = Path(__file__).resolve().parents[3]
    pinned = next((p.parent for p in root.glob("**/lean-toolchain") if ".lake" not in p.parts), None)

    def axioms(proof):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "T.lean"
            f.write_text(f"theorem t (n : Nat) : {proof}\n#print axioms t\n", encoding="utf-8")
            r = subprocess.run([lean, str(f)], cwd=pinned, capture_output=True, text=True, encoding="utf-8")
        return r.returncode == 0 and "sorryAx" not in r.stdout

    return axioms("n + 0 = n := by simp"), not axioms("n + 1 = n := by omega") and not axioms("n + 1 = n := by sorry")


def check_torch():
    if not importlib.util.find_spec("torch"):
        return None
    import torch

    class Square(torch.autograd.Function):
        slope = 2

        @classmethod
        def forward(cls, ctx, x):
            ctx.save_for_backward(x)
            return x * x

        @classmethod
        def backward(cls, ctx, g):
            return cls.slope * ctx.saved_tensors[0] * g

    class Wrong(Square):
        slope = 3

    x = torch.tensor([0.5, -1.25], dtype=torch.float64, requires_grad=True)
    return (torch.autograd.gradcheck(Square.apply, x),
            not torch.autograd.gradcheck(Wrong.apply, x, raise_exception=False))


if __name__ == "__main__":
    bad = False
    for name, check in {"SymPy": check_sympy, "Z3": check_z3, "Lean": check_lean, "PyTorch": check_torch}.items():
        result = check()
        bad |= result is not None and not all(result)
        print(f"{name}:", "NO DISPONIBLE" if result is None else "OK" if all(result) else f"FALLA {result}")
    sys.exit(bad)
