"""OnlineResidualLibrary frente al binario de Lean y sobre una habilidad real del motor CPRN-X."""
import ast
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from architecture.cprn_x_engine import CPRNXEngine
from architecture.library.online_library import OnlineResidualLibrary, engine_base

LEAN = Path(__file__).resolve().parents[1] / "theory" / "lean"
LAKE = shutil.which("lake") or shutil.which("lake", path=str(Path.home() / ".elan" / "bin"))


def run(case, cls=OnlineResidualLibrary):
    noise, base, tasks = case
    lib = cls(base.__getitem__, noise)
    for ask, uses in tasks:
        lib.start(ask.__getitem__)
        for i, value in uses:
            lib.predict(i)
            lib.observe(i, value)
        lib.commit()
    return lib


def summary(lib):
    return [lib.known, lib.rows, lib.labels, lib.mistakes]


def random_case(rng):
    n = int(rng.integers(1, 9))
    ints = lambda k: [int(v) for v in rng.integers(-6, 7, k)]
    tasks = [(ints(n), [(int(rng.integers(n)), int(rng.integers(-6, 7))) for _ in range(rng.integers(0, 12))])
             for _ in range(rng.integers(0, 6))]
    return int(rng.integers(0, 4)), ints(n), tasks


def encode(case):
    noise, base, tasks = case
    out = [noise, len(base), *base, len(tasks)]
    for ask, uses in tasks:
        out += [*ask, len(uses), *(v for use in uses for v in use)]
    return " ".join(map(str, out))


class OffByOne(OnlineResidualLibrary):
    """Mutante: trata como fallo una desviación igual a la tolerancia."""

    def observe(self, i, value):
        self.noise -= 1
        try:
            return super().observe(i, value)
        finally:
            self.noise += 1


class TestAgainstLean(unittest.TestCase):
    @unittest.skipUnless(LAKE, "requiere Lean")
    def test_same_result_as_verified_definition(self):
        rng = np.random.default_rng(70)
        cases = [random_case(rng) for _ in range(5000)]
        env = {**os.environ, "PATH": str(Path(LAKE).parent) + os.pathsep + os.environ["PATH"]}
        subprocess.run([LAKE, "build", "cprncheck"], cwd=LEAN, env=env, check=True, capture_output=True)
        res = subprocess.run([LAKE, "exe", "cprncheck", "online"], cwd=LEAN, env=env, check=True,
                             input="\n".join(map(encode, cases)), capture_output=True, text=True)
        lean = [ast.literal_eval(line) for line in res.stdout.splitlines()]
        self.assertEqual(len(lean), len(cases))
        self.assertEqual([summary(run(c)) for c in cases], lean)
        self.assertNotEqual([summary(run(c, OffByOne)) for c in cases], lean)


class TestArchive(unittest.TestCase):
    def test_round_trip_and_corruption(self):
        case = (1, [0] * 6, [([0] * 6, [(2, 9), (4, 1)]), ([0, 0, 8, 0, 0, 0], [(5, -7)])])
        lib = run(case)
        raw = lib.to_bytes()
        back = OnlineResidualLibrary.from_bytes(raw, case[1].__getitem__)
        self.assertEqual(summary(back), summary(lib))
        self.assertEqual([back.read(0, i) for i in range(6)], [0, 0, 9, 0, 0, 0])
        self.assertEqual([back.read(1, i) for i in range(6)], [0, 0, 8, 0, 0, -7])
        for bad in (raw[:-1], raw + b"\0", b"XXXX" + raw[4:]):
            with self.assertRaises(ValueError):
                OnlineResidualLibrary.from_bytes(bad, case[1].__getitem__)

    def test_rejects_non_integers(self):
        lib = OnlineResidualLibrary(lambda i: 0, 0)
        lib.start(lambda i: 0)
        with self.assertRaises(TypeError):
            lib.observe(0, float("nan"))


SCALE, NOISE, FIT, DAYS = 1000, 20, 150, 12


def skill(x):
    return 0.7 * np.abs(x[:, 0]) - 0.5 * np.maximum(0, x[:, 1] - 0.1) + 0.3 * x[:, 2] - 0.2


def deploy(epochs, path):
    """Entrena, certifica, guarda y recarga la base; después pasa 12 tareas con 12 entradas alteradas."""
    rng = np.random.default_rng(5)
    x = rng.uniform(-1, 1, (400, 4)).astype(np.float32)
    keys = rng.uniform(-1, 1, (300, 4)).astype(np.float32)
    eng = CPRNXEngine(raw_dim=4, max_refs=2, b_max=16384, enable_cycle2_reorg=False,
                      enable_neural_training=epochs > 0, seed=5)
    eng.learn_task(0, x, skill(x).reshape(-1, 1).astype(np.float32), epochs=epochs, is_base_hint=True)
    if 0 not in eng.library:
        return None
    eng.save_full_binary_state(path)
    base = engine_base(CPRNXEngine.load_full_binary_state(path), 0, keys, SCALE)
    clean = np.rint(skill(keys) * SCALE).astype(int)
    hidden = rng.choice(len(keys), 12, replace=False)
    lib, truths, wrong = OnlineResidualLibrary(base, NOISE + FIT), [], {int(i) for i in hidden}
    wrong |= {i for i in range(len(keys)) if abs(int(clean[i]) - base(i)) > FIT}
    for _ in range(DAYS):
        truth = clean.copy()
        truth[hidden] += rng.integers(600, 1500, 12)
        noisy = lambda i: int(truth[i] + rng.integers(-NOISE, NOISE + 1))
        lib.start(noisy)
        for i in rng.permutation(len(keys)):
            lib.observe(int(i), noisy(i))
        lib.commit()
        truths.append(truth)
    worst = max(abs(lib.read(d, i) - int(t[i])) for d, t in enumerate(truths) for i in range(len(keys)))
    return lib, len(wrong), worst


class TestOnEngineSkill(unittest.TestCase):
    def test_bounds_hold_and_need_the_trained_base(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib, hard, worst = deploy(200, Path(tmp) / "a.cprnx")
            untrained = deploy(0, Path(tmp) / "b.cprnx")
        print(f"\nentrenada: |S|={hard} fallos={lib.mistakes} etiquetas={lib.labels} error={worst} "
              f"bytes={len(lib.to_bytes())}; cero pasos: "
              + ("base rechazada" if untrained is None else f"|S|={untrained[1]} fallos={untrained[0].mistakes}"))
        self.assertLessEqual(lib.mistakes, hard)
        self.assertLessEqual(lib.labels, DAYS * hard)
        self.assertLessEqual(worst, 2 * NOISE + 3 * FIT)
        if untrained is not None:
            self.assertGreater(untrained[0].mistakes, 5 * lib.mistakes)


if __name__ == "__main__":
    unittest.main()
