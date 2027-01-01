"""Pruebas del arnés SOLO con datos sintéticos. No lee ningún panel real."""
import unittest

import numpy as np

import run71 as r


def fake(months=6, seed=1, residual=12):
    """Función suave de la celda más residuales ocultos comunes y ruido acotado."""
    rng = np.random.default_rng(seed)
    cells = rng.choice(r.CODES, 120, replace=False)
    month = np.repeat(np.arange(2 * months), 700)
    cell = rng.choice(cells, len(month))
    truth = np.rint(6000 + 900 * r.F[:, 0] - 700 * np.abs(r.F[:, 3]) + 300 * r.F[:, 2]).astype(int)
    hidden = rng.choice(cells, residual, replace=False)
    y = truth[cell] + rng.integers(-40, 41, len(month)) + 1200 * (np.isin(cell, hidden) & (month >= months))
    return r.split(month, cell, y), truth, hidden


class TestHarness(unittest.TestCase):
    def test_positive_control_bounds(self):
        d, truth, hidden = fake()
        pred, labels, s = r.with_library(d, truth, 100, 200)
        self.assertLessEqual(s["known"], 12)
        self.assertEqual(s["mistakes"], int((np.abs(pred - d["y"]) > 200)[~d["ask"]].sum()))
        self.assertEqual(labels[0], 0)
        self.assertLessEqual(sum(labels), 6 * 12)
        self.assertEqual(s["blocked"], 0)

    def test_cap_is_never_exceeded(self):
        d, truth, _ = fake(residual=100)
        cap, r.CAP = r.CAP, 1500
        try:
            _, _, s = r.with_library(d, truth, 100, 200)
        finally:
            r.CAP = cap
        self.assertGreater(s["blocked"], 0)
        self.assertLessEqual(s["bytes"], 1500)

    def test_features_and_codes(self):
        c = r.code(13, 1, -7.4, 1)
        self.assertEqual((c % 24, c // 24 % 2, c // 48 % 2, c // 96 - 10), (13, 1, 1, -2))
        self.assertLessEqual(np.abs(r.F).max(), 1)

    def test_means_shrinkage(self):
        m = r.Means(0, [5, 5, 53], [10, 20, 90])
        self.assertEqual((m.at(5), m.at(53), m.at(101), m.at(6)), (15, 90, 40, 40))

    def test_full_evaluation_no_leak_and_kill_switch(self):
        d, _, _ = fake()
        out, tables, preds, trace = r.evaluate(d, 0, taus=(200,))
        arms = out["200"]["arms"]
        self.assertEqual(set(arms), {k + "+lib" for k in "NRDXMKPZ"} | {"F", "G", "O", "U"})
        self.assertTrue(arms["N+lib"]["certified"] and arms["N+lib"]["verified"] and arms["N+lib"]["reload_ok"])
        self.assertEqual(arms["N+lib"]["false_accepts"], 0)
        self.assertGreater(arms["N+lib"]["base_r2"], 0.3)
        self.assertLess(arms["Z+lib"]["base_r2"], 0.05)
        late = d["month"] >= 9
        other = r.evaluate({**d, "y": np.where(late, d["y"] + 1500, d["y"])}, 0, taus=(200,))[2]
        for a in preds:
            np.testing.assert_array_equal(preds[a][~late], other[a][~late], err_msg=a)
            self.assertFalse(np.array_equal(preds[a], other[a]) and a in ("G", "O", "U"))
        print({a: (sum(v["fails"]), sum(v["labels"]), v["bytes"], round(v["cpu"], 2)) for a, v in arms.items()})


if __name__ == "__main__":
    unittest.main()
