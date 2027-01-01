"""Compact record for linear skills over ANY refs: exact byte accounting, cold reload, both verifiers, tampering."""
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from architecture.cprn_x_engine import CPRNXEngine
from architecture.verifier.cprn_x_verifier import indep_verify_cprnx_file
from architecture.verifier.exact_rational_verifier import exact_verify_cprnx_file

EPS = 0.30


class TestCompactRefLinearRecord(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rng = np.random.default_rng(3)
        cls.x = rng.uniform(-1, 1, (160, 6)).astype(np.float32)
        g = np.column_stack([0.78 * np.maximum(0, cls.x[:, 0] - 0.1) + 0.35 * cls.x[:, 1], 0.72 * np.abs(cls.x[:, 2]) - 0.32 * cls.x[:, 3] - 0.35])
        cls.eng = CPRNXEngine(raw_dim=6, max_refs=3, max_hidden=8, b_max=32768, enable_cycle2_reorg=False, max_total_eps=EPS, seed=3)
        # Descending ids: every ref is stored AFTER the skill that uses it
        for i in range(24):
            y = (g @ (rng.uniform(0.4, 0.85, 2) * rng.choice([-1, 1], 2))).reshape(-1, 1).astype(np.float32)
            cls.eng.learn_task(100 - i, cls.x, y, epochs=140, eps_cert=0.08, is_base_hint=i < 4)
        cls.compact = [e for e in cls.eng.library.values() if e.is_compact_ref_linear() and not e.is_compact_abs_linear()]
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.tmp.name) / "a.cprnx"
        cls.size = cls.eng.save_full_binary_state(cls.path)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_accounting_reload_and_verifiers(self) -> None:
        self.assertGreater(len(self.compact), 5)
        self.assertTrue(any(r > e.node_id for e in self.compact for r in e.ref_ids))
        self.assertEqual(self.size, self.eng.disk_bytes_exact())
        back = CPRNXEngine.load_full_binary_state(self.path)
        self.assertEqual(back.disk_bytes_exact(), self.size)
        for tid, e in self.eng.library.items():
            b = back.library[tid]
            self.assertEqual((e.body, e.ref_ids, e.depth, e.sound_output_bound, e.direct_cert_bound, e.accumulated_cert_bound),
                             (b.body, b.ref_ids, b.depth, b.sound_output_bound, b.direct_cert_bound, b.accumulated_cert_bound))
            np.testing.assert_array_equal(self.eng.predict(tid, self.x), back.predict(tid, self.x))
        self.assertTrue(indep_verify_cprnx_file(self.path, EPS)["all_passed"])
        self.assertTrue(exact_verify_cprnx_file(self.path, EPS)["all_exact_passed"])

    def _tampered(self, field_offset: int, new: bytes) -> Path:
        e = self.compact[0]
        k = len(e.ref_ids)
        raw = bytearray(self.path.read_bytes())
        at = raw.index(struct.pack("<HB", e.node_id, 0xA0 | (k << 2) | 1))
        raw[at + field_offset : at + field_offset + len(new)] = new
        p = self.path.with_name("bad.cprnx")
        p.write_bytes(raw)
        return p

    def test_excess_error_is_rejected(self) -> None:
        bad = self._tampered(3, b"\xff")  # direct bound 255/512 > EPS
        self.assertFalse(indep_verify_cprnx_file(bad, EPS)["all_passed"])
        self.assertFalse(exact_verify_cprnx_file(bad, EPS)["all_exact_passed"])

    def test_cycle_is_rejected(self) -> None:
        bad = self._tampered(4, struct.pack("<H", self.compact[0].node_id))  # self-reference
        self.assertFalse(indep_verify_cprnx_file(bad, EPS)["all_passed"])
        with self.assertRaises((KeyError, ValueError)):
            exact_verify_cprnx_file(bad, EPS)
        with self.assertRaises(ValueError):
            CPRNXEngine.load_full_binary_state(bad)


if __name__ == "__main__":
    unittest.main()
