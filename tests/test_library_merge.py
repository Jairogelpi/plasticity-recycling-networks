import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from architecture import library_merge as LM
from architecture.cprn_x_engine import CPRNXEngine
from architecture.verifier.exact_rational_verifier import exact_verify_cprnx_file


class TestLibraryMerge(unittest.TestCase):
    def test_merge_relink_and_discover_stay_certified(self):
        rng = np.random.default_rng(3)
        x = rng.uniform(-1, 1, (180, 6)).astype(np.float32)
        g = np.column_stack([0.8 * np.maximum(0, x[:, 0] - 0.1) + 0.3 * x[:, 1], 0.7 * np.abs(x[:, 2]) - 0.3])
        agents = []
        for a in range(4):
            e = CPRNXEngine(raw_dim=6, max_refs=3, max_hidden=8, n_plastic_slots=2, b_max=2**31, enable_cycle2_reorg=False, max_total_eps=0.30, seed=1)
            for t in range(a, 12, 4):
                w = rng.uniform(0.4, 0.85, 2) * rng.choice([-1, 1], 2)
                e.learn_task(t, x, (g @ w).reshape(-1, 1).astype(np.float32), epochs=140, eps_cert=0.07)
            agents.append(e)
        for how in (LM.relink, LM.discover):
            m = LM.merge_libraries(agents)
            before, old = m.disk_bytes_exact(), {t: m.predict(t, x) for t in m.library}
            how(m)
            (self.assertLess if how is LM.discover else self.assertLessEqual)(m.disk_bytes_exact(), before)  # relink may certify nothing
            self.assertEqual(m.neg_false_accepts, 0)
            for t, y in old.items():
                self.assertLessEqual(float(np.max(np.abs(m.predict(t, x) - y))), 0.30)
            s = LM.select_within(m, m.core_bytes + m.disk_bytes_exact() - 40)   # must drop something, never dangle a reference
            self.assertLess(len(s.library), len(m.library))
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "m.cprnx"
                self.assertEqual(s.save_full_binary_state(p), s.disk_bytes_exact())
                self.assertLessEqual(s.total_accounted_bytes(), s.b_max)
                self.assertTrue(exact_verify_cprnx_file(p, max_total_eps=0.30)["all_exact_passed"])
        with self.assertRaises(ValueError):
            LM.merge_libraries([agents[0], agents[0]])

        # A rolled-back discovery must leave every certified bound untouched (seed 214 of INV-46b found stale ones)
        m = LM.merge_libraries(agents)
        raw = LM._raw_keys(m)
        link = next(n for n in m.library.values() if len(n.ref_ids) == 1 and not n.uses_raw)
        for t in raw:   # give every raw skill a dependent one
            m.library[100 + t] = replace(link, node_id=100 + t, ref_ids=(t,))
        m._rebuild_reverse_deps()
        real, calls = m._propagate_descendant_bounds_after_refactor, []

        def fail_after_updating(tid, eps):
            calls.append(tid)
            real(tid, eps)
            return not m._get_descendants(tid)

        m._propagate_descendant_bounds_after_refactor = fail_after_updating
        bounds = lambda: {t: (n.sound_output_bound, n.accumulated_cert_bound) for t, n in m.library.items()}
        old = bounds()
        attempt = m._try_discover_subspace_on_subset
        m._try_discover_subspace_on_subset = lambda *a: 0 if calls else attempt(*a)  # one rollback is enough
        LM._discover_pass(m, 0.90)
        self.assertFalse(m.abstractions)
        self.assertTrue(any(m._get_descendants(t) for t in calls))
        self.assertEqual(bounds(), old)


if __name__ == "__main__":
    unittest.main()
