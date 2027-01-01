import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from architecture.cprn_x_engine import CPRNXEngine
from architecture.verifier.exact_direct_certifier import (
    independently_verify_proof_bundle_from_disk as verify,
    save_verifiable_proof_bundle as save,
    witness_digest,
)


class TestProofBundleCoverage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(5)
        x = rng.uniform(-1, 1, (180, 6)).astype(np.float32)
        g = np.column_stack([0.8 * np.maximum(0, x[:, 0] - 0.1) + 0.3 * x[:, 1], 0.7 * np.abs(x[:, 2]) - 0.3])
        cls.e = CPRNXEngine(raw_dim=6, max_refs=3, max_hidden=8, n_plastic_slots=2, b_max=2**20, enable_cycle2_reorg=False, max_total_eps=0.30, seed=5)
        cls.e.witnesses = {}
        for t in range(8):
            w = rng.uniform(0.4, 0.85, 2) * rng.choice([-1, 1], 2)
            cls.e.learn_task(t, x, (g @ w).reshape(-1, 1).astype(np.float32), epochs=140, eps_cert=0.07)

    def check(self, engine, wit, trusted):
        with tempfile.TemporaryDirectory() as td:
            f, p = Path(td) / "a.cprnx", Path(td) / "a.cprnx_proof"
            engine.save_full_binary_state(f)
            save(p, f.read_bytes(), wit)
            return verify(p, trusted, max_total_eps=0.30)

    def test_real_engine_library_and_attacks(self):
        wit = self.e.witnesses
        trusted = witness_digest(wit)
        self.assertTrue(any(n.ref_ids for n in self.e.library.values()))
        ok = self.check(self.e, wit, trusted)
        self.assertTrue(ok["full_chain_verified_from_disk"], ok)
        for t in wit:
            fewer = {k: v for k, v in wit.items() if k != t}
            # Even if the attacker also controls the reference hash, a missing witness must reject
            self.assertFalse(self.check(self.e, fewer, witness_digest(fewer))["full_chain_verified_from_disk"])
            swapped = dict(wit)
            swapped[t] = dict(wit[t], b2=wit[t]["b2"] + 1e-4)   # tiny change: only the external hash can notice it
            self.assertFalse(self.check(self.e, swapped, trusted)["full_chain_verified_from_disk"])
        self.assertFalse(self.check(self.e, {}, witness_digest({}))["full_chain_verified_from_disk"])


if __name__ == "__main__":
    unittest.main()
