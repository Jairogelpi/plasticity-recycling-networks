"""INV-46b diagnosis on development seeds: where the merged bytes are, why rewrites are rejected, and an optimistic ceiling."""
import os, sys
os.environ['OMP_NUM_THREADS'] = '1'
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import collections, json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from architecture import library_merge as LM
from experiments.inv46b_library_merge import run_inv46b as R


def one(seed):
    st = R.MergeStream(seed, 60, 12)
    ag = R.learn_agents(st, seed)
    e = LM.merge_libraries(ag)
    kind = collections.Counter(); by = collections.Counter()
    for n in e.library.values():
        k = 'raw' if n.uses_raw and not n.ref_ids else 'residual' if n.uses_raw else 'linear' if len(n.body) == 5 + 2 * len(n.ref_ids) else 'nonlinear_refs'
        kind[k] += 1; by[k] += n.record_bytes()
    why = collections.Counter(); real = LM.indep_verify_refactoring_equivalence
    def spy(*a, **k):
        r = real(*a, **k)
        if r.status != 'ACCEPTED':
            why['true_counterexample' if r.counterexample_x is not None else 'bound_too_loose'] += 1
        return r
    LM.indep_verify_refactoring_equivalence = spy
    LM.relink(e)
    # Optimistic ceiling for ANY reorganisation of raw skills: every raw skill becomes a free 9 B record, abstractions cost nothing
    e2 = LM.merge_libraries(ag)
    raw = LM._raw_keys(e2)
    b = e2.disk_bytes_exact()
    solved = R.certified_arm(st, ag, 'relink', 0.0)['solved']
    full = b - by['raw'] + 9 * kind['raw']
    fit = e2.core_bytes + full <= R.BUDGET
    ceil = st.n_total if fit else int((R.BUDGET - e2.core_bytes) / (full / st.n_total))
    return dict(seed=seed, kind=dict(kind), bytes=dict(by), why=dict(why), relink=solved, linear_mean=round(by['linear'] / max(kind['linear'], 1), 1), max_recoverable=by['raw'] - 9 * kind['raw'], uniform_ceiling=ceil)


if __name__ == '__main__':
    with ProcessPoolExecutor(6) as ex:
        out = list(ex.map(one, range(42, 48)))
    for r in out:
        print(r, flush=True)
    Path(__file__).with_suffix('.json').write_text(json.dumps(out, indent=1))
