"""INV-46b, cheap refutation: record sizes on development seeds 42-51 and the resulting storage ceiling of Cycle 2 vs a greedy relink rival."""
import os, sys
os.environ['OMP_NUM_THREADS'] = '1'
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from experiments.inv42_large_scale_cycle2_advantage.run_inv42_continual_waves_cycle2 import ContinualWaves2000Stream
from architecture.cprn_x_engine import CPRNXEngine


def one(s):
    st = ContinualWaves2000Stream(seed=s)
    ids = [t for t in range(st.n_total) if st.is_wave_onboarding[t] and st.specs[t][0] != 99][:60]
    e = CPRNXEngine(raw_dim=6, max_refs=3, max_hidden=8, n_plastic_slots=2, b_max=65536, enable_cycle2_reorg=True, max_total_eps=0.30, seed=s)
    for t in ids:
        x, y = st.sample(t, n_train=150)
        e.learn_task(t, x, y, epochs=140, eps_cert=0.07, is_base_hint=True)  # learned in isolation, as in a merge
    raw = [v.record_bytes() for v in e.library.values()]
    b0 = e.disk_bytes_exact()
    e.reorganize_retrospectively(max_total_eps=0.30)
    ref = [v.record_bytes() for v in e.library.values() if not v.uses_raw]
    return dict(seed=s, raw=raw, abs=[v.record_bytes() for v in e.abstractions.values()], refactored=ref, n=len(raw), b0=b0, b1=e.disk_bytes_exact(), fa=e.neg_false_accepts)


if __name__ == '__main__':
    with ProcessPoolExecutor(10) as ex:
        rows = list(ex.map(one, range(42, 52)))
    for r in rows:
        print(r['seed'], 'bytes', r['b0'], '->', r['b1'], 'abs', len(r['abs']), 'refactored', len(r['refactored']), 'of', r['n'], 'fa', r['fa'])
    m = lambda k: float(np.mean([b for r in rows for b in r[k]]))
    R, A, C = m('raw'), m('abs'), m('refactored')
    print(f'R={R:.1f} A={A:.1f} c2_skill={C:.1f}')
    table = []
    for n in (6, 12, 24, 48, 96, 300):
        rival = 2 * R + (n - 2) * 11.0   # greedy relink: keep 2 raw skills, rest linear (int8, 16-bit ids)
        same = 2 * A + n * 11.0          # Cycle 2 with the same skill record
        own = 2 * A + n * C              # Cycle 2 with its own record
        table.append(dict(N=n, ratio_same_record=rival / same, ratio_own_record=rival / own))
        print(f'N={n:4d} max gain vs relink: same record {100 * (rival / same - 1):+.1f}%  own record {100 * (rival / own - 1):+.1f}%')
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(R=R, A=A, C=C, table=table, rows=rows), indent=1))
