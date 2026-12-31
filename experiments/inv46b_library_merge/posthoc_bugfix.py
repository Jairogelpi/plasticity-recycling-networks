"""EXPLORATORY, after the confirmatory run: INV-46b repeated with the rollback fix (stale descendant bounds). Does not replace inv46b_results.json."""
import os, sys
os.environ['OMP_NUM_THREADS'] = '1'
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from experiments.inv46b_library_merge import run_inv46b as R

if __name__ == '__main__':
    out = {}
    groups = dict(development=[*range(42, 52), *range(101, 111)], confirmatory_seeds_posthoc=list(range(200, 220)))
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        for name, seeds in groups.items():
            for f, n in ((60, 12), (20, 48)):
                rs = list(ex.map(R.one, [(s, f, n, True, False) for s in seeds]))
                g = [100.0 * (r['cycle2']['solved'] / max(r['relink']['solved'], r['concat']['solved']) - 1.0) for r in rs]
                out[f'{name}_N{n}'] = dict(gain_pct=R.ci(g), seeds_with_gain=int(np.sum(np.array(g) > 0)), saved=float(np.mean([r['cycle2']['saved'] for r in rs])),
                                           drift=float(np.mean([r['cycle2']['drift'] for r in rs])), all_exact=all(r[a]['exact'] for r in rs for a in ('concat', 'relink', 'cycle2')),
                                           false_accepts=sum(r['cycle2']['fa'] for r in rs))
    print(json.dumps(out, indent=1))
    Path(__file__).with_suffix('.json').write_text(json.dumps(out, indent=1))
