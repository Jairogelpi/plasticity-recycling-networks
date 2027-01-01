"""Run from repository root with INV-60 dependencies and public files."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import io
import json
import struct
import sys
import zipfile
from time import process_time as clock
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inv60_differential_knowledge'))
from confirm import DATA, REG, load, split, check, PlasticCore, np, openpyxl, xgb, r2
from map_regimes import ridge
from runtime import features, pack_tree, pack, predict, query, scale, router_bytes
from allocate import select

HERE = REG.parent / 'INV-61'
FILES = DATA.parent / 'inv61'
ARMS = dict(N='N', T='T', D='D', TD='TD', H='NTD', zero='N')


def panel():
    check(REG, REG / 'PREREGISTRATION.sha256')
    check(DATA, REG / 'data.sha256')
    check(HERE, HERE / 'PREREGISTRATION.sha256')
    check(FILES, HERE / 'data.sha256')
    def read(key, member):
        with zipfile.ZipFile(FILES / f'{key}.zip') as z:
            return z.read(member)
    sheet = openpyxl.load_workbook(io.BytesIO(read(477, 'Real estate valuation data set.xlsx')), data_only=True).active
    estate = np.array([r[1:8] for r in sheet.iter_rows(min_row=2, values_only=True)], float)
    mpg = np.array([line.split()[:8] for line in read(9, 'auto-mpg.data').splitlines() if b'?' not in line], float)
    machines = np.loadtxt(io.BytesIO(read(29, 'machine.data')), delimiter=',', usecols=range(2, 9))
    assert (estate.shape, mpg.shape, machines.shape) == ((414, 7), (392, 8), (209, 7))
    return dict(estate=estate, mpg=np.roll(mpg, -1, axis=1), hardware=machines, **load())


def half(*arrays):
    return np.concatenate([np.ravel(a) for a in arrays]).astype('<f2').tobytes()


def candidates(arm, seed, raw, target):
    d = raw.shape[1]
    lo, span = raw.min(0).astype('<f4'), np.ptp(raw, axis=0).astype('<f4')
    m, sd = float(np.float32(target.mean())), float(np.float32(target.std()))
    x = scale(raw, lo.astype(float), span.astype(float))
    y = (target-m)/sd
    def header(kind, k):
        return struct.pack('<BcB', d, kind, k) + lo.tobytes() + span.tobytes() + struct.pack('<ff', m, sd)
    if 'N' in ARMS[arm]:
        for h in (2, 4, 8, 16):
            for steps in (400, 1200):
                core = PlasticCore(d, h, 1, seed=h, use_skip=True)
                s = core.allocate_slot(0)
                core.train_slot(s, x.astype('f'), y[:, None].astype('f'), epochs=0 if arm == 'zero' else steps, lr=.02)
                yield header(b'N', h) + half(s.W1, s.b1, s.W2, s.w_skip, s.b2), steps
    if 'T' in ARMS[arm]:
        for depth in (1, 2, 3, 5):
            for n in (4, 12, 32, 96):
                model = xgb.XGBRegressor(base_score=0., n_estimators=n, max_depth=depth, learning_rate=.25,
                                         tree_method='hist', objective='reg:squarederror', n_jobs=1, random_state=seed)
                model.fit(x, y)
                trees = model.get_booster().get_dump(dump_format='json')
                yield header(b'T', n) + b''.join(pack_tree(json.loads(t)) for t in trees), depth
    if 'D' in ARMS[arm]:
        for k in range(4):
            for lam in (.01, .1, 1., 10.):
                F = features(k, x)
                _, w = ridge(F, y, lam)
                yield header(b'D', k) + half(w, y.mean()-F.mean(0) @ w), lam


def run(job):
    seed, arm, data = job
    tasks = {name: split(a, seed) for name, a in data.items()}
    start = clock()
    records, options = [], []
    for name, ((x, y), (v, w), _) in tasks.items():
        group, scores = [], []
        for body, param in candidates(arm, seed, x, y):
            score = r2(predict(body, v), w)
            assert np.isfinite(score)
            group.append((body, param, score))
            scores.append((router_bytes(name)+len(body), max(-1., score)))
        records.append(group)
        options.append(scores)
    trained = clock()
    indices = select(options, 4096-4)
    chosen = {name: group[i] for name, group, i in zip(tasks, records, indices)}
    blob = pack([(name, rec[0]) for name, rec in chosen.items()])
    assert len(blob) <= 4096
    compiled = clock()
    results = {}
    for name, (_, _, (z, t)) in tasks.items():
        score = r2(query(blob, name, z), t)
        assert np.isfinite(score)
        body, param, val = chosen[name]
        results[name] = dict(test=score, val=val, family=chr(body[1]), k=body[2], param=param,
                             bytes=len(body), route=router_bytes(name))
    end = clock()
    (HERE / 'models' / f'{seed}-{arm}.bin').write_bytes(blob)
    return dict(arm=arm, seed=seed, bytes=len(blob), cpu=[trained-start, compiled-trained, end-compiled], tasks=results)


if __name__ == '__main__':
    data = panel()
    (HERE / 'models').mkdir(exist_ok=True)
    jobs = [(s, a, data) for a in ('H', 'N', 'TD', 'T', 'D', 'zero') for s in range(700,710)]
    with ProcessPoolExecutor(30) as pool:
        rows = list(pool.map(run, jobs))
    (HERE / 'results.json').write_text(json.dumps(rows, indent=1, allow_nan=False))
    print('runs', len(rows), 'max cpu', max(sum(r['cpu']) for r in rows), 'max bytes', max(r['bytes'] for r in rows))
