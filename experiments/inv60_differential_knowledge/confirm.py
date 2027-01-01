"""Run from repo root with UCI files in data/downloads/public_benchmarks/inv60."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import hashlib
import json
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import openpyxl
import xlrd
import xgboost as xgb
from map_regimes import PlasticCore, cross, fixed, hinge, r2, spectral, target

DATA = Path('data/downloads/public_benchmarks/inv60')
REG = Path('research/INV-60')
NAMES = ['concrete', 'airfoil', 'yacht', 'heat', 'cool', 'red', 'white', 'compose']


def check(folder, manifest):
    for line in manifest.read_text().splitlines():
        digest, name = line.split()
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest, name


def load():
    with zipfile.ZipFile(DATA / '165.zip') as archive:
        sheet = xlrd.open_workbook(file_contents=archive.read('Concrete_Data.xls')).sheet_by_index(0)
        tables = {'concrete': np.array([sheet.row_values(i) for i in range(1, sheet.nrows)], float)}
    for name, file in [('airfoil', '291.zip'), ('yacht', '243.zip')]:
        with zipfile.ZipFile(DATA / file) as archive:
            tables[name] = np.loadtxt(archive.open(archive.namelist()[0]))
    sheet = openpyxl.load_workbook(DATA / 'ENB2012_data.xlsx', data_only=True).active
    energy = np.array([r[:10] for r in sheet.iter_rows(min_row=2, values_only=True) if r[0] is not None], float)
    for i, name in enumerate(['heat', 'cool']):
        tables[name] = np.column_stack((energy[:, :8], energy[:, 8+i]))
    for color in ('red', 'white'):
        tables[color] = np.loadtxt(DATA / f'winequality-{color}.csv', delimiter=';', skiprows=1)
    assert [len(tables[k]) for k in NAMES[:-1]] == [1030, 1503, 308, 768, 768, 1599, 4898]
    return tables


def split(table, seed):
    rng = np.random.default_rng(seed)
    if table is None:
        f = target('compose', 16, rng)
        x = rng.uniform(-1, 1, (1250, 16))
        y = f(x)
    else:
        x, y = table[:, :-1], table[:, -1]
    assert np.isfinite(x).all() and np.isfinite(y).all()
    groups, ids = np.unique(x, axis=0, return_inverse=True)
    order = np.argsort(rng.permutation(len(groups)))[ids.ravel()]
    a, b = int(.6 * len(groups)), int(.8 * len(groups))
    if table is None:
        y[order < b] += .316 * y[order < b].std() * rng.normal(size=(order < b).sum())
    return [(x[m], y[m]) for m in (order < a, (order >= a) & (order < b), order >= b)]


def scale(x, z):
    lo, span = x.min(0), np.ptp(x, axis=0)
    def transform(v):
        return np.where(span == 0, 0, np.clip(2*(v-lo)/np.where(span == 0, 1, span)-1, -1, 1))
    return transform(x), transform(z)


def fit(family, config, x, y, seed):
    k, n = config
    if family == 'net':
        core = PlasticCore(x.shape[1], k, 1, seed=k, use_skip=True)
        s = core.allocate_slot(0)
        m, sd = y.mean(), y.std()
        core.train_slot(s, x.astype('f'), ((y-m)/sd).reshape(-1, 1).astype('f'), epochs=n, lr=.02)
        def predict(z):
            return (np.maximum(0, z @ s.W1 + s.b1) @ s.W2 + s.b2 + z @ s.w_skip).ravel()*sd + m
        return predict, sum(w.nbytes for w in (s.W1, s.W2, s.b1, s.b2, s.w_skip))
    if family == 'xgb':
        model = xgb.XGBRegressor(max_depth=k, n_estimators=n, learning_rate=.05, tree_method='hist',
                                 n_jobs=1, random_state=seed, objective='reg:squarederror').fit(x, y)
        return model.predict, len(model.get_booster().save_raw(raw_format='ubj'))
    if k == 'spectral':
        return spectral(x, y, n, .1), None
    return fixed(x, y, {'hinge': hinge, 'cross': cross}[k], n), None


def run(job):
    name, seed, table = job
    (x, y), (v, w), (z, t) = split(table, seed)
    out = dict(name=name, seed=seed, sizes=[len(y), len(w), len(t)])
    X, V = scale(x, v)
    A, Z = scale(np.vstack((x, v)), z)
    b = np.r_[y, w]
    menu = dict(net=[(h, n) for h in (4, 8, 16) for n in (400, 1200)],
                xgb=[(d, n) for d in (2, 4, 8) for n in (150, 500)],
                direct=[(f, l) for f in ('hinge', 'cross') for l in (.1, 10)] + [('spectral', 1), ('spectral', 3)])
    clock = time.process_time
    for family, options in menu.items():
        start = clock()
        scores = [r2(fit(family, c, X, y, seed)[0](V), w) for c in options]
        config = options[np.argmax(scores)]
        mid = clock()
        predict, size = fit(family, config, A, b, seed)
        end = clock()
        pred = predict(Z)
        out[family] = dict(cpu=[mid-start, end-mid, clock()-end], bytes=size, validation=scores,
                           config=config, test=r2(pred, t))
    out['selector'] = max(menu, key=lambda k: max(out[k]['validation']))
    out['zero'] = r2(fit('net', (out['net']['config'][0], 0), A, b, seed)[0](Z), t)
    return out


if __name__ == '__main__':
    check(REG, REG / 'PREREGISTRATION.sha256')
    check(DATA, REG / 'data.sha256')
    data = load()
    jobs = [(name, seed, data.get(name)) for name in NAMES for seed in range(600, 610)]
    with ProcessPoolExecutor(min(32, os.cpu_count() or 1)) as pool:
        rows = list(pool.map(run, jobs))
    result = dict(versions=[sys.version, np.__version__, xgb.__version__, xlrd.__version__, openpyxl.__version__], rows=rows)
    (REG / 'results.json').write_text(json.dumps(result, allow_nan=False, indent=1))
