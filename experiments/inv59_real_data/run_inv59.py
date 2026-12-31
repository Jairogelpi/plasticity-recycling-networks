"""INV-59: on real data, does the neural network add anything over direct regression? (see research/INV-59/PREREGISTRATION.md)

retail : one task per product of UCI Online Retail, log unit price from order features; train on the first 70 % of its history, test on the last 30 %.
         The INV-57 pipeline runs unchanged except for data, budget and per-task test inputs.
tabular: UCI energy efficiency and wine quality (clearly non-linear targets); one model per target, INT8 network vs direct regression at equal bytes.
Usage: python run_inv59.py prepare | dev | confirm
"""
import os, sys
os.environ['OMP_NUM_THREADS'] = '1'
import hashlib, json, tempfile, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from architecture import library_merge as LM
from architecture.plastic_core.core import PlasticCore
from architecture.verifier.exact_rational_verifier import exact_verify_cprnx_file
from experiments.inv46b_library_merge.run_inv46b import EPS, _r2
from experiments.inv57_cost_of_certification import run_inv57 as R57
from experiments.inv58_direct_rivals.direct_rivals import hinges, int8, quadratic, ridge

DATA = ROOT / 'data' / 'downloads' / 'public_benchmarks'
CACHE = DATA / 'inv59_tasks.npz'
CORE = 428          # fixed engine overhead beyond the 16 B header of the rivals; given to the engine for free
SPLIT = 'dev'       # set by job()
BUDGETS = dict(dev=1536, confirm=4096)
Y_SD = 0.5          # training sd given to every method, close to the synthetic tasks the engine was tuned on


def prepare():
    import csv, datetime, openpyxl
    by = {}
    sheet = openpyxl.load_workbook(DATA / 'uci_online_retail' / 'Online Retail.xlsx', read_only=True, data_only=True).active
    for inv, sku, _, q, dt, p, cust, country in sheet.iter_rows(min_row=2, values_only=True):
        if None in (inv, q, p) or not isinstance(dt, datetime.datetime) or str(inv).startswith('C') or not (0 < q <= 10000 and 0 < p <= 5000):
            continue
        by.setdefault(str(sku), []).append((dt.timestamp(), np.log1p(q) / 5 - 1, 2 * (cust is None) - 1, 2 * (country == 'United Kingdom') - 1,
                                            (dt.hour - 13) / 7, dt.weekday() / 3 - 1, dt.timetuple().tm_yday / 183 - 1, np.log(p)))
    out = {}
    for sku, rows in by.items():
        a = np.array(sorted(rows))
        cut = int(0.7 * len(a))
        if len(a) >= 250 and a[:cut, -1].std() > 1e-3 and a[cut:, -1].std() > 1e-3:
            part = 'dev' if int(hashlib.sha256(sku.encode()).hexdigest(), 16) % 4 == 0 else 'confirm'
            out[f'{part}/{sku}'] = np.clip(a[:, 1:], [-1] * 6 + [-99], [1] * 6 + [99]).astype(np.float32)
    grid = [r for r in openpyxl.load_workbook(next((DATA).rglob('ENB2012_data.xlsx')), data_only=True).active.iter_rows(min_row=2, values_only=True) if r[0] is not None]
    e = np.array([r[:10] for r in grid], float)
    out['tab/heating'], out['tab/cooling'] = e[:, :9], np.column_stack([e[:, :8], e[:, 9]])
    for c in ('red', 'white'):
        with open(next(DATA.rglob(f'winequality-{c}.csv'))) as f:
            out[f'tab/wine_{c}'] = np.array(list(csv.reader(f, delimiter=';'))[1:], float)
    np.savez_compressed(CACHE, **out)
    print({p: sum(k.startswith(p) for k in out) for p in ('dev', 'confirm', 'tab')})


class RetailStream:
    def __init__(self, seed, *_):
        z = np.load(CACHE)
        names = sorted(k for k in z.files if k.startswith(SPLIT + '/'))
        rng = np.random.default_rng(seed)
        self.names, self.train, self.test = [names[i] for i in rng.permutation(len(names))], [], []
        for k in self.names:
            a = z[k]
            cut = int(0.7 * len(a))
            i = rng.choice(cut, 150, replace=False)
            m, s = a[i, -1].mean(), a[i, -1].std() / Y_SD + 1e-6
            y = ((a[:, -1:] - m) / s).astype(np.float32)
            self.train.append((a[i, :-1], y[i]))
            self.test.append((a[cut:, :-1], y[cut:]))
        self.n_total, self.X_te = len(names), None

    def sample(self, t, n_train=150):
        return self.train[t]


def score(st, pred, stored, **extra):
    r = {t: _r2(pred(t, st.test[t][0]), st.test[t][1]) for t in stored}
    ids = lambda c: sorted(st.names[t] for t, v in r.items() if v >= c)
    return dict(solved=len(ids(0.75)), solved95=len(ids(0.95)), solved50=len(ids(0.5)), stored=len(r), ids=ids(0.75), ids50=ids(0.5), **extra)


def evaluate(st, s):
    return score(st, s.predict, list(s.library), total_bytes=s.total_accounted_bytes(), n_abs=len(s.abstractions))


def certified_arm(st, agents, how, _):
    e = LM.merge_libraries(agents)
    e.enable_neural_training = agents[0].enable_neural_training
    t0 = time.perf_counter()
    {'concat': lambda _: None, 'relink': LM.relink, 'cycle2': LM.discover}[how](e)
    dt = time.perf_counter() - t0
    s = LM.select_within(e, R57.BUDGET)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / 'm.cprnx'
        s.save_full_binary_state(p)
        exact = bool(exact_verify_cprnx_file(p, max_total_eps=EPS)['all_exact_passed'])
    return dict(evaluate(st, s), exact=exact, fa=e.neg_false_accepts + sum(a.neg_false_accepts for a in agents), merge_s=dt)


R57.MergeStream, R57.evaluate, R57.certified_arm = RetailStream, evaluate, certified_arm
R57.K_GRID = (5, 10, 20, 30, 50, 70)       # products share few patterns, so small dictionaries must be allowed


def direct(st, budget):
    """No network. Choices use training error only."""
    out, n = {}, st.n_total
    tr = [(x.astype(np.float64), y.ravel().astype(np.float64)) for x, y in st.train]
    for name, f, lam in (('linear', lambda x: x, 1.0), ('quadratic', quadratic, 1.0)):
        rec = 6 + f(tr[0][0]).shape[1]
        m = {}
        for t in range(min(n, (budget - 16) // rec)):
            w, b = ridge(f(tr[t][0]), tr[t][1], lam)
            m[t] = (int8(w), float(np.float16(b)))
        out[name] = score(st, lambda t, x: f(x.astype(np.float64)) @ m[t][0] + m[t][1], list(m), total_bytes=16 + rec * len(m))
    W = np.column_stack([ridge(hinges(x), y, 1.0)[0] for x, y in tr])
    U = np.linalg.svd(W / (np.linalg.norm(W, axis=0) + 1e-9), full_matrices=False)[0]
    best = None
    for r in (1, 2, 3, 4, 6, 8):
        rec, base = 6 + r, 16 + r * (len(U) + 2)
        B, m, good = np.column_stack([int8(U[:, i]) for i in range(r)]), {}, 0
        for t in range(min(n, (budget - base) // rec)):
            F = hinges(tr[t][0]) @ B
            c, b = ridge(F, tr[t][1], 1e-1)
            m[t] = (int8(c), float(np.float16(b)))
            good += _r2(F @ m[t][0] + m[t][1], tr[t][1]) >= 0.75
        if best is None or good > best[0]:
            best = (good, r, B, m, base + rec * len(m))
    _, r, B, m, size = best
    out['shared'] = score(st, lambda t, x: hinges(x.astype(np.float64)) @ B @ m[t][0] + m[t][1], list(m), total_bytes=size, rank=r)
    return out


def network(x, y, h, seed, epochs=300):
    c = PlasticCore(x.shape[1], h, 1, seed=seed, use_skip=True)
    s = c.allocate_slot(0)
    c.train_slot(s, x.astype(np.float32), y.reshape(-1, 1).astype(np.float32), epochs=epochs, lr=0.025)
    return s


def net_predict(s, x, q=lambda w: w):
    return (np.maximum(0.0, x @ q(s.W1) + s.b1) @ q(s.W2) + s.b2 + x @ q(s.w_skip)).ravel()


def no_budget(st, seed):
    """Test R2 per product with no byte limit and no certification: is there any signal only the network finds?"""
    out = {}
    for t in range(st.n_total):
        (x, y), (xt, yt) = st.train[t], st.test[t]
        row = {f'net{h}': _r2(net_predict(network(x, y, h, seed + 17 * t), xt), yt) for h in (4, 8)}
        for name, f in (('linear', lambda v: v), ('quadratic', quadratic), ('hinge', hinges)):
            w, b = ridge(f(x.astype(np.float64)), y.ravel().astype(np.float64), 1.0)
            row[name] = _r2(f(xt.astype(np.float64)) @ w + b, yt)
        out[st.names[t]] = row
    return out


def cross(x):
    i, j = np.triu_indices(x.shape[1])
    return np.hstack([x, x[:, i] * x[:, j]])


def tabular(seed):
    """At each byte budget each side submits the model with the best validation error (20 % of training), refitted on all training rows."""
    z, out = np.load(CACHE), {}
    for k in sorted(f for f in z.files if f.startswith('tab/')):
        a = z[k]
        rng = np.random.default_rng(seed)
        i = rng.permutation(len(a))
        n = int(0.7 * len(a))
        lo, hi = a[i[:n], :-1].min(axis=0), a[i[:n], :-1].max(axis=0)
        X = np.clip(2 * (a[:, :-1] - lo) / (hi - lo + 1e-12) - 1, -1, 1)
        y = (a[:, -1] - a[i[:n], -1].mean()) / a[i[:n], -1].std()
        fit, val, full, test = i[:int(0.8 * n)], i[int(0.8 * n):n], i[:n], i[n:]
        d, cand = X.shape[1], []
        for h in (1, 2, 3, 4, 6, 8, 12, 16):
            f = lambda tr, te, h=h: net_predict(network(X[tr], y[tr], h, seed, epochs=1500), X[te], int8)
            cand.append(('net', h * d + h + d + 2 * (h + 1) + 6, f))
        for f0 in (lambda v: v, quadratic, hinges, cross, lambda v: np.hstack([hinges(v), cross(v)[:, v.shape[1]:]])):
            for lam in (0.01, 1.0):
                def f(tr, te, f0=f0, lam=lam):
                    w, b = ridge(f0(X[tr]), y[tr], lam)
                    return f0(X[te]) @ int8(w) + b
                cand.append(('direct', f0(X[:1]).shape[1] + 4, f))
        cand = [(who, size, f, _r2(f(fit, val), y[val])) for who, size, f in cand]
        for B in (32, 64, 128, 256):
            for who in ('net', 'direct'):
                ok = [c for c in cand if c[0] == who and c[1] <= B]
                if ok:
                    c = max(ok, key=lambda c: c[3])
                    out[f'{k[4:]}/{B}/{who}'] = dict(r2=_r2(c[2](full, test), y[test]), bytes=c[1])
    return out


def job(a):
    global SPLIT
    kind, SPLIT, seed, train = a
    if kind == 'tab':
        return dict(kind=kind, seed=seed, res=tabular(seed))
    R57.BUDGET = BUDGETS[SPLIT] + CORE
    st = RetailStream(seed)
    if kind == 'direct':
        return dict(kind=kind, seed=seed, res=direct(st, BUDGETS[SPLIT]), free=no_budget(st, seed))
    return dict(kind=kind, seed=seed, train=train, res=R57.one((seed, train)))


def boot(v, n=10000):
    v = np.asarray(v, float)
    m = v[np.random.default_rng(59).integers(0, len(v), (n, len(v)))].mean(axis=1)
    return dict(mean=float(v.mean()), lo95=float(np.percentile(m, 2.5)), hi95=float(np.percentile(m, 97.5)))


CPRN = ('certified_0.3', 'relink_strong', 'cycle2_strong')


def summarize(rows, split):
    D, P = ([r for r in rows if r['kind'] == k and r.get('train', True)] for k in ('direct', 'cprn'))
    kill = [r for r in rows if r['kind'] == 'cprn' and not r['train']]
    names = sorted(D[0]['free'])
    freq = lambda R, arm, key: np.array([np.mean([n in r['res'][arm][key] for r in R]) for n in names])
    avg = lambda R, arm: {k: float(np.mean([r['res'][arm][k] for r in R])) for k in ('solved', 'solved50', 'solved95', 'stored', 'total_bytes')}
    out = dict(products=len(names), arms={**{a: avg(D, a) for a in ('linear', 'quadratic', 'shared')},
                                         **{a: avg(P, a) for a in (*CPRN, 'concat_strong', 'attack_0.3', 'none_0.0')}})
    for key in ('ids', 'ids50'):      # paired by product, averaged over seeds; resampling products
        out[f'dictionary_minus_shared_{key}_pp'] = {k: 100 * v for k, v in boot(freq(P, 'certified_0.3', key) - freq(D, 'shared', key)).items()}
        out[f'dictionary_minus_linear_{key}_pp'] = {k: 100 * v for k, v in boot(freq(P, 'certified_0.3', key) - freq(D, 'linear', key)).items()}
    free = {m: np.array([np.mean([max(r['free'][n][m], -1.0) for r in D]) for n in names]) for m in ('net4', 'net8', 'linear', 'quadratic', 'hinge')}
    out['no_budget_median_r2'] = {m: float(np.median(v)) for m, v in free.items()}
    out['no_budget_net8_minus_linear'] = boot(free['net8'] - free['linear'])
    out['no_budget_net4_minus_linear'] = boot(free['net4'] - free['linear'])
    T = [r['res'] for r in rows if r['kind'] == 'tab']
    out['tabular'] = {k: float(np.mean([t[k]['r2'] for t in T])) for k in T[0]}
    out['kill_switch_zero'] = all(v['solved'] == 0 for r in kill for v in r['res'].values() if isinstance(v, dict))
    out['sound'] = all(r['res']['fa'] == 0 and all(v.get('exact', True) and v.get('reload_same', True) for v in r['res'].values() if isinstance(v, dict)) for r in P)
    out['within_budget'] = all(v['total_bytes'] <= BUDGETS[split] + (CORE if r['kind'] == 'cprn' else 0) for r in D + P for v in r['res'].values() if isinstance(v, dict))
    return out


def main():
    mode = sys.argv[1]
    if mode == 'prepare':
        return prepare()
    here, prereg = Path(__file__).resolve().parent, ROOT / 'research' / 'INV-59'
    out = here / f'inv59_{mode}.json'
    if mode == 'confirm':
        if out.exists():
            sys.exit('confirmatory result already exists: a second run is not allowed')
        if hashlib.sha256((prereg / 'PREREGISTRATION.md').read_bytes()).hexdigest() != (prereg / 'PREREGISTRATION.sha256').read_text().split()[0]:
            sys.exit('preregistration changed after locking')
    seeds = range(400, 410) if mode == 'confirm' else range(1, 4)
    jobs = [('cprn', mode, s, True) for s in seeds] + [('cprn', mode, s, False) for s in seeds[:3]] + [(k, mode, s, True) for k in ('direct', 'tab') for s in seeds]
    with ProcessPoolExecutor(min(len(jobs), os.cpu_count())) as ex:
        rows = list(ex.map(job, jobs))
    out.write_text(json.dumps(dict(rows=rows)))        # raw rows first
    s = summarize(rows, mode)
    print(json.dumps(s, indent=1))
    out.write_text(json.dumps(dict(summary=s, rows=rows)))


if __name__ == '__main__':
    main()
