"""INV-58, step 1 (cheap refutation): can direct regression WITHOUT any neural network match INV-57's certified dictionary?

Same tasks, same 150 training samples per task, same 8 KiB, every stored byte counted. Choices use training error only.
quadratic : per-task ridge on (1, x, x^2), int8 weights
hinge     : per-task ridge on additive hinges, int8 weights
shared    : hinge ridge per task, then ONE truncated SVD basis shared by all tasks + int8 codes per task
Usage: python direct_rivals.py 42,43,... | python direct_rivals.py confirm   (seeds 300-319, compared with the stored INV-57 rows)
"""
import os, sys
os.environ['OMP_NUM_THREADS'] = '1'
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import hashlib, json, time
import numpy as np
from experiments.inv46b_library_merge.run_inv46b import BUDGET, MergeStream, _r2, ci

HEADER = 16


def quadratic(x):
    return np.hstack([x, x ** 2])


def hinges(x):
    return np.hstack([x] + [np.maximum(0.0, x - c) for c in (-0.6, -0.3, 0.0, 0.3, 0.6)])


def ridge(F, y, lam):
    m, my = F.mean(axis=0), y.mean()
    G = F - m
    w = np.linalg.solve(G.T @ G + lam * np.eye(F.shape[1]), G.T @ (y - my))
    return w, my - m @ w


def int8(w):
    s = float(np.float16(np.max(np.abs(w)) / 127.0 + 1e-7))
    return np.clip(np.round(w / s), -127, 127) * s


def score(P, st, tasks):
    r = [_r2(P[:, j], st.eval_task(t, st.X_te)) for j, t in enumerate(tasks)]
    return dict(solved=int(sum(v >= 0.75 for v in r)), solved95=int(sum(v >= 0.95 for v in r)), stored=len(tasks))


def run(st):
    n, out = st.n_total, {}
    data = [st.sample(t, n_train=150) for t in range(n)]
    for name, feat, lam in (('quadratic', quadratic, 0.1), ('hinge', hinges, 0.3)):
        Fte = feat(st.X_te.astype(np.float64))
        rec = 2 + 2 + 2 + Fte.shape[1]                     # task id, scale, bias, int8 weights
        k = min(n, (BUDGET - HEADER) // rec)
        P = []
        for t in range(k):
            w, b = ridge(feat(data[t][0].astype(np.float64)), data[t][1].ravel().astype(np.float64), lam)
            P.append(Fte @ int8(w) + float(np.float16(b)))
        out[name] = dict(score(np.column_stack(P), st, list(range(k))), bytes=HEADER + k * rec)
    Fte = hinges(st.X_te.astype(np.float64))
    fits = [ridge(hinges(x.astype(np.float64)), y.ravel().astype(np.float64), 0.3) for x, y in data]
    W = np.column_stack([w for w, _ in fits])
    U, s, _ = np.linalg.svd(W @ np.diag(1.0 / (np.linalg.norm(W, axis=0) + 1e-9)), full_matrices=False)
    best = None
    for r in (4, 6, 8, 10, 12, 16, 20, 24):
        rec = 2 + 2 + 2 + r
        k = min(n, (BUDGET - HEADER - r * (W.shape[0] + 2)) // rec)
        B = np.column_stack([int8(U[:, i]) for i in range(r)])
        P, fit = [], []
        for t in range(k):
            F = hinges(data[t][0].astype(np.float64)) @ B
            y = data[t][1].ravel().astype(np.float64)
            c, b = ridge(F, y, 1e-3)
            c, b = int8(c), float(np.float16(b))
            fit.append(_r2(F @ c + b, y))
            P.append(Fte @ B @ c + b)
        good = sum(f >= 0.80 for f in fit)                 # rank chosen on TRAINING fit
        if best is None or good > best[0]:
            best = (good, dict(score(np.column_stack(P), st, list(range(k))), rank=r, bytes=HEADER + r * (W.shape[0] + 2) + k * rec))
    out['shared'] = best[1]
    return out


def main():
    confirm = sys.argv[1] == 'confirm'
    out = Path(__file__).with_name('direct_rivals_confirm.json')
    prereg = ROOT / 'research' / 'INV-58'
    if confirm:
        if out.exists():
            sys.exit('confirmatory result already exists')
        if hashlib.sha256((prereg / 'PREREGISTRATION.md').read_bytes()).hexdigest() != (prereg / 'PREREGISTRATION.sha256').read_text().split()[0]:
            sys.exit('preregistration changed after locking')
    seeds = list(range(300, 320)) if confirm else [int(s) for s in sys.argv[1].split(',')]
    if not confirm and any(300 <= s <= 319 for s in seeds):
        sys.exit('seeds 300-319 are confirmatory')
    rows = []
    for s in seeds:
        t0 = time.perf_counter()
        rows.append(dict(seed=s, **run(MergeStream(s, 60, 12))))
        rows[-1]['seconds'] = time.perf_counter() - t0
    arms = ('quadratic', 'hinge', 'shared')
    res = dict(means={a: {k: float(np.mean([r[a][k] for r in rows])) for k in ('solved', 'solved95', 'stored', 'bytes')} for a in arms}, seconds=float(np.mean([r['seconds'] for r in rows])))
    if confirm:
        ref = {r['seed']: r['certified_0.3'] for r in json.loads((ROOT / 'experiments/inv57_cost_of_certification/inv57_results.json').read_text())['rows'] if r['train']}
        for a in arms:
            res[a + '_vs_dictionary_pct'] = {k: ci([100.0 * (r[a][k] / ref[r['seed']][k] - 1.0) for r in rows]) for k in ('solved', 'solved95')}
        res['H1'] = res['shared_vs_dictionary_pct']['solved']['lo95'] >= -5.0
        res['H2'] = res['shared_vs_dictionary_pct']['solved95']['mean'] >= 25.0 and res['shared_vs_dictionary_pct']['solved95']['lo95'] > 0.0
        out.write_text(json.dumps(dict(summary=res, rows=rows), indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
