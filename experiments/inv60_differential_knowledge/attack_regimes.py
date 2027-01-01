"""INV-60, step 2 (EXPLORATORY): try to destroy the network's advantage of step 1, then ask whether what it learned can be certified.

New direct rivals: sparse (forward selection over hinges, products and hinge products) and pursuit (greedy choice among 20000 random directions, no gradients).
Noise: 10 % of the target variance. selector: the family with the best validation error (the proposed hybrid) vs the best family in hindsight.
Usage: python attack_regimes.py
"""
import os, sys
os.environ['OMP_NUM_THREADS'] = '1'
import json
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from architecture.cprn_x_engine import _encode_x1_body_from_params
from architecture.plastic_core.core import PlasticCore
from architecture.verifier.exact_direct_certifier import exact_certify_neural_vs_x1
from experiments.inv60_differential_knowledge.map_regimes import KNOTS, cross, fixed, hinge, kernel, r2, spectral, target


def omp(F, y, k):
    """Orthogonal forward selection of k columns; returns indices."""
    G = F - F.mean(axis=0)
    G = G / (np.linalg.norm(G, axis=0) + 1e-12)
    r, sel, B = y - y.mean(), [], np.zeros((len(y), 0))
    n2 = np.ones(G.shape[1])                    # squared norm of each column's part outside the span chosen so far
    for _ in range(k):
        j = int(np.argmax(np.where(n2 > 1e-6, np.abs(r @ G) / np.sqrt(np.maximum(n2, 1e-12)), 0)))
        q = G[:, j] - B @ (B.T @ G[:, j])
        q = q - B @ (B.T @ q)
        q /= np.linalg.norm(q) + 1e-12
        sel.append(j)
        r = r - q * (q @ r)
        n2 = n2 - (q @ G) ** 2
        B = np.column_stack([B, q])
    return sel


def sparse(x, y, k):
    d = x.shape[1]
    base = lambda z: np.hstack([hinge(z), cross(z)[:, d:]])
    a = omp(base(x), y, k)
    def feats(z):                               # second round: products of the hinges already chosen
        F = base(z)[:, a]
        i, j = np.triu_indices(len(a), 1)
        return np.hstack([F, F[:, i] * F[:, j]])
    b = omp(feats(x), y, k)
    return fixed(x, y, lambda z: feats(z)[:, b], 1e-3)


def pursuit(x, y, k):
    d, rng = x.shape[1], np.random.default_rng(0)
    W = rng.normal(size=(d, 20000))
    W[:, ::2] *= rng.random((d, 10000)) < 2.0 / d      # half of the candidates are sparse directions
    W /= np.linalg.norm(W, axis=0) + 1e-12
    b = rng.uniform(-0.8, 0.8, 20000)
    s = omp(np.maximum(0, x @ W + b).astype(np.float32), y, k)
    return fixed(x, y, lambda z: np.hstack([z, np.maximum(0, z @ W[:, s] + b[s])]), 1e-2)


def network(x, y, h):
    c = PlasticCore(x.shape[1], h, 1, seed=h, use_skip=True)
    s = c.allocate_slot(0)
    m, sd = y.mean(), y.std()
    c.train_slot(s, x.astype(np.float32), ((y - m) / sd).reshape(-1, 1).astype(np.float32), epochs=1200, lr=0.02)
    f = lambda z: (np.maximum(0, z @ s.W1 + s.b1) @ s.W2 + s.b2 + z @ s.w_skip).ravel() * sd + m
    f.slot = s
    return f


def certify(s, d):
    """Exact rational bound of |network - stored program| over the whole box, in units of the target's sd, and the program's bytes."""
    h = s.W1.shape[1]
    units = [(list(range(d)), [float(v) for v in s.W1[:, u]], float(s.b1[0, u]), float(s.W2[u, 0])) for u in range(h)]
    out = {}
    for name, i8 in (('fp16', False), ('int8', True)):
        body = _encode_x1_body_from_params(d, float(s.b2[0, 0]), [(j, float(s.w_skip[j, 0])) for j in range(d)], units, lin_int8=i8, relu_fp16=not i8)
        box = [(Fraction(-1), Fraction(1))] * d
        out[name] = [float(exact_certify_neural_vs_x1(s.W1, s.b1, s.W2, s.b2, s.w_skip, body, d, box, True, d, ())), len(body)]
    return out


def one(a):
    kind, d, noise, seed = a
    n = 1000
    rng = np.random.default_rng([seed, d, n])
    f = target(kind, d, rng)
    x, z = rng.uniform(-1, 1, (n, d)), rng.uniform(-1, 1, (4000, d))
    yz = f(z)
    y = f(x) + noise * yz.std() * rng.normal(size=n)
    c = int(0.8 * n)
    menu = dict(
        fixed=[lambda x, y, b=b, l=l: fixed(x, y, b, l) for b in (hinge, cross, lambda v: np.hstack([hinge(v), cross(v)[:, d:]])) for l in (0.1, 10.0)],
        spectral=[lambda x, y, k=k, l=l: spectral(x, y, k, l) for k in (1, 2, 3) for l in (0.1, 3.0)],
        sparse=[lambda x, y, k=k: sparse(x, y, k) for k in (4, 10, 25)],
        pursuit=[lambda x, y, k=k: pursuit(x, y, k) for k in (4, 10, 25, 60)],
        kernel=[lambda x, y, g=g, l=l: kernel(x, y, g / d, l) for g in (0.3, 1.0, 3.0) for l in (1e-3, 0.1, 1.0)],
        net=[lambda x, y, h=h: network(x, y, h) for h in (4, 8, 16)])
    out, val = dict(kind=kind, d=d, noise=noise, seed=seed), {}
    for name, fits in menu.items():
        v = [r2(t(x[:c], y[:c])(x[c:]), y[c:]) for t in fits]
        val[name] = max(v)
        p = fits[int(np.argmax(v))](x, y)
        out[name] = r2(p(z), yz)
        if name == 'net':
            out['h'] = p.slot.W1.shape[1]
            nan = [float('nan')] * 2
            out['cert'] = certify(p.slot, d) if d <= 16 else dict(fp16=nan, int8=nan)     # the .cprnx format cannot store more than 16 inputs
    out['selector'] = max(val, key=val.get)
    return out


if __name__ == '__main__':
    kinds = ('additive', 'pairwise', 'index1', 'index3', 'compose', 'wave')
    jobs = [(k, d, e, s) for k in kinds for d in (6, 16, 32) for e in (0.0, 0.316) for s in range(4)]
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as ex:
        rows = list(ex.map(one, jobs))
    Path(__file__).with_suffix('.json').write_text(json.dumps(rows))
    M = ('fixed', 'spectral', 'sparse', 'pursuit', 'kernel', 'net')
    print('kind d noise |', *M, '| fp16 err, B | int8 err, B | chosen (mean of 4 seeds, n=1000)')
    for k in kinds:
        for e in (0.0, 0.316):
            for d in (6, 16, 32):
                R = [r for r in rows if (r['kind'], r['d'], r['noise']) == (k, d, e)]
                c = lambda q, i: np.mean([r['cert'][q][i] for r in R])
                print(k, d, e, '|', *(f"{np.mean([r[m] for r in R]):.2f}" for m in M), f"| {c('fp16', 0):.3f} {c('fp16', 1):.0f} | {c('int8', 0):.3f} {c('int8', 1):.0f} |", *(r['selector'] for r in R))
    print('selector regret vs best family in hindsight', round(float(np.mean([max(r[m] for m in M) - r[r['selector']] for r in rows])), 4),
          '| always net', round(float(np.mean([max(r[m] for m in M) - max(r['net'], -1) for r in rows])), 4))
