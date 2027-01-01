"""INV-60, step 1 (EXPLORATORY, not evidence): where does a one-hidden-layer network learn something that direct methods cannot?

Direct = no gradient training. fixed: ridge on fixed bases. spectral: closed-form directions (gradient and Hessian eigenvectors of a quadratic fit), then hinges on them.
kernel: RBF ridge, stores all data; only a reference for how much signal is reachable.
Every learner picks its size on the same 20 % validation split. Usage: python map_regimes.py
"""
import os, sys
os.environ['OMP_NUM_THREADS'] = '1'
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from architecture.plastic_core.core import PlasticCore

KNOTS = (-0.6, -0.3, 0.0, 0.3, 0.6)
r2 = lambda p, y: float(1 - np.mean((p - y) ** 2) / np.var(y))


def target(kind, d, rng):
    W = rng.normal(size=(3, d))
    W *= np.sqrt(3) / np.linalg.norm(W, axis=1, keepdims=True)      # each projection has unit variance
    b = rng.uniform(-0.3, 0.3, 3)
    return dict(
        additive=lambda x: np.maximum(0, x[:, 0] - 0.1) + 0.7 * np.abs(x[:, 1] + 0.2),
        pairwise=lambda x: x[:, 0] * x[:, 1],
        index1=lambda x: np.abs(x @ W[0] + b[0]),
        index3=lambda x: np.maximum(0, x @ W.T + b) @ np.array([1.0, -1.0, 1.0]),
        compose=lambda x: np.abs(np.abs(x @ W[0]) - np.abs(x @ W[1]) + b[2]),
        wave=lambda x: np.sin(3 * x @ W[0]),
    )[kind]


def hinge(x):
    return np.hstack([x] + [np.maximum(0, x - c) for c in KNOTS])


def cross(x):
    i, j = np.triu_indices(x.shape[1])
    return np.hstack([x, x[:, i] * x[:, j]])


def ridge(F, y, lam):
    m = F.mean(axis=0)
    G = F - m
    if G.shape[1] <= len(G):
        w = np.linalg.solve(G.T @ G + lam * np.eye(G.shape[1]), G.T @ (y - y.mean()))
    else:
        w = G.T @ np.linalg.solve(G @ G.T + lam * np.eye(len(G)), y - y.mean())
    b = y.mean() - m @ w
    return lambda Z: Z @ w + b, w


def fixed(x, y, f, lam):
    p, _ = ridge(f(x), y, lam)
    return lambda z: p(f(z))


def spectral(x, y, k, lam):
    d = x.shape[1]
    _, w = ridge(cross(x), y, lam)
    H = np.zeros((d, d))
    H[np.triu_indices(d)] = w[d:]
    v, E = np.linalg.eigh(H + H.T)
    V = E[:, np.argsort(-np.abs(v))[:k]]
    g = w[:d] / (np.linalg.norm(w[:d]) + 1e-12)
    V = np.column_stack([V, g])
    s = np.abs(x @ V).max(axis=0) + 1e-12
    f = lambda z: np.hstack([hinge(z @ V / s), cross(z @ V / s)[:, k + 1:]])
    return fixed(x, y, f, 0.01)


def network(x, y, h):
    c = PlasticCore(x.shape[1], h, 1, seed=h, use_skip=True)
    s = c.allocate_slot(0)
    m, sd = y.mean(), y.std()
    c.train_slot(s, x.astype(np.float32), ((y - m) / sd).reshape(-1, 1).astype(np.float32), epochs=1200, lr=0.02)
    return lambda z: (np.maximum(0, z @ s.W1 + s.b1) @ s.W2 + s.b2 + z @ s.w_skip).ravel() * sd + m


def kernel(x, y, g, lam):
    K = lambda a, b: np.exp(-g * ((a ** 2).sum(1)[:, None] + (b ** 2).sum(1) - 2 * a @ b.T))
    a = np.linalg.solve(K(x, x) + lam * np.eye(len(x)), y - y.mean())
    return lambda z: K(z, x) @ a + y.mean()


def one(a):
    kind, d, n, seed = a
    rng = np.random.default_rng([seed, d, n])
    f = target(kind, d, rng)
    x, z = rng.uniform(-1, 1, (n, d)), rng.uniform(-1, 1, (4000, d))
    y, yz = f(x), f(z)
    c = int(0.8 * n)
    menu = dict(
        fixed=[lambda x, y, b=b, l=l: fixed(x, y, b, l) for b in (lambda v: v, hinge, cross, lambda v: np.hstack([hinge(v), cross(v)[:, d:]])) for l in (0.01, 1.0, 10.0)],
        spectral=[lambda x, y, k=k, l=l: spectral(x, y, k, l) for k in (1, 2, 3) if k <= d for l in (0.1, 3.0)],
        net=[lambda x, y, h=h: network(x, y, h) for h in (4, 8, 16)],
        kernel=[lambda x, y, g=g, l=l: kernel(x, y, g / d, l) for g in (0.3, 1.0, 3.0) for l in (1e-3, 0.1)])
    out = dict(kind=kind, d=d, n=n, seed=seed)
    for name, fits in menu.items():
        best = max(fits, key=lambda t: r2(t(x[:c], y[:c])(x[c:]), y[c:]))
        out[name] = r2(best(x, y)(z), yz)
    return out


if __name__ == '__main__':
    kinds = ('additive', 'pairwise', 'index1', 'index3', 'compose', 'wave')
    jobs = [(k, d, n, s) for k in kinds for d in (2, 6, 16, 32) for n in (150, 1000) for s in range(5)]
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as ex:
        rows = list(ex.map(one, jobs))
    Path(__file__).with_suffix('.json').write_text(json.dumps(rows))
    print('kind d n | fixed spectral net kernel (mean test R2, 5 seeds)')
    for k in kinds:
        for n in (150, 1000):
            for d in (2, 6, 16, 32):
                R = [r for r in rows if (r['kind'], r['d'], r['n']) == (k, d, n)]
                print(k, d, n, '|', *(f"{np.mean([r[m] for r in R]):.2f}" for m in ('fixed', 'spectral', 'net', 'kernel')))
