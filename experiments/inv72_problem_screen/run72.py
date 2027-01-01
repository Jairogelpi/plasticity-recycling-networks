"""INV-72: ¿hay un problema real donde tabla, lineal, árboles y síntesis simbólica fallen y una red no?

Uso: python run72.py DATOS SALIDA [procesos]. Ver research/INV-72/PREREGISTRATION.md.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import csv
import io
import json
import re
import sys
import time
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

RIVALS = ("tabla", "lineal", "cuadratica", "arboles", "simbolica")
ARMS = ("red", *RIVALS)
REAL = ("sarcos", "red_electrica", "central", "nox", "superconductor", "proteina")
CONTROLS = ("control_red", "control_arbol")


def read(folder, zname, name):
    with zipfile.ZipFile(Path(folder) / zname) as z:
        rows = list(csv.reader(io.TextIOWrapper(z.open(name), encoding="utf-8-sig")))
    return [h.strip() for h in rows[0]], rows[1:]


def panel(name, folder):
    """Devuelve X, y, grupo y si el grupo es temporal (su orden se respeta)."""
    if name == "sarcos":
        from scipy.io import loadmat
        a = loadmat(Path(folder) / "sarcos_inv.mat")["sarcos_inv"]
        return a[:, :21], a[:, 21], np.arange(len(a)) // 200, True  # solo el par 1; 2-7 reservados
    if name == "red_electrica":
        h, r = read(folder, "471.zip", "Data_for_UCI_named.csv")
        a = np.array([v[:-1] for v in r], float)
        keep = [i for i, c in enumerate(h[:-2]) if c != "p1"]  # p1 = -(p2+p3+p4)
        return a[:, keep], a[:, h.index("stab")], np.arange(len(a)), False
    if name == "central":
        with zipfile.ZipFile(Path(folder) / "294.zip") as z, zipfile.ZipFile(z.open("CCPP/Folds5x2_pp.xlsx")) as x:
            rows = re.findall(r"<row .*?</row>", x.read("xl/worksheets/sheet1.xml").decode(), re.S)[1:]
        a = np.array([re.findall(r"<v>(.*?)</v>", r) for r in rows], float)
        return a[:, :4], a[:, 4], same(a[:, :4]), False
    if name == "nox":
        parts = [read(folder, "551.zip", f"gt_{y}.csv") for y in range(2011, 2016)]
        h = parts[0][0]
        a = np.array([v for _, r in parts for v in r], float)
        year = np.repeat(np.arange(5), [len(r) for _, r in parts])
        return a[:, :h.index("CO")], a[:, h.index("NOX")], year, True
    if name == "superconductor":
        _, r = read(folder, "464.zip", "train.csv")
        _, m = read(folder, "464.zip", "unique_m.csv")
        a = np.array(r, float)
        return a[:, :-1], a[:, -1], same(np.array([v[:-2] for v in m], float) > 0), False
    if name == "proteina":
        _, r = read(folder, "265.zip", "CASP.csv")
        a = np.array(r, float)
        return a[:, 1:], a[:, 0], same(a[:, 1:]), False
    rng = np.random.default_rng(72)
    x = rng.uniform(-1, 1, (12000, 12))
    if name == "control_red":
        y = np.sin(3 * x @ rng.standard_normal((12, 4)) / 2).sum(1)
    else:
        y = (x[:, 0] > 0.3) * 2.0 + (x[:, 1] > -0.2) * (x[:, 2] > 0.1) * 3 - (x[:, 3] > 0.5) * (x[:, 4] < 0)
    return x, y + 0.05 * y.std() * rng.standard_normal(len(y)), np.arange(len(y)), False


def same(a):
    return np.unique(a, axis=0, return_inverse=True)[1].ravel()


def split(group, temporal, seed):
    """Los grupos no cruzan nunca train, validación y test. En paneles temporales el test es el futuro."""
    rng = np.random.default_rng(7210 + seed)
    ids = np.unique(group)
    rank = np.empty(ids.max() + 1, int)
    rank[ids] = np.arange(len(ids)) if temporal else rng.permutation(len(ids))
    r = rank[group]

    def cut(idx, share):
        s = np.sort(r[idx])
        edge = s[int((1 - share) * len(s))]
        return idx[r[idx] < edge], idx[r[idx] >= edge]

    pool, test = cut(np.arange(len(group)), 0.3)
    fit, val = cut(pool, 0.2)
    return (rng.choice(fit, min(6400, len(fit)), replace=False), rng.choice(val, min(1600, len(val)), replace=False), test)


def dictionary(x, mu, sd):
    z = np.clip((x - mu) / sd, -10, 10)
    p = z.shape[1]
    out = [z[:, i] * z[:, j] for i, j in combinations_with_replacement(range(p), 2)]
    if p <= 21:
        out += [z[:, i] * z[:, j] * z[:, k] for i, j, k in combinations_with_replacement(range(p), 3)]
        t = np.hstack([np.sin(x), np.cos(x)])
        out += [t[:, i] * t[:, j] for i, j in combinations_with_replacement(range(2 * p), 2)]
        return np.column_stack([z, t, *out])
    return np.column_stack([z, *out])


def symbolic(a, y, size):
    """Selección voraz: cada ronda añade los 5 términos más correlacionados con el residuo y reajusta."""
    mu, sd = a.mean(0), a.std(0)
    sd[sd < 1e-9] = np.inf
    g = (a - mu) / sd
    chosen, res = [], y - y.mean()
    while len(chosen) < size:
        c = np.abs(g.T @ res)
        c[chosen] = -1
        chosen += np.argsort(-c)[:5].tolist()
        s = g[:, chosen]
        w = np.linalg.solve(s.T @ s + 1e-3 * np.eye(len(chosen)), s.T @ (y - y.mean()))
        res = y - y.mean() - s @ w
    return lambda b: y.mean() + ((b[:, chosen] - mu[chosen]) / sd[chosen]) @ w


GRID = {"red": [(h, a) for h in (64, 128) for a in (1e-4, 1e-2)], "tabla": [1, 5, 20], "lineal": [0.1, 10.0, 1000.0],
        "cuadratica": [0.1, 10.0, 1000.0], "arboles": [(n, d) for n in (300, 1000) for d in (4, 8)],
        "simbolica": [25, 75, 200]}


def train(arm, cfg, x, y, seed):
    """Ajusta una configuración y devuelve su predictor. Solo recibe filas de ajuste."""
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.neural_network import MLPRegressor
    from xgboost import XGBRegressor
    mu, sd = x.mean(0), x.std(0)
    sd[sd < 1e-12] = 1
    my, sy = y.mean(), y.std()
    t = (y - my) / sy
    std = lambda v: np.clip((v - mu) / sd, -10, 10)
    z = std(x)

    if arm in ("lineal", "cuadratica"):
        i, j = np.triu_indices(z.shape[1])
        expand = (lambda v: np.hstack([std(v), std(v)[:, i] * std(v)[:, j]])) if arm == "cuadratica" else std
        a = expand(x)
        c = a.mean(0)
        w = np.linalg.solve((a - c).T @ (a - c) + cfg * np.eye(a.shape[1]), (a - c).T @ t)
        return lambda v: my + sy * ((expand(v) - c) @ w)
    if arm == "simbolica":
        f = symbolic(dictionary(x, mu, sd), t, cfg)
        return lambda v: my + sy * np.concatenate([f(dictionary(b, mu, sd)) for b in np.array_split(v, len(v) // 2000 + 1)])
    if arm == "red":
        m = MLPRegressor(hidden_layer_sizes=(cfg[0], cfg[0]), alpha=cfg[1], max_iter=200, random_state=seed)
    elif arm == "tabla":
        m = KNeighborsRegressor(cfg, weights="distance")
    else:
        m = XGBRegressor(n_estimators=cfg[0], max_depth=cfg[1], learning_rate=0.05, subsample=0.8, tree_method="hist",
                         n_jobs=1, random_state=seed)
    m.fit(z, t)
    return lambda v: my + sy * np.concatenate([m.predict(std(b)) for b in np.array_split(v, len(v) // 2000 + 1)])


def untrained(x, y, xt, yt, width, runs=100):
    """Misma arquitectura, cero pasos, sin ajustar nada salvo la escala. R2 de cada inicialización."""
    mu, sd = x.mean(0), x.std(0)
    sd[sd < 1e-12] = 1
    z = np.clip((xt - mu) / sd, -10, 10)
    rng, out = np.random.default_rng(7290), []
    for _ in range(runs):
        h = z
        for n in (width, width, 1):
            lim = np.sqrt(6 / (h.shape[1] + n))
            h = h @ rng.uniform(-lim, lim, (h.shape[1], n)) + rng.uniform(-lim, lim, n)
            h = np.maximum(h, 0) if n != 1 else h
        out.append(1 - np.mean((y.mean() + y.std() * h[:, 0] - yt) ** 2) / yt.var())
    return out


def job(args):
    name, seed, folder, dest = args
    warnings.filterwarnings("ignore")
    x, y, group, temporal = panel(name, folder)
    fit, val, test = split(group, temporal, seed)
    both = np.r_[fit, val]
    row, preds = {"panel": name, "seed": seed, "n": [len(fit), len(val), len(test)], "arms": {}}, {}
    for arm in ARMS:
        t0 = time.process_time()
        loss = [float(np.sqrt(np.mean((train(arm, c, x[fit], y[fit], seed)(x[val]) - y[val]) ** 2))) for c in GRID[arm]]
        best = GRID[arm][int(np.argmin(loss))]
        preds[arm] = train(arm, best, x[both], y[both], seed)(x[test])
        row["arms"][arm] = {"config": best, "val": loss, "rmse": float(np.sqrt(np.mean((preds[arm] - y[test]) ** 2))),
                            "cpu": time.process_time() - t0}
    row["cero"] = untrained(x[both], y[both], x[test], y[test], row["arms"]["red"]["config"][0])
    Path(dest, f"{name}-{seed}.json").write_text(json.dumps(row))
    np.savez_compressed(Path(dest, f"{name}-{seed}.npz"), fit=fit, val=val, test=test,
                        **{k: v.astype("f4") for k, v in preds.items()})
    return name, seed, {k: round(v["rmse"], 4) for k, v in row["arms"].items()}, round(sum(v["cpu"] for v in row["arms"].values()), 1)


if __name__ == "__main__":
    data, dest = sys.argv[1], Path(sys.argv[2])
    names = sys.argv[4].split(",") if len(sys.argv) > 4 else CONTROLS + REAL
    dest.mkdir(parents=True)
    jobs = [(p, s, data, str(dest)) for p in names for s in range(10)]
    with ProcessPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else None) as pool:
        for r in pool.map(job, jobs):
            print(*r, flush=True)
