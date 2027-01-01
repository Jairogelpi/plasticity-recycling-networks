"""INV-71: bases con y sin red bajo la misma biblioteca, y sistemas sin biblioteca.

Uso: python run71.py DATOS SALIDA [procesos]. Ver research/INV-71/PREREGISTRATION.md.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import io
import json
import math
import sys
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments/inv61_budget"), str(Path(__file__).parent)]
import coverage
from runtime import pack_tree, read_tree

from architecture.cprn_x_engine import CPRNXEngine
from architecture.library.online_library import OnlineResidualLibrary
from architecture.verifier.exact_rational_verifier import exact_verify_cprnx_file

PANELS = {"seoul": (coverage.seoul, "560.zip", 1, "Rented Bike Count"),
          "metro": (coverage.metro, "492.zip", 8, "traffic_volume"),
          "tetouan": (coverage.tetouan, "849.zip", 6, "Zone 1")}
CAP, FIT_ROWS, TAUS = 65536, 3000, (200, 100, 350)
GRID = {"N": [(h, e) for h in (4, 8) for e in (200, 400)], "R": [0.01, 0.1, 1.0, 10.0], "D": [0.01, 0.1, 1.0, 10.0],
        "X": [(t, d) for t in (50, 200) for d in (3, 6)], "M": [0, 3, 10, 30], "K": [None],
        "P": [(h, a) for h in (16, 64) for a in (1e-4, 1e-2)]}
CANDIDATES = ("N", "R", "D", "X", "M", "K")  # orden de desempate de B*
CODES = 25 * 2 * 2 * 24


def code(hour, off, temp, wet):
    band = math.floor(temp / 5) + 10
    if not 0 <= band < 25:
        raise ValueError(f"temperatura fuera del catálogo: {temp}")
    return ((band * 2 + wet) * 2 + off) * 24 + hour


def features():
    c = np.arange(CODES)
    hour, off, wet, band = c % 24, c // 24 % 2, c // 48 % 2, c // 96 - 10
    temp = np.clip(2 * (band * 5 + 2.5 + 30) / 75 - 1, -1, 1)
    a = 2 * np.pi * hour / 24
    return np.column_stack([np.sin(a), np.cos(a), 2 * off - 1, temp, 2 * wet - 1]).astype(np.float32)


F = features()


def panel(name, folder):
    read, file, col, title = PANELS[name]
    coverage.table(Path(folder) / file, {col: title})
    rows = sorted(read(Path(folder) / file), key=lambda r: r[0])
    month = np.array([r[0].year * 12 + r[0].month for r in rows])
    cell = np.array([code(r[0].hour, int(r[1]), r[2], int(r[3])) for r in rows])
    y = np.array([round(1000 * math.log1p(float(r[4][col].strip()))) for r in rows])
    return split(month, cell, y)


def split(month, cell, y):
    """Separa train y test por meses y marca la consulta: primera observación de cada celda en el mes."""
    cut = month[len(month) // 2]
    tr = month < cut
    m, c, v = month[~tr], cell[~tr], y[~tr]
    _, first = np.unique(m * CODES + c, return_index=True)
    ask = np.zeros(len(m), bool)
    ask[first] = True
    return {"tr_cell": cell[tr], "tr_y": y[tr], "month": m, "cell": c, "y": v, "ask": ask}


# --- Bases: cada ajuste devuelve una tabla entera sobre el catálogo ---

class Means:
    """Media por celda encogida hacia hora × no laborable y después hacia la media global."""

    def __init__(self, k, cells, y):
        self.k = k
        self.s, self.n = np.zeros(CODES), np.zeros(CODES)
        self.hs, self.hn = np.zeros(48), np.zeros(48)
        self.gs = self.gn = 0.0
        for c, v in zip(cells, y):
            self.add(c, v)

    def add(self, c, v):
        self.s[c] += v; self.n[c] += 1
        self.hs[c % 48] += v; self.hn[c % 48] += 1
        self.gs += v; self.gn += 1

    def at(self, c):
        h, mean = c % 48, self.gs / self.gn
        if self.hn[h] + self.k:
            mean = (self.hs[h] + self.k * mean) / (self.hn[h] + self.k)
        if self.n[c] + self.k:
            mean = (self.s[c] + self.k * mean) / (self.n[c] + self.k)
        return int(np.rint(mean))

    def bytes(self):
        return 8 * int((self.n > 0).sum()) + 8 * 48 + 8


def quadratic(x):
    i, j = np.triu_indices(x.shape[1])
    return np.hstack([x, x[:, i] * x[:, j]])


def fit(kind, cfg, cells, y, seed, keep=None):
    """Devuelve (tabla, bytes, detalles). Nunca recibe datos de test."""
    if kind == "K":
        return np.full(CODES, int(np.rint(y.mean()))), 4, {}
    if kind == "M":
        m = Means(cfg, cells, y)
        return np.array([m.at(c) for c in range(CODES)]), m.bytes(), {}
    mu, sd = float(y.mean()), float(y.std()) or 1.0
    x, z = F[cells], ((y - mu) / sd).astype(np.float32)
    info = {}
    if kind in "RD":
        g = quadratic if kind == "D" else (lambda v: v)
        a = np.hstack([g(x), np.ones((len(x), 1))]).astype(float)
        reg = cfg * np.eye(a.shape[1]); reg[-1, -1] = 0
        w = np.linalg.solve(a.T @ a + reg, a.T @ z).astype(np.float32)
        pred, size = np.hstack([g(F), np.ones((CODES, 1))]) @ w, 4 * len(w) + 8
    elif kind == "X":
        pred, size = trees(cfg, x, z, seed)
    elif kind == "P":
        from sklearn.neural_network import MLPRegressor
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            net = MLPRegressor(hidden_layer_sizes=(cfg[0],), alpha=cfg[1], max_iter=500, random_state=seed).fit(x, z)
        pred, size = net.predict(F), 4 * sum(v.size for v in net.coefs_ + net.intercepts_) + 8
    else:
        pred, size, info = engine(kind, cfg, x, z, seed, keep)
        if pred is None:  # sin certificado: cuenta como constante, sin reintentos
            return fit("K", None, cells, y, seed)[:2] + (info,)
    return np.rint(np.asarray(pred, float) * sd + mu).astype(int), size, info


def trees(cfg, x, z, seed):
    import xgboost as xgb
    model = xgb.XGBRegressor(n_estimators=cfg[0], max_depth=cfg[1], learning_rate=0.1, tree_method="hist",
                             base_score=0.0, n_jobs=1, random_state=seed).fit(x, z)
    body = [pack_tree(json.loads(t)) for t in model.get_booster().get_dump(dump_format="json")]
    pred = sum(read_tree(io.BytesIO(b), F) for b in body) + np.zeros(CODES)
    return pred, sum(map(len, body)) + 8


def engine(kind, cfg, x, z, seed, keep):
    eng = CPRNXEngine(raw_dim=5, max_refs=2, max_hidden=cfg[0], enable_cycle2_reorg=False,
                      enable_neural_training=kind == "N", seed=seed)
    out = eng.learn_task(0, x, z.reshape(-1, 1), epochs=cfg[1] if kind == "N" else 0, is_base_hint=True)
    info = {"status": out["status"], "width": out.get("chosen_width"), "neg_checks": eng.neg_checks,
            "false_accepts": eng.neg_false_accepts, "certified": 0 in eng.library}
    if not info["certified"]:
        return None, 0, info
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(keep) if keep else Path(tmp) / "a.cprnx"
        size = eng.save_full_binary_state(path)
        before = eng.predict(0, F)
        eng.wipe_all_active_neural_weights()
        back = CPRNXEngine.load_full_binary_state(path)
        pred = back.predict(0, F).reshape(-1)
        info["reload_ok"] = bool(np.array_equal(before.reshape(-1), pred))
        info["verified"] = bool(back.verify_saved_file_independent(path)["all_passed"]
                                and exact_verify_cprnx_file(path, eng.max_total_eps)["all_exact_passed"])
    return pred, size + 8, info


# --- Servicio mes a mes ---

def months(d):
    for m in np.unique(d["month"]):
        idx = np.flatnonzero(d["month"] == m)
        yield idx[d["ask"][idx]], idx[~d["ask"][idx]]


def with_library(d, table, base_bytes, tau, trace=None):
    base = [int(v) for v in table]
    lib = OnlineResidualLibrary(base.__getitem__, tau)
    pred, labels, blocked = np.zeros(len(d["y"]), int), [], 0
    plan = list(months(d))
    for k, (asked, scored) in enumerate(plan):
        consult = {int(d["cell"][i]): int(d["y"][i]) for i in asked}
        labels.append(sum(c in consult for c in lib.known))
        lib.start(lambda c: consult.get(c, base[c]))
        known, uses, left = set(lib.known), [], len(plan) - k
        fixed = base_bytes + 20 + sum(4 + 8 * len(r) for r in lib.rows) + 4 * left
        for i in scored:
            c, v = int(d["cell"][i]), int(d["y"][i])
            pred[i] = lib.predict(c)
            if c not in known and abs(v - base[c]) > tau and fixed + (len(known) + 1) * (4 + 8 * left) > CAP:
                blocked += 1
                continue
            uses.append((c, v))
            if lib.observe(c, v):
                known.add(c)
        lib.commit()
        if trace is not None:
            trace.append({"ask": consult, "uses": uses})
    return pred, labels, {"bytes": base_bytes + len(lib.to_bytes()), "base_bytes": int(base_bytes), "known": len(lib.known), "blocked": blocked,
                          "mistakes": lib.mistakes, "lib": lib}


def without_library(d, step):
    """`step(mes)` abre cada mes y devuelve (predecir, aprender). Nunca ve la consulta."""
    pred = np.zeros(len(d["y"]), int)
    for k, (_, scored) in enumerate(months(d)):
        predict, learn = step(k)
        for i in scored:
            c = int(d["cell"][i])
            pred[i] = predict(c)
            learn(c, int(d["y"][i]))
    return pred


def run_g(d, cfg, cells, y, seed):
    """Árboles reentrenados cada mes sobre una muestra uniforme (reservorio) de train y lo recibido."""
    rng = np.random.default_rng(7200 + seed)
    rc, ry, total, sizes = cells.copy(), y.copy(), len(d["tr_y"]), []

    def learn(c, v):
        nonlocal total
        total += 1
        j = int(rng.integers(total))
        if j < len(rc):
            rc[j], ry[j] = c, v

    def step(_):
        table, size, _ = fit("X", cfg, rc, ry, seed)
        sizes.append(size)
        return table.__getitem__, learn

    return without_library(d, step), max(sizes) + 8 * len(rc)


def run_o(d, k, cells, y):
    m = Means(k, cells, y)
    return without_library(d, lambda _: (m.at, m.add)), m.bytes()


def run_u(d, table, size):
    last = {}
    pred = without_library(d, lambda _: (lambda c: last.get(c, int(table[c])), last.__setitem__))
    return pred, size + 8 * len(last)


def evaluate(d, seed, taus=TAUS, keep=None):
    rng = np.random.default_rng(7100 + seed)
    pick = np.sort(rng.choice(len(d["tr_y"]), min(FIT_ROWS, len(d["tr_y"])), replace=False))
    cells, y = d["tr_cell"][pick], d["tr_y"][pick]
    n = len(y) - len(y) // 5
    score = ~d["ask"]
    yt, seen = d["y"], np.isin(d["cell"], d["tr_cell"])
    plan = [s for _, s in months(d)]
    val, val_cpu = {}, {}
    for kind, grid in GRID.items():
        t0 = time.process_time()
        val[kind] = [fit(kind, g, cells[:n], y[:n], seed)[0][cells[n:]] for g in grid]
        val_cpu[kind] = time.process_time() - t0
    cache, out, tables, preds, traces = {}, {}, {}, {}, []

    def final(kind, cfg):
        if (kind, cfg) not in cache:
            t0 = time.process_time()
            path = keep if kind == "N" and keep and not any(k[0] == "N" for k in cache) else None
            cache[kind, cfg] = fit(kind, cfg, cells, y, seed, path) + (time.process_time() - t0,)
        return cache[kind, cfg]

    for tau in taus:
        res, choice, loss = {}, {}, {}
        for kind, vs in val.items():
            fails = [int((np.abs(v - y[n:]) > tau).sum()) for v in vs]
            best = int(np.argmin(fails))
            choice[kind], loss[kind] = GRID[kind][best], fails[best]
        star = min(CANDIDATES, key=lambda k: (loss[k], CANDIDATES.index(k)))

        def add(arm, pred, labels, size, cpu, **extra):
            bad = (np.abs(pred - yt) > tau) & score
            res[arm] = {"fails": [int(bad[s].sum()) for s in plan], "labels": labels or [0] * len(plan),
                        "fails_new_cells": int((bad & ~seen).sum()), "bytes": size, "cpu": cpu, **extra}
            if tau == taus[0]:
                preds[arm] = pred

        for kind in (*GRID, "Z"):
            cfg = choice["N" if kind == "Z" else kind]
            table, size, info, cpu = final(kind, cfg)
            t0 = time.process_time()
            main = kind == "N" and tau == taus[0]
            pred, labels, stat = with_library(d, table, size, tau, traces if main else None)
            stat.pop("lib")
            total = stat.pop("bytes")
            base = table[d["cell"]]
            resid = ((base - yt)[score] ** 2).sum() / ((yt[score] - yt[score].mean()) ** 2).sum()
            add(f"{kind}+lib", pred, labels, total, cpu + val_cpu.get(kind, val_cpu["N"]) + time.process_time() - t0,
                config=cfg, base_r2=float(1 - resid), S=int(len(np.unique(d["cell"][np.abs(base - yt) > tau]))),
                **stat, **info)
            if tau == taus[0]:
                tables[kind] = table
        table, size, _, cpu = final(star, choice[star])
        add("F", table[d["cell"]], None, size, cpu + val_cpu[star], base=star)
        t0 = time.process_time()
        pred, size = run_g(d, choice["X"], cells, y, seed)
        add("G", pred, None, size, val_cpu["X"] + time.process_time() - t0, config=choice["X"])
        t0 = time.process_time()
        pred, size = run_o(d, choice["M"], cells, y)
        add("O", pred, None, size, val_cpu["M"] + time.process_time() - t0, config=choice["M"])
        table, size, _, cpu = final("M", choice["M"])
        t0 = time.process_time()
        pred, size = run_u(d, table, size)
        add("U", pred, None, size, cpu + val_cpu["M"] + time.process_time() - t0)
        out[str(tau)] = {"star": star, "validation": loss, "scored": [len(s) for s in plan], "arms": res}
    return out, tables, preds, traces


def job(args):
    name, seed, folder, dest = args
    d = panel(name, folder)
    dest = Path(dest)
    res, tables, preds, trace = evaluate(d, seed, keep=dest / f"{name}-{seed}.cprnx")
    leak = None
    if seed == 0:  # cambiar el futuro no puede cambiar el pasado
        late = d["month"] >= np.unique(d["month"])[len(np.unique(d["month"])) // 2]
        other = evaluate({**d, "y": np.where(late, d["y"] + 1500, d["y"])}, seed, taus=TAUS[:1])[2]
        leak = all(np.array_equal(preds[a][~late], other[a][~late]) for a in preds)
        (dest / f"{name}-trace.json").write_text(json.dumps([{"ask": list(t["ask"].items()), "uses": t["uses"]} for t in trace]))
    (dest / f"{name}-{seed}.json").write_text(json.dumps({"panel": name, "seed": seed, "no_leak": leak, "tau": res}))
    np.savez_compressed(dest / f"{name}-{seed}.npz", month=d["month"], cell=d["cell"], y=d["y"], ask=d["ask"],
                        **{f"base_{k}": v for k, v in tables.items()}, **{f"pred_{k}": v for k, v in preds.items()})
    return name, seed


if __name__ == "__main__":
    data, dest = sys.argv[1], Path(sys.argv[2])
    dest.mkdir(parents=True)
    jobs = [(p, s, data, str(dest)) for p in ("tetouan", "metro", "seoul") for s in range(10)]
    t = time.time()
    with ProcessPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else None) as pool:
        for done in pool.map(job, jobs):
            print(*done, round(time.time() - t, 1), flush=True)
