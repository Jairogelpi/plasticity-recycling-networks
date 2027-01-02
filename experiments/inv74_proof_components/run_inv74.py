"""INV-74. Techo de componer demostraciones nuevas con piezas (vectores duales) de días anteriores.

Al oráculo se le regalan la solución óptima, la estructura de la demostración y la mejor pieza de cada hoja.
Solo paga comprobar y resolver los problemas lineales de las hojas que ninguna pieza cierra.
Uso: python run_inv74.py DATOS SALIDA [--pilot]"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'inv73_proof_reuse')]
from cover import check_cover
from run_inv73 import FAMILIES, TOL, Leaves, gap_ok, task_solve, upper

POOL = {}


def load(path):
    z = np.load(path); POOL.update({k: z[k] for k in z.files})


def corrected(a):
    P, s = a; c = s['cert']
    if c is None: return None
    l, u = P.l[P.ints], P.u[P.ints]; ok = check_cover(l, u, c['lo'], c['hi'], c['Y']); rej = []
    if len(c['lo']) > 1:
        out = {k: c[k].copy() for k in ('lo', 'hi')}; shift = u[0] - l[0] + 1
        out['lo'][0][0] += shift; out['hi'][0][0] += shift
        rej = [not check_cover(l, u, out['lo'], out['hi'], c['Y']), not check_cover(l, u, c['lo'][1:], c['hi'][1:], c['Y'][1:]), not check_cover(l, u, c['lo'], c['hi'], c['Y'] - 1)]
    return ok, rej


def compose(a):
    P, b, own, B = a; opt = own['opt']; c = own['cert']; L = Leaves(P, b); R = dict(C=own['t'], proved=c is not None, trivial=bool(gap_ok(opt, L.lp(P.l[P.ints], P.u[P.ints])[0])))
    if c is None: return R
    base = POOL['Y'] @ b + POOL['k']; D = POOL['D']; near = POOL['day'] == int(np.argmin(np.abs(B - b).sum(1)))
    goal = opt - TOL * max(1, abs(opt)); best, simple = [], []
    for lo, hi in zip(c['lo'], c['hi']):
        v = base + np.minimum(D * lo, D * hi).sum(1); best.append(v.max()); simple.append(v[near].max() if near.any() else -np.inf)
    best, simple = np.array(best), np.array(simple)
    lps = np.array([0.0] * len(best))
    for k, (lo, hi) in enumerate(zip(c['lo'], c['hi'])):
        t = time.perf_counter(); v = L.lp(lo, hi)[0]; lps[k] = time.perf_counter() - t
        R['unsound'] = R.get('unsound', 0) + int(best[k] > v + TOL * max(1, abs(v)))
    t = time.perf_counter(); (c['Y'] @ b + c['k']).min(); upper(P, L, own['x']); R['verify'] = time.perf_counter() - t
    o, s = best >= goal, simple >= goal
    R.update(leaves=len(best), closed=int(o.sum()), closed_simple=int(s.sum()), lp_all=float(lps.sum()), lp_open=float(lps[~o].sum()), lp_open_simple=float(lps[~s].sum())); return R


def main():
    data, dest = Path(sys.argv[1]), Path(sys.argv[2]); pilot = '--pilot' in sys.argv; dest.mkdir(parents=True, exist_ok=True)
    lib, test = (range(150), range(150, 160)) if pilot else (range(200), range(260, 305))
    for name, make in FAMILIES.items():
        P = make(data); assert len(P.B) >= 305
        with ProcessPoolExecutor(5) as ex: S = dict(zip([*lib, *test], ex.map(task_solve, [(P, P.B[i]) for i in [*lib, *test]])))
        with ProcessPoolExecutor(5) as ex: V = [v for v in ex.map(corrected, [(P, s) for s in S.values()]) if v]
        Y = np.concatenate([S[i]['cert']['Y'] for i in lib if S[i]['cert']]); day = np.concatenate([np.full(len(S[i]['cert']['Y']), i) for i in lib if S[i]['cert']])
        D = P.c - Y @ P.A; cont = np.setdiff1d(np.arange(len(P.c)), P.ints); k = np.minimum(D[:, cont] * P.l[cont], D[:, cont] * P.u[cont]).sum(1)
        np.savez(dest / f'{name}_pool.npz', Y=Y, D=D[:, P.ints], k=k, day=day)
        with ProcessPoolExecutor(4, initializer=load, initargs=(dest / f'{name}_pool.npz',)) as ex: R = list(ex.map(compose, [(P, P.B[i], S[i], P.B[:len(lib)]) for i in test if S[i]['ok']]))
        rej = [x for _, r in V for x in r]
        J = dict(family=name, tests=len(test), pool=len(Y), covers=len(V), covers_ok=sum(bool(o) for o, _ in V), controls=len(rej), rejected=sum(map(bool, rej)), runs=R)
        (dest / f'{name}.json').write_text(json.dumps(J)); (dest / f'{name}_pool.npz').unlink(); print(name, 'hecho', len(Y), flush=True)


if __name__ == '__main__': main()
