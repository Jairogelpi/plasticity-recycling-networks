"""Exploratorio, posterior a ver los resultados de INV-73. No es confirmatorio.
1) ¿Cuántos aciertos no usan ninguna demostración? 2) Cotas en aritmética racional exacta.
3) Con margen certificado en vez de óptimo exacto, ¿gana la biblioteca a HiGHS con el mismo margen?
Uso: python explore_inv73.py DATOS RESULTADOS"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from run_inv73 import FAMILIES, KNN, LIB, TEST, Leaves, gap_ok, solver, task_solve, upper

EPS = (0.001, 0.01, 0.02, 0.05)


def exact_bound(P, c, b):
    A = [[(j, F(v)) for j, v in enumerate(r) if v] for r in P.A.tolist()]; best = None
    for lo, hi, y in zip(c['lo'].tolist(), c['hi'].tolist(), c['Y'].tolist()):
        l, u = [F(v) for v in P.l.tolist()], [F(v) for v in P.u.tolist()]
        for k, j in enumerate(P.ints.tolist()): l[j], u[j] = F(lo[k]), F(hi[k])
        d = [F(v) for v in P.c.tolist()]; t = F(0)
        for i, yi in enumerate(y):
            if yi:
                q = F(yi); t += q * F(float(b[i]))
                for j, v in A[i]: d[j] -= q * v
        t += sum(min(dj * lj, dj * uj) for dj, lj, uj in zip(d, l, u)); best = t if best is None else min(best, t)
    return float(best)


def highs_gap(a):
    P, b, e = a; h = solver(P, b, True); h.setOptionValue('mip_rel_gap', e); t = time.perf_counter(); h.run(); return time.perf_counter() - t


def library(a):
    P, b, lib, B = a; t = time.perf_counter(); order = np.argsort(np.abs(B - b).sum(1))[:KNN]
    lb = max(float((s['cert']['Y'] @ b + s['cert']['k']).min()) for s in lib if s['cert']); L = Leaves(P, b); ub = min(upper(P, L, lib[j]['x']) for j in order)
    t = time.perf_counter() - t; root = L.lp(P.l[P.ints], P.u[P.ints])[0]; return ub, lb, root, t


if __name__ == '__main__':
    data, dest = Path(sys.argv[1]), Path(sys.argv[2]); out = {}
    with ProcessPoolExecutor(5) as ex:
        for name, make in FAMILIES.items():
            P = make(data); J = json.loads((dest / f'{name}.json').read_text()); S = list(ex.map(task_solve, [(P, b) for b in P.B[:LIB + TEST]])); lib, test = S[:LIB], S[LIB:]; B = P.B[LIB:LIB + TEST]
            G = list(ex.map(library, [(P, b, lib, P.B[:LIB]) for b in B])); opt = np.array([s['opt'] for s in test]); ub, lb, root, tl = map(np.array, zip(*G))
            hit = np.array([any(r['cover']) for r in J['runs']]); triv = np.array([gap_ok(o, r) for o, r in zip(opt, root)])
            E = [(i, exact_bound(P, s['cert'], B[i])) for i, s in enumerate(test) if s['cert'] and len(s['cert']['k']) <= 800][:8]
            g = (ub - lb) / np.maximum(1, np.abs(ub)); true = (ub - opt) / np.maximum(1, np.abs(opt)); rows = {}
            for e in EPS:
                th = np.array(list(ex.map(highs_gap, [(P, b, e) for b in B]))); ok = g <= e
                rows[e] = dict(library_ok=float(ok.mean()), highs_median_s=float(np.median(th)), library_median_s=float(np.median(tl)), speedup_with_fallback=float(th.sum() / (tl.sum() + th[~ok].sum())))
            out[name] = dict(hits=int(hit.sum()), hits_without_any_proof=int((hit & triv).sum()), root_alone=int(triv.sum()), exact_checked=len(E), exact_above_optimum=int(sum(v > opt[i] + 1e-6 * max(1, abs(opt[i])) for i, v in E)), exact_max_rel_shortfall=float(max([(opt[i] - v) / max(1, abs(opt[i])) for i, v in E] or [0])), reused_solution_true_gap_median=float(np.median(true)), certified_gap_median=float(np.median(g)), margins=rows)
            print(name, json.dumps(out[name], indent=1), flush=True)
    (dest / 'exploratory.json').write_text(json.dumps(out, indent=1))
