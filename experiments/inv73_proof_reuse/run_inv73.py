"""INV-73. ¿Cuánto cálculo puede ahorrar reutilizar demostraciones de optimalidad?

Mide el techo con oráculos antes de entrenar ninguna red. Una demostración es la partición final de una
ramificación y acotación: por hoja, sus límites y un vector dual y >= 0. Para cualquier demanda b,
y*b + sum_j min(d_j*l_j, d_j*u_j), con d = c - A'y, es una cota inferior válida.
Uso: python run_inv73.py DATOS SALIDA [--pilot]
"""
import csv, io, json, math, sys, time, zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import highspy
import numpy as np

TOL, LIB, TEST, CAP, KNN = 1e-6, 200, 60, 4000, 5
INF = highspy.kHighsInf


class Problem:
    """min c x, A x >= b, l <= x <= u, algunas enteras. Solo cambia b."""
    def __init__(s, name):
        s.name, s.c, s.l, s.u, s.z, s.rows, s.B = name, [], [], [], [], [], None
    def var(s, c, u, z=False, l=0.0):
        s.c.append(float(c)); s.l.append(float(l)); s.u.append(float(u)); s.z.append(z); return len(s.c) - 1
    def row(s, coef):
        s.rows.append(coef); return len(s.rows) - 1
    def close(s, B):
        s.c, s.l, s.u, s.z = np.array(s.c), np.array(s.l), np.array(s.u), np.array(s.z)
        s.A = np.zeros((len(s.rows), len(s.c)))
        for i, r in enumerate(s.rows):
            for j, v in r.items(): s.A[i, j] += v
        s.ints = np.flatnonzero(s.z); s.B = np.asarray(B, float); assert s.B.shape[1] == len(s.rows); return s


def retail(data):
    import openpyxl
    wb = openpyxl.load_workbook(io.BytesIO(zipfile.ZipFile(data / '352.zip').read('Online Retail.xlsx')), read_only=True)
    day, price = {}, {}
    for k, (inv, code, _, q, t, p, *_r) in enumerate(wb.worksheets[0].iter_rows(values_only=True)):
        if k == 0 or not isinstance(q, (int, float)) or q <= 0 or not p or p <= 0: continue
        d = day.setdefault(t.date(), {}); d[str(code)] = d.get(str(code), 0) + q
        price.setdefault(str(code), []).append((t.date(), p))
    days = sorted(day); lib = days[:LIB]; last = lib[-1]
    avg = lambda c: float(np.mean([p for d, p in price[c] if d <= last] or [0]))
    rev = {}
    for d in lib:
        for c, q in day[d].items(): rev[c] = rev.get(c, 0) + q
    top = sorted(rev, key=lambda c: (-rev[c] * avg(c), c))[:25]
    D = np.array([[day[d].get(c, 0) for c in top] for d in days], float); M = np.maximum(D[:LIB].max(0), 1); pr = np.array([avg(c) for c in top])
    P = Problem('pedidos'); n = len(top)
    x = [P.var(0, M[i]) for i in range(n)]; s = [P.var(0.15 * pr[i] * D[:LIB, i].mean(), 1, True) for i in range(n)]; w = [P.var(pr[i], 1e6) for i in range(n)]
    for i in range(n): P.row({x[i]: 1, w[i]: 1})
    for i in range(n): P.row({s[i]: M[i], x[i]: -1})
    cap = 0.6 * D[:LIB].sum(1).mean()
    P.row({**{x[i]: -1 for i in range(n)}, **{s[i]: -0.01 * cap for i in range(n)}})
    return P.close(np.hstack([D, np.zeros((len(D), n)), np.full((len(D), 1), -cap)]))


def energy(data):
    rows = list(csv.reader(io.StringIO(zipfile.ZipFile(data / '849.zip').read('Tetuan City power consumption.csv').decode())))[1:]
    load = np.array([sum(float(v) for v in r[-3:]) for r in rows]) / 1000
    T = 12; L = load[:len(load) // 144 * 144].reshape(-1, T, 12).mean(2)
    P = Problem('electricidad'); units = [(40, 15, 20, 90, 300), (30, 10, 24, 70, 200), (25, 8, 29, 55, 120), (20, 6, 35, 40, 80), (15, 4, 44, 25, 40), (10, 2, 58, 12, 15)]
    on = [[P.var(u[3], 1, True) for _ in range(T)] for u in units]; st = [[P.var(u[4], 1) for _ in range(T)] for u in units]
    p = [[P.var(u[2], u[0]) for _ in range(T)] for u in units]; sh = [P.var(500, 1e4) for _ in range(T)]; B = []
    for t in range(T): P.row({**{p[g][t]: 1 for g in range(6)}, sh[t]: 1}); B.append(L[:, t])
    for t in range(T): P.row({**{on[g][t]: units[g][0] for g in range(6)}, sh[t]: 1.1}); B.append(1.1 * L[:, t])
    for g, u in enumerate(units):
        for t in range(T):
            P.row({on[g][t]: u[0], p[g][t]: -1}); P.row({p[g][t]: 1, on[g][t]: -u[1]}); P.row({st[g][t]: 1, on[g][t]: -1, on[g][t - 1]: 1}); B += [np.zeros(len(L))] * 3
    return P.close(np.array(B).T)


def shifts(data):
    rows = list(csv.DictReader(io.StringIO(zipfile.ZipFile(data / '275.zip').read('hour.csv').decode()))); day = {}
    for r in rows: day.setdefault(r['dteday'], np.zeros(24))[int(r['hr'])] = float(r['cnt'])
    D = np.ceil(np.array([day[d] for d in sorted(day)]) / 20)
    P = Problem('turnos'); night = lambda h: 0.25 if h % 24 < 6 or h % 24 >= 22 else 0.0
    full = [[(s + k) % 24 for k in range(9) if k != 4] for s in range(24)]; part = [[(s + k) % 24 for k in range(4)] for s in range(24)]
    f = [P.var(sum(1 + night(h) for h in H), 60, True) for H in full]; q = [P.var(sum(1.2 + night(h) for h in H), 60, True) for H in part]
    w = [P.var(4, 1e3) for _ in range(24)]
    for h in range(24): P.row({**{f[s]: 1 for s in range(24) if h in full[s]}, **{q[s]: 1 for s in range(24) if h in part[s]}, w[h]: 1})
    P.row({**{f[s]: 1.0 for s in range(24)}, **{q[s]: -1.0 for s in range(24)}})
    return P.close(np.hstack([D, np.zeros((len(D), 1))]))


FAMILIES = {'pedidos': retail, 'electricidad': energy, 'turnos': shifts}


def solver(P, b, mip):
    h = highspy.Highs(); h.setOptionValue('output_flag', False); h.setOptionValue('threads', 1)
    lp = highspy.HighsLp(); m, n = P.A.shape
    lp.num_col_, lp.num_row_, lp.col_cost_, lp.col_lower_, lp.col_upper_ = n, m, P.c, P.l, P.u
    lp.row_lower_, lp.row_upper_ = b, np.full(m, INF)
    idx = [np.flatnonzero(r) for r in P.A]
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = np.cumsum([0] + [len(i) for i in idx]); lp.a_matrix_.index_ = np.concatenate(idx); lp.a_matrix_.value_ = np.concatenate([P.A[i, k] for i, k in enumerate(idx)])
    if mip:
        lp.integrality_ = [highspy.HighsVarType.kInteger if z else highspy.HighsVarType.kContinuous for z in P.z]
        h.setOptionValue('mip_rel_gap', 1e-9); h.setOptionValue('mip_abs_gap', 1e-7); h.setOptionValue('time_limit', 60.0)
    else: h.setOptionValue('presolve', 'off')
    h.passModel(lp); return h


def solve(P, b, start=None):
    h = solver(P, b, True)
    if start is not None:
        sol = highspy.HighsSolution(); sol.col_value = list(start); h.setSolution(sol)
    t = time.perf_counter(); h.run(); t = time.perf_counter() - t
    ok = h.getModelStatus() == highspy.HighsModelStatus.kOptimal
    return ok, h.getInfo().objective_function_value, np.array(h.getSolution().col_value), t


class Leaves:
    """Resuelve hojas reutilizando la base del símplex."""
    def __init__(s, P, b): s.P, s.h, s.k, s.idx, s.n = P, solver(P, b, False), len(P.ints), P.ints.astype(np.int32), 0
    def rhs(s, b): s.h.changeRowsBounds(len(b), np.arange(len(b), dtype=np.int32), b, np.full(len(b), INF))
    def lp(s, lo, hi):
        s.h.changeColsBounds(s.k, s.idx, lo.astype(float), hi.astype(float)); s.h.run(); s.n += 1
        if s.h.getModelStatus() != highspy.HighsModelStatus.kOptimal: return INF, None, None
        so = s.h.getSolution(); return s.h.getInfo().objective_function_value, np.array(so.col_value), np.maximum(np.array(so.row_dual), 0)


def gap_ok(ub, lb): return ub - lb <= TOL * max(1.0, abs(ub))


def refine(P, L, opt, roots):
    """Ramifica desde las hojas dadas hasta que toda cota alcance el óptimo."""
    stack, out, n0 = [(lo.copy(), hi.copy()) for lo, hi in roots], [], L.n
    while stack:
        if L.n - n0 > CAP: return None, L.n - n0
        lo, hi = stack.pop(); v, x, y = L.lp(lo, hi)
        if v == INF: return None, L.n - n0
        if gap_ok(opt, v): out.append((lo, hi, y)); continue
        f = x[P.ints]; fr = np.abs(f - np.round(f)); k = int(np.argmax(fr))
        if fr[k] < 1e-7:
            k = int(np.argmax(hi - lo))
            if hi[k] == lo[k]: return None, L.n - n0
            cut = math.floor((lo[k] + hi[k]) / 2)
        else: cut = math.floor(f[k])
        a, c = hi.copy(), lo.copy(); a[k] = cut; c[k] = cut + 1; stack += [(lo, a), (c, hi)]
    return out, L.n - n0


def prove(P, b, opt):
    L = Leaves(P, b); out, n = refine(P, L, opt, [(P.l[P.ints], P.u[P.ints])])
    if out is None: return None, n
    return dict(lo=np.array([o[0] for o in out]), hi=np.array([o[1] for o in out]), Y=np.array([o[2] for o in out])), n


def constants(P, c):
    d = P.c - c['Y'] @ P.A; l = np.tile(P.l, (len(d), 1)); u = np.tile(P.u, (len(d), 1)); l[:, P.ints], u[:, P.ints] = c['lo'], c['hi']
    return np.minimum(d * l, d * u).sum(1)


def check_cover(P, c):
    """Las hojas son disjuntas y suman todo el dominio entero. y >= 0."""
    lo, hi = c['lo'].astype(int), c['hi'].astype(int)
    size = lambda a, b: math.prod(int(q - p + 1) for p, q in zip(a, b))
    if (lo > hi).any() or (c['Y'] < 0).any() or sum(size(a, b) for a, b in zip(lo, hi)) != size(P.l[P.ints], P.u[P.ints]): return False
    return all(not np.all((lo[i] <= hi[i + 1:]) & (lo[i + 1:] <= hi[i]), axis=1).any() for i in range(len(lo) - 1))


def task_solve(a):
    P, b = a; ok, opt, x, t = solve(P, b); cert, n = prove(P, b, opt) if ok else (None, 0)
    if cert is not None: cert['k'] = constants(P, cert); cert['ok'] = check_cover(P, cert)
    return dict(ok=ok, opt=opt, x=x, t=t, cert=cert, lps=n)


def upper(P, L, x):
    z = np.round(x[P.ints]); return L.lp(z, z)[0]


def reaches(L, c, b, opt):
    """¿Certifica esta partición el óptimo, resolviendo de nuevo sus hojas? Empieza por las peores."""
    for k in np.argsort(c['Y'] @ b + c['k']):
        if not gap_ok(opt, c['Y'][k] @ b + c['k'][k]) and not gap_ok(opt, L.lp(c['lo'][k], c['hi'][k])[0]): return False
    return True


def task_test(a):
    P, b, own, lib, B = a; opt = own['opt']; L = Leaves(P, b); order = np.argsort(np.abs(B - b).sum(1)); R = {}
    R['C'] = own['t']; R['lps'] = own['lps']; R['proved'] = own['cert'] is not None
    ok, v, _, t = solve(P, b, lib[order[0]]['x']); R['warm'] = t
    ok, v, _, t = solve(P, b, own['x']); R['given'] = t
    if R['proved']:
        t = time.perf_counter(); lb = (own['cert']['Y'] @ b + own['cert']['k']).min(); ub = upper(P, L, own['x']); R['verify'] = time.perf_counter() - t; R['self'] = bool(gap_ok(ub, lb)); R['leaves'] = len(own['cert']['k'])
    ub = np.array([upper(P, L, s['x']) for s in lib]); R['same_x'] = [bool(gap_ok(v, opt)) for v in ub]
    lb = np.array([(s['cert']['Y'] @ b + s['cert']['k']).min() if s['cert'] else -INF for s in lib])
    R['unsound'] = int((lb > opt + TOL * max(1, abs(opt))).sum()); R['stored'] = [bool(gap_ok(opt, v)) for v in lb]
    R['cover'] = [bool(s['cert'] is not None and (R['stored'][j] or reaches(L, s['cert'], b, opt))) for j, s in enumerate(lib)]
    R['gap'] = float((ub.min() - lb.max()) / max(1, abs(opt))); R['order'] = order.tolist()
    best = {}
    for name, j in (('near', next((int(j) for j in order if lib[j]['cert']), None)), ('oracle', int(np.argmax(lb)))):
        if j is None or lib[j]['cert'] is None: best[name] = None; continue
        c = lib[j]['cert']; out, n = refine(P, L, opt, list(zip(c['lo'], c['hi']))); best[name] = n if out is not None else None
    R['partial'] = best; return R


def negative_controls(P, lib):
    out = []
    for s in [s for s in lib if s['cert'] and len(s['cert']['k']) > 1][:10]:
        c = s['cert']; drop = {k: c[k][1:] for k in ('lo', 'hi', 'Y')}; neg = dict(lo=c['lo'], hi=c['hi'], Y=c['Y'] - 1.0); dup = {k: np.concatenate([c[k], c[k][:1]]) for k in ('lo', 'hi', 'Y')}
        out += [not check_cover(P, d) for d in (drop, neg, dup)]
    return dict(n=len(out), rejected=int(sum(out)))


def main():
    data, dest = Path(sys.argv[1]), Path(sys.argv[2]); pilot = '--pilot' in sys.argv; dest.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(5) as ex:
        for name, make in FAMILIES.items():
            P = make(data); n = 12 if pilot else LIB + TEST; assert len(P.B) >= LIB + TEST
            S = list(ex.map(task_solve, [(P, b) for b in P.B[:n]])); lib, test = (S[:9], S[9:]) if pilot else (S[:LIB], S[LIB:])
            if pilot:
                print(name, P.A.shape, 'enteras', len(P.ints), 'ok', sum(s['ok'] for s in S), 'C', np.round([s['t'] for s in S], 3).tolist(), 'hojas', [len(s['cert']['k']) if s['cert'] else None for s in S], 'lps', [s['lps'] for s in S], flush=True)
            R = list(ex.map(task_test, [(P, P.B[len(lib) + i], s, lib, P.B[:len(lib)]) for i, s in enumerate(test) if s['ok']]))
            J = dict(family=name, rows=P.A.shape[0], cols=P.A.shape[1], ints=len(P.ints), tests=len(test), lib_proved=sum(s['cert'] is not None for s in lib), covers_ok=all(s['cert']['ok'] for s in S if s['cert']), controls=negative_controls(P, lib), cert_bytes=int(np.median([sum(s['cert'][k].astype(np.float32).nbytes for k in ('lo', 'hi', 'Y')) for s in lib if s['cert']] or [0])), runs=R)
            if pilot:
                for r in R: print({k: (sum(v) if isinstance(v, list) and k != 'order' else v) for k, v in r.items() if k != 'order'}, flush=True)
                print({k: v for k, v in J.items() if k != 'runs'}, flush=True)
            else: (dest / f'{name}.json').write_text(json.dumps(J)); print(name, 'hecho', flush=True)


if __name__ == '__main__': main()
