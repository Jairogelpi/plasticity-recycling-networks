"""INV-57: what does certification cost? One shared dictionary, real bytes, three acceptance gates (see research/INV-57/PREREGISTRATION.md).

none      : no error gate (probe R2 only orders the skills)
attack    : max error found by sampling + local search <= eps (NOT a certificate; upper limit of what any verifier could accept)
certified : sound DeepPoly+BaB bound <= eps over the whole domain (32768 splits); certified512: the previous limit of 512 splits
attack - certified = looseness of the verifier; none - attack = price of asking for worst-case error at all.

Usage: python run_inv57.py dev 42,43 | python run_inv57.py confirm   (seeds 300-319, one run)
"""
import os, sys
os.environ['OMP_NUM_THREADS'] = '1'
import copy, hashlib, json, math, tempfile, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import architecture.cprn_x_engine as EN
from architecture import library_merge as LM
from architecture.cprn_x_engine import (ABS_ID_FLAG, CPRNXEngine, CPRNXNodeEntry, ConsolidationRegConfig, _encode_x1_body_from_params,
                                        compile_and_certify_slot_x1_adaptive, fp16_ceil, indep_sound_x1_envelope)
from architecture.verifier.cprn_x_verifier import indep_eval_dag_node, indep_verify_refactoring_equivalence
from architecture.verifier.exact_rational_verifier import exact_verify_cprnx_file
from experiments.inv46b_library_merge.run_inv46b import BUDGET, MergeStream, _r2, certified_arm, ci, learn_agents

TMP = 0x7FFC
EPS_GRID = (0.10, 0.20, 0.30, 0.45)
K_GRID = (30, 40, 50, 70, 90)
SPLITS = 32768


def sparse_codes(D, Y, k_max=3, gain=0.01):
    """Best 1-2 columns, plus a third if it adds at least `gain` of R2. D and Y are centred."""
    G = D.T @ D + 1e-9 * np.eye(D.shape[1])
    out = []
    for j in range(Y.shape[1]):
        y = Y[:, j]
        var = float(y @ y) + 1e-12
        r2, sel = LM._best_pair(G, D.T @ y, var)
        if k_max > 2 and len(sel) == 2 and r2 < 0.995:
            best = (r2 + gain, sel)
            res = y - D[:, sel] @ np.linalg.lstsq(D[:, sel], y, rcond=None)[0]
            for c in np.argsort(-np.abs(D.T @ res))[:6]:
                if c in sel:
                    continue
                s3 = (*sel, int(c))
                r = y - D[:, s3] @ np.linalg.lstsq(D[:, s3], y, rcond=None)[0]
                r3 = 1.0 - float(r @ r) / var
                if r3 > best[0]:
                    best = (r3, s3)
            sel = best[1]
        out.append(tuple(sel))
    return out


def learn_dictionary(e, Y, K, seed):
    """K shared functions fitted to the merged programs' outputs (no labels), each compiled to its own X1 program."""
    Yc = Y - Y.mean(axis=0)
    N = Yc / (np.linalg.norm(Yc, axis=0) + 1e-12)
    R, pick = N.copy(), []          # farthest-first initialisation: always add the worst explained skill
    for _ in range(K):
        i = int(np.argmax(np.sum(R * R, axis=0)))
        pick.append(i)
        q = R[:, i] / (np.linalg.norm(R[:, i]) + 1e-12)
        R = R - np.outer(q, q @ R)
    D = N[:, pick].copy()
    for _ in range(15):
        codes = sparse_codes(D, N, k_max=2)
        S = np.zeros((K, N.shape[1]))
        for j, s in enumerate(codes):
            S[list(s), j] = np.linalg.lstsq(D[:, s], N[:, j], rcond=None)[0]
        D = N @ np.linalg.pinv(S)
        nd = np.linalg.norm(D, axis=0)
        err = np.linalg.norm(N - D @ S, axis=0)
        for a, b in zip(np.where(nd < 1e-6)[0], np.argsort(-err)):
            D[:, a] = N[:, b]
        D /= np.linalg.norm(D, axis=0) + 1e-12
    atoms, slot, px = [], e.core.slots[0], e._probe_x
    reg = ConsolidationRegConfig(enabled=True, lambda_exec_group_l1=2.0e-3, lambda_desc_weight_l1=1.0e-3, lambda_cons_smooth=2.5e-4)
    box = [(-1.0, 1.0)] * e.raw_dim
    for k in range(K):
        y = (D[:, k:k + 1] / (np.std(D[:, k]) + 1e-12) * 0.65).astype(np.float32)
        for w in (2, 4):
            p = e._train_width_k_slot(slot, px, y, w, epochs=280, lr=0.028, reg=reg)
            if e._r2(e._pred_params(px, *p), y) >= 0.985:
                break
        slot.reinitialize()
        body, _, ok = compile_and_certify_slot_x1_adaptive(*p, channel_bounds=box, eps_cert=0.02, uses_raw=True, raw_dim=e.raw_dim, ref_ids=())
        if body is None or not ok:
            continue
        _, _, mx = indep_sound_x1_envelope(body, e.raw_dim, box, True, e.raw_dim, (), {})
        atoms.append(CPRNXNodeEntry(node_id=len(atoms), is_abs=True, uses_raw=True, ref_ids=(), depth=1, body=body,
                                    sound_output_bound=fp16_ceil(mx), direct_cert_bound=0.0, accumulated_cert_bound=0.0))
    return atoms


def minimax(A, y, iters=40):
    """Lawson reweighting: coefficients that lower the maximum error instead of the mean one."""
    w = np.ones(len(y)) / len(y)
    best, th_best = np.inf, None
    for _ in range(iters):
        s = np.sqrt(w)[:, None]
        th = np.linalg.lstsq(A * s, y * s[:, 0], rcond=None)[0]
        r = np.abs(y - A @ th)
        if r.max() < best:
            best, th_best = r.max(), th
        w = w * (r + 1e-9)
        w /= w.sum()
    return th_best


def attack(t, nodes, dense):
    """Largest |old - new| found by sampling, then coordinate search from the 24 worst points."""
    f = lambda x: np.abs(indep_eval_dag_node(t, nodes, x, 6, {})[:, 0] - indep_eval_dag_node(TMP, nodes, x, 6, {})[:, 0])
    d = f(dense)
    x = dense[np.argsort(-d)[:24]].astype(np.float64)
    v, grid = f(x), np.linspace(-1.0, 1.0, 17)
    for _ in range(5):
        old = v.copy()
        for c in range(6):
            cand = np.repeat(x[:, None, :], 17, axis=1)
            cand[:, :, c] = grid
            fv = f(cand.reshape(-1, 6)).reshape(len(x), 17)
            i = fv.argmax(axis=1)
            m = fv[np.arange(len(x)), i]
            x[m > v, c] = grid[i[m > v]]
            v = np.maximum(v, m)
        if np.allclose(old, v):
            break
    return float(max(d.max(), v.max()))


def strong(*a, **k):
    k['max_bab_splits'] = SPLITS
    return indep_verify_refactoring_equivalence(*a, **k)


def record(t, refs, th, bound):
    th = np.asarray(th, dtype=np.float64)
    keep = [j for j in range(len(refs)) if abs(th[j]) >= 1 / 128] or [int(np.argmax(np.abs(th[:-1])))]   # the encoder omits zero weights
    refs, th = tuple(refs[j] for j in keep), np.append(th[keep], th[-1])
    if abs(th[0]) < 1 / 128:
        th[0] = 1 / 64
    q = np.round(th * 64.0)
    v = q / 64.0 if np.all(np.abs(q) <= 127) and np.all(q[:-1] != 0) else th
    body = _encode_x1_body_from_params(in_dim=len(refs), out_bias=float(v[-1]), lin_vec=[(j, float(v[j])) for j in range(len(refs))], units=[],
                                       lin_int8=False, relu_fp16=False)
    b = min(math.ceil(max(bound, 0.0) * 512.0), 255) / 512.0
    return CPRNXNodeEntry(node_id=t, is_abs=False, uses_raw=False, ref_ids=refs, depth=2, body=body, sound_output_bound=0.0, direct_cert_bound=b, accumulated_cert_bound=b)


def build(base, atoms, recs, with_fallback):
    """Library where skills in recs use the dictionary; the rest keep their original program (or are dropped)."""
    out = LM.merge_libraries([base])
    out.abstractions = {a.node_id: a for a in atoms}
    if with_fallback:
        keep, todo = set(), [t for t in base.library if t not in recs]
        while todo:
            t = todo.pop()
            if t not in keep:
                keep.add(t)
                todo += [r for r in base.library[t].ref_ids if r not in keep]
        out.library = {t: (n if t in keep else recs[t]) for t, n in out.library.items()}
    else:
        out.library = dict(recs)
    out._rebuild_reverse_deps()
    return out


def evaluate(st, s):
    r = {t: _r2(s.predict(t, st.X_te), st.eval_task(t, st.X_te)) for t in s.library}
    return dict(solved=sum(v >= 0.75 for v in r.values()), solved95=sum(v >= 0.95 for v in r.values()), stored=len(r), total_bytes=s.total_accounted_bytes(), n_abs=len(s.abstractions))


def one(job):
    seed, train = job
    st = MergeStream(seed, 60, 12)
    t0 = time.perf_counter()
    agents = learn_agents(st, seed, train)
    out = dict(seed=seed, train=train, learn_s=time.perf_counter() - t0)
    for name, fn in (('', indep_verify_refactoring_equivalence), ('_strong', strong)):   # rivals also get the stronger verifier
        LM.indep_verify_refactoring_equivalence = EN.indep_verify_refactoring_equivalence = fn
        for how in ('concat', 'relink', 'cycle2'):
            r = certified_arm(st, copy.deepcopy(agents), how, 0.0)
            m = LM.merge_libraries(agents)          # same arm again, only to read the stricter accuracy threshold
            m.enable_neural_training = train
            {'concat': lambda _: None, 'relink': LM.relink, 'cycle2': LM.discover}[how](m)
            e = evaluate(st, LM.select_within(m, BUDGET))
            assert e['solved'] == r['solved'], (how, e['solved'], r['solved'])
            out[how + name] = dict(e, exact=r['exact'], fa=r['fa'], merge_s=r['merge_s'])
    LM.indep_verify_refactoring_equivalence = EN.indep_verify_refactoring_equivalence = indep_verify_refactoring_equivalence
    base = LM.merge_libraries(agents)
    keys, px = sorted(base.library), base._probe_x
    rng = np.random.default_rng(seed + 57)
    dense = np.vstack([rng.uniform(-1, 1, (18000, 6)), rng.choice([-1.0, 1.0], (2000, 6))]).astype(np.float32)
    fitx = np.vstack([px, dense[:1500], dense[-500:]])
    ev, evf = (base._eval_all_valid_nodes(x, target_keys=keys) for x in (px, fitx))
    Y = np.column_stack([ev[k].ravel() for k in keys]).astype(np.float64)
    best, checks, fa = {}, 0, 0
    t0 = time.perf_counter()
    for K in K_GRID:
        atoms = learn_dictionary(base, Y, K, seed)
        tmp = build(base, atoms, {}, True)
        ak = [a.key for a in atoms]
        A, Af = (np.column_stack([v[k].ravel() for k in ak]).astype(np.float64) for v in (tmp._eval_all_valid_nodes(x, target_keys=ak) for x in (px, fitx)))
        codes = sparse_codes(A - A.mean(axis=0), Y - Y.mean(axis=0))
        nodes = tmp._build_nodes_map_for_verifier()
        rec_l2, info = {}, {}
        for j, t in enumerate(keys):
            s, acc = list(codes[j]), base.library[t].accumulated_cert_bound
            refs = tuple(ak[c] for c in s)
            one_ = lambda M: np.column_stack([M[:, s], np.ones(len(M))])
            rec_l2[t] = record(t, refs, np.linalg.lstsq(one_(A), Y[:, j], rcond=None)[0], 0.3)
            r = record(t, refs, minimax(one_(Af), evf[t].ravel().astype(np.float64)), 0.3)
            info[t] = [r, acc, acc + attack(t, {**nodes, TMP: {'uses_raw': False, 'ref_ids': r.ref_ids, 'body': r.body}}, dense)]
        certified, certified512 = ({eps: {} for eps in EPS_GRID} for _ in range(2))
        for (t, (r, acc, emp)), splits, dest, grid in [(i, n, d, g) for i in info.items() for n, d, g in ((SPLITS, certified, EPS_GRID), (512, certified512, (0.30,)))]:
            for eps in grid:            # smallest eps at which the sound bound is accepted
                if emp > eps:
                    continue
                rep = indep_verify_refactoring_equivalence(t, TMP, {**nodes, TMP: {'uses_raw': False, 'ref_ids': r.ref_ids, 'body': r.body}}, 6, eps - acc - 0.002, {}, max_bab_splits=splits)
                checks += 1
                fa += int(not rep.neg_control_rejected)
                if rep.status == 'ACCEPTED' and rep.neg_control_rejected:
                    c = record(t, r.ref_ids, coefficients(r), acc + rep.sound_diff_bound)
                    if c.accumulated_cert_bound <= eps:
                        for e2 in grid:
                            if e2 >= eps:
                                dest[e2][t] = c
                        break
        for r in [*rec_l2.values(), *(c for d in (*certified.values(), *certified512.values()) for c in d.values()), *(i[0] for i in info.values())]:
            _, _, mx = indep_sound_x1_envelope(r.body, len(r.ref_ids), [(-atoms[k & ~ABS_ID_FLAG].sound_output_bound, atoms[k & ~ABS_ID_FLAG].sound_output_bound) for k in r.ref_ids], False, 6, r.ref_ids, {})
            r.sound_output_bound = fp16_ceil(mx)
        r2p = {t: 1.0 - np.var(Y[:, j] - tmp_pred(rec_l2[t], A, ak)) / (np.var(Y[:, j]) + 1e-12) for j, t in enumerate(keys)}
        order = sorted(keys, key=lambda t: -r2p[t])
        arms = {('none', 0.0): {t: rec_l2[t] for t in order if r2p[t] >= 0.75}}
        for eps in EPS_GRID:
            arms[('attack', eps)] = {t: i[0] for t, i in info.items() if i[2] <= eps}
            arms[('certified', eps)] = certified[eps]
        arms[('certified512', 0.30)] = certified512[0.30]
        for a, recs in arms.items():
            for fb in (False, True):
                lib = build(base, atoms, recs, fb)
                if fb and a[0] != 'none':
                    drop = {t for t, n in lib.library.items() if n.uses_raw or n.ref_ids and not all(r & ABS_ID_FLAG for r in n.ref_ids)} & {t for t in lib.library if base.library[t].accumulated_cert_bound > a[1]}
                    while drop:
                        lib.library = {t: n for t, n in lib.library.items() if t not in drop}
                        drop = {t for t, n in lib.library.items() if any(not r & ABS_ID_FLAG and r not in lib.library for r in n.ref_ids)}
                    lib._rebuild_reverse_deps()
                s = LM.select_within(lib, BUDGET)
                if len(s.library) > best.get(a, (0,))[0]:      # chosen by number stored, never by test score
                    best[a] = (len(s.library), K, fb, s, len(recs))
    for (g, eps), (_, K, fb, s, acc_n) in best.items():
        r = dict(evaluate(st, s), K=K, fallback=fb, accepted=acc_n)
        if g.startswith('certified'):
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / 'x.cprnx'
                s.save_full_binary_state(p)
                r['exact'] = bool(exact_verify_cprnx_file(p, max_total_eps=eps)['all_exact_passed'])
                back = CPRNXEngine.load_full_binary_state(p)
                r['reload_same'] = evaluate(st, back)['solved'] == r['solved']
        out[f'{g}_{eps}'] = r
    out.update(checks=checks, fa=fa, seconds=time.perf_counter() - t0)
    print('done', job, {k: v['solved'] for k, v in out.items() if isinstance(v, dict)}, round(out['seconds']), flush=True)
    return out


def coefficients(r):
    """Weights then bias, exactly as stored (record() guarantees one non-zero weight per reference)."""
    return np.frombuffer(r.body[5:] + r.body[2:4], dtype='<f2').astype(np.float64)


def tmp_pred(r, A, ak):
    return A[:, [ak.index(k) for k in r.ref_ids]] @ coefficients(r)[:-1]


RIVALS = ('concat', 'relink', 'cycle2', 'concat_strong', 'relink_strong', 'cycle2_strong')


def summarize(R, kill):
    best = lambda r, k: max(r[a][k] for a in RIVALS)
    pct = lambda f: ci([100.0 * f(r) for r in R])
    gain = pct(lambda r: r['certified_0.3']['solved'] / best(r, 'solved') - 1.0)
    wins = sum(r['certified_0.3']['solved'] > best(r, 'solved') for r in R)
    tight = pct(lambda r: r['certified_0.3']['solved'] / r['attack_0.3']['solved'])
    price = pct(lambda r: r['attack_0.3']['solved'] / r['none_0.0']['solved'])
    arms = [k for k in R[0] if isinstance(R[0][k], dict)]
    sound = all(r['fa'] == 0 for r in R) and all(r[a].get('exact', True) and r[a].get('reload_same', True) and r[a].get('fa', 0) == 0 for r in R for a in arms)
    budget = all(r[a]['total_bytes'] <= BUDGET for r in R for a in arms)
    dead = all(r[a]['solved'] == 0 for r in kill for a in arms)
    ok = sound and budget and dead
    return dict(H1_verifier_keeps_pct=tight, H1=bool(ok and tight['lo95'] >= 90.0), H2_gain_vs_best_certified_rival_pct=gain, H2_seeds_won=wins,
                H2=bool(ok and gain['mean'] >= 25.0 and gain['lo95'] > 0 and wins >= 0.9 * len(R)), H3_worst_case_keeps_pct=price, H3=bool(price['hi95'] <= 85.0),
                gain95_vs_best_rival_pct=pct(lambda r: r['certified_0.3']['solved95'] / best(r, 'solved95') - 1.0),
                gain_with_old_verifier_pct=pct(lambda r: r['certified512_0.3']['solved'] / best(r, 'solved') - 1.0),
                sound_and_exact=sound, within_budget=budget, kill_switch_zero=dead,
                compute_ratio_upper=float(np.mean([(r['learn_s'] + r['seconds']) / (r['learn_s'] + r['relink']['merge_s']) for r in R])),
                means={a: {k: float(np.mean([r[a][k] for r in R])) for k in ('solved', 'solved95', 'stored')} for a in arms})


def main():
    here = Path(__file__).resolve().parent
    out = here / 'inv57_results.json'
    confirm = sys.argv[1] == 'confirm'
    if confirm:
        prereg = ROOT / 'research' / 'INV-57'
        if out.exists():
            sys.exit('confirmatory result already exists: a second run is not allowed')
        if hashlib.sha256((prereg / 'PREREGISTRATION.md').read_bytes()).hexdigest() != (prereg / 'PREREGISTRATION.sha256').read_text().split()[0]:
            sys.exit('preregistration changed after locking')
        seeds = list(range(300, 320))
    else:
        seeds = [int(s) for s in sys.argv[2].split(',')]
        if any(300 <= s <= 319 for s in seeds):
            sys.exit('seeds 300-319 are confirmatory')
    jobs = [(s, True) for s in seeds] + [(s, False) for s in seeds[:5]]
    with ProcessPoolExecutor(min(len(jobs), os.cpu_count())) as ex:
        rows = list(ex.map(one, jobs))
    if confirm:   # raw rows first, so that a reporting error can never cost the run
        out.write_text(json.dumps(dict(rows=rows), indent=1))
    summary = summarize([r for r in rows if r['train']], [r for r in rows if not r['train']])
    print(json.dumps(summary, indent=1))
    if confirm:
        code = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in ('architecture/library_merge.py', 'architecture/cprn_x_engine.py', 'architecture/verifier/cprn_x_verifier.py', 'experiments/inv57_cost_of_certification/run_inv57.py')}
        out.write_text(json.dumps(dict(summary=summary, code_sha256=code, rows=rows), indent=1))


if __name__ == '__main__':
    main()
