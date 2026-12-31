"""INV-46b: certified merge of the libraries of 4 agents that learned apart (see research/INV-46b/PREREGISTRATION.md).

Usage: python run_inv46b.py dev 42,43          (development seeds only)
       python run_inv46b.py confirm            (seeds 200-219, ONE run; refuses to overwrite its result)
"""
import os, sys
os.environ['OMP_NUM_THREADS'] = '1'
import copy, hashlib, json, tempfile, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from architecture import library_merge as LM
from architecture.cprn_x_engine import CPRNXEngine, CPRNXNodeEntry
from architecture.plastic_core.core import PlasticCore
from architecture.verifier.cprn_x_verifier import indep_verify_cprnx_file
from architecture.verifier.exact_rational_verifier import exact_verify_cprnx_file
from experiments.inv42_large_scale_cycle2_advantage.run_inv42_continual_waves_cycle2 import ContinualWaves2000Stream, _r2

BUDGET, AGENTS, EPS = 8192, 4, 0.30


class MergeStream(ContinualWaves2000Stream):
    """Same family generator as INV-42/46; agent a owns tasks with t % AGENTS == a."""
    def __init__(self, seed, n_fams, per_family):
        super().__init__(seed)
        rng = np.random.default_rng(seed * 104729 + n_fams * 31 + per_family)
        self.fam_defs = [(f % 5, (2 * f) % 6, (2 * f + 1) % 6, (2 * f + 2) % 6, (2 * f + 3) % 6, float(rng.uniform(-0.22, 0.22)), float(rng.uniform(-0.22, 0.22)))
                         for f in range(n_fams)]
        self.fam_defs.insert(99, None)  # id 99 means "distractor" in the parent class, so it is skipped below
        cols = []
        for a in range(AGENTS):
            own = [f for f in range(n_fams) for _ in range(per_family // AGENTS)] if per_family >= AGENTS else list(range(a, n_fams, AGENTS))
            cols.append(rng.permutation(own))
        n = min(map(len, cols))
        self.specs = [(int(cols[a][i]) + (cols[a][i] >= 99), (rng.uniform(0.38, 0.88, 2) * rng.choice([-1.0, 1.0], 2)).tolist(), float(rng.uniform(-0.08, 0.08)), None)
                      for i in range(n) for a in range(AGENTS)]
        self.n_total = len(self.specs)


def learn_agents(st, seed, train=True):
    out = []
    for a in range(AGENTS):
        e = CPRNXEngine(raw_dim=6, max_refs=3, max_hidden=8, n_plastic_slots=2, b_max=2**31, enable_cycle2_reorg=False,
                        enable_neural_training=train, max_total_eps=EPS, seed=seed)
        for t in range(a, st.n_total, AGENTS):
            x, y = st.sample(t, n_train=150)
            e.learn_task(t, x, y, epochs=140, eps_cert=0.07, is_base_hint=False)
        out.append(e)
    return out


def certified_arm(st, agents, how, t_learn, budget=BUDGET):
    t0 = time.perf_counter()
    e = LM.merge_libraries(agents)
    e.enable_neural_training = agents[0].enable_neural_training
    fa0, b0 = sum(a.neg_false_accepts for a in agents), e.disk_bytes_exact()
    before = {t: _r2(e.predict(t, st.X_te), st.eval_task(t, st.X_te)) for t in e.library}
    t1 = time.perf_counter()
    stats = {'concat': lambda _: {}, 'relink': LM.relink, 'cycle2': LM.discover}[how](e)
    t_merge = time.perf_counter() - t1
    b1 = e.disk_bytes_exact()
    drift = [max(0.0, before[t] - _r2(e.predict(t, st.X_te), st.eval_task(t, st.X_te))) for t in before]
    s = LM.select_within(e, budget)
    s.wipe_all_active_neural_weights()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / 'm.cprnx'
        disk = s.save_full_binary_state(p)
        exact = exact_verify_cprnx_file(p, max_total_eps=EPS)
        r = CPRNXEngine.load_full_binary_state(p)
    solved = sum(_r2(r.predict(t, st.X_te), st.eval_task(t, st.X_te)) >= 0.75 for t in r.library)
    return dict(solved=solved, stored=len(r.library), total_bytes=s.core_bytes + disk, bytes_before=b0, bytes_after=b1, saved=b0 - b1,
                n_library=len(e.library), n_abs=len(e.abstractions), kept_raw=len(LM._raw_keys(e)), drift=float(np.mean(drift)) if drift else 0.0, exact=bool(exact['all_exact_passed']),
                fa=e.neg_false_accepts + fa0, checks=e.neg_checks, seconds=t_learn + t_merge, merge_s=t_merge, stats=stats)


def int8_arm(st, budget=BUDGET):
    solved = 0
    n = min(st.n_total, (budget - 444) // 54)
    for t in range(n):
        x, y = st.sample(t, n_train=150)
        c = PlasticCore(6, 4, 1, seed=42 + 17 * t, use_skip=True)
        sl = c.allocate_slot(t)
        c.train_slot(sl, x, y, epochs=120, lr=0.025)
        q = lambda w: (lambda s: np.clip(np.round(w / s), -127, 127) * s)(float(np.float16(max(float(np.max(np.abs(w))) / 127.0, 1e-6))))
        p = np.maximum(0.0, st.X_te @ q(sl.W1) + sl.b1.astype(np.float16)) @ q(sl.W2) + float(np.float16(sl.b2[0, 0])) + st.X_te @ q(sl.w_skip)
        solved += _r2(p, st.eval_task(t, st.X_te)) >= 0.75
    return dict(solved=int(solved), stored=n)


def latent_arm(st, agents, budget=BUDGET):
    """Uncertified ELLA/CoLLA-style rival: shared latent functions + 2-sparse codes, fitted on the merged programs' outputs.
    Optimistic on purpose: float weights charged as INT8, dictionary size picked by test score. Context only, not a criterion."""
    e = LM.merge_libraries(agents)
    keys = sorted(e.library)
    if len(keys) < 8:
        return dict(solved=0, stored=0, atoms=0)
    px = e._probe_x
    ev = e._eval_all_valid_nodes(px, target_keys=keys)
    Y = np.column_stack([ev[k].ravel() for k in keys]).astype(np.float64)
    mu = Y.mean(axis=0); Yc = Y - mu
    best = dict(solved=0)
    for K in (30, 60, 90, 120):
        if K >= len(keys) or 444 + 54 * K + 9 >= budget:
            continue
        D = Yc[:, np.random.default_rng(st.seed).choice(len(keys), K, replace=False)]
        D = D / np.linalg.norm(D, axis=0)
        def code(D):
            G, S = D.T @ D + 1e-9 * np.eye(K), np.zeros((K, len(keys)))
            fit = np.zeros(len(keys))
            for j in range(len(keys)):
                g = D.T @ Yc[:, j]
                fit[j], sel = LM._best_pair(G, g, Yc[:, j] @ Yc[:, j])
                S[list(sel), j] = np.linalg.solve(G[np.ix_(sel, sel)], g[list(sel)])
            return S, fit
        for _ in range(12):
            S, _fit = code(D)
            D = Yc @ np.linalg.pinv(S)
            dead = np.linalg.norm(D, axis=0) < 1e-8
            D[:, dead] = Yc[:, np.argsort(_fit)[:dead.sum()]]
            D = D / np.linalg.norm(D, axis=0)
        atoms, D2, scale = [], np.zeros_like(D), np.sqrt(len(px))
        for k in range(K):   # each latent function becomes one h=4 INT8 net (54 B)
            c = PlasticCore(6, 4, 1, seed=7 + k, use_skip=True)
            sl = c.allocate_slot(k)
            c.train_slot(sl, px, (D[:, k:k + 1] * scale).astype(np.float32), epochs=300, lr=0.025)
            atoms.append(sl)
            D2[:, k] = (np.maximum(0.0, px @ sl.W1 + sl.b1) @ sl.W2 + sl.b2 + px @ sl.w_skip).ravel()
        m2 = D2.mean(axis=0); D2 = D2 - m2
        S, fit = code(D2)
        T = np.column_stack([(np.maximum(0.0, st.X_te @ a.W1 + a.b1) @ a.W2 + a.b2 + st.X_te @ a.w_skip).ravel() for a in atoms]) - m2
        n = min(len(keys), (budget - 444 - 54 * K) // 9)   # u16 task id, 2 u8 atom ids, 2 int8 weights + 1 B scale, FP16 bias
        take = np.argsort(-fit)[:n]
        solved = sum(_r2(T @ S[:, j] + mu[j], st.eval_task(keys[j], st.X_te)) >= 0.75 for j in take)
        if solved > best['solved']:
            best = dict(solved=int(solved), stored=int(n), atoms=K)
    return best


def one(job):
    seed, n_fams, per_family, train, extra = job
    st = MergeStream(seed, n_fams, per_family)
    t0 = time.perf_counter()
    agents = learn_agents(st, seed, train)
    t_learn = time.perf_counter() - t0
    r = dict(seed=seed, n_fams=n_fams, per_family=per_family, train=train, n_tasks=st.n_total, learned=sum(len(a.library) for a in agents))
    for how in ('concat', 'relink', 'cycle2'):
        r[how] = certified_arm(st, copy.deepcopy(agents), how, t_learn)
    # Secondary: Cycle 2 forced to use the same record format as the rival
    native = CPRNXNodeEntry.is_compact_abs_linear
    CPRNXNodeEntry.is_compact_abs_linear = lambda self: False
    try:
        r['cycle2_same_record'] = certified_arm(st, copy.deepcopy(agents), 'cycle2', t_learn)
    finally:
        CPRNXNodeEntry.is_compact_abs_linear = native
    if extra:
        r['int8'], r['latent'] = int8_arm(st), latent_arm(st, agents)
    return r


def show(r):
    c, k, a = r['cycle2'], r['relink'], r['concat']
    print(f"N={r['per_family']:2} fams={r['n_fams']} seed={r['seed']} train={r['train']} tasks={r['n_tasks']} learned={r['learned']} | solved concat={a['solved']} relink={k['solved']} cycle2={c['solved']} "
          f"int8={r.get('int8', {}).get('solved')} latent={r.get('latent', {}).get('solved')} | vs relink {100 * (c['solved'] / max(k['solved'], 1) - 1):+.1f}% | bytes {a['bytes_after']}->{k['bytes_after']}/{c['bytes_after']} "
          f"raw {k['kept_raw']}/{c['kept_raw']} abs={c['n_abs']} drift={k['drift']:.4f}/{c['drift']:.4f} t={k['seconds']:.1f}/{c['seconds']:.1f} (merge {k['merge_s']:.1f}/{c['merge_s']:.1f}) exact={k['exact']}/{c['exact']} fa={c['fa']} {c['stats']} rl={k['stats']}", flush=True)


def h1(job):
    from experiments.inv46_adaptive_reorg_controller.ablation_hint_and_codec import one as sequential
    r = sequential(job)
    return {k: v for k, v in r.items() if k != 'cum'}


def best_rival(r):
    return max(r['concat']['solved'], r['relink']['solved'], r.get('int8', {}).get('solved', 0))


def ci(v):
    v = np.asarray(v, dtype=float)
    b = np.random.default_rng(0).choice(v, (20000, len(v))).mean(axis=1)
    return dict(mean=float(v.mean()), lo95=float(np.percentile(b, 2.5)), hi95=float(np.percentile(b, 97.5)), min=float(v.min()), max=float(v.max()))


def main():
    mode = sys.argv[1]
    here = Path(__file__).resolve().parent
    if mode == 'confirm':
        out = here / 'inv46b_results.json'
        prereg = ROOT / 'research' / 'INV-46b'
        if out.exists():
            sys.exit('confirmatory result already exists: a second run is not allowed')
        if hashlib.sha256((prereg / 'PREREGISTRATION.md').read_bytes()).hexdigest() != (prereg / 'PREREGISTRATION.sha256').read_text().split()[0]:
            sys.exit('preregistration changed after locking')
        seeds = list(range(200, 220))
    else:
        seeds = [int(s) for s in sys.argv[2].split(',')]
        if any(200 <= s <= 219 for s in seeds):
            sys.exit('seeds 200-219 are confirmatory')
    grid = [(60, 12, True, True), (20, 48, True, False), (240, 1, True, False), (60, 12, False, False)]
    jobs = [(s, f, n, tr, x) for f, n, tr, x in grid for s in seeds]
    with ProcessPoolExecutor(min(len(jobs), os.cpu_count())) as ex:
        R = list(ex.map(one, jobs))
        S = list(ex.map(h1, [(s, False, c, 'native', 16384) for s in seeds for c in (True, False)]))
    for r in R:
        show(r)
    n = len(seeds)
    main12, n48, unshared, kill = R[:n], R[n:2 * n], R[2 * n:3 * n], R[3 * n:]
    gain = lambda rs, arm='cycle2', riv=best_rival: [100.0 * (r[arm]['solved'] / riv(r) - 1.0) for r in rs]
    g, relink_only = gain(main12), gain(main12, riv=lambda r: r['relink']['solved'])
    G = ci(g)
    seq = [100.0 * (S[i]['solved'] / S[i + 1]['solved'] - 1.0) for i in range(0, 2 * n, 2)]
    m = lambda f, rs=main12: float(np.mean([f(r) for r in rs]))
    checks = dict(
        gain_ge_25pct_and_ci_positive=G['mean'] >= 25.0 and G['lo95'] > 0.0,
        seeds_with_gain_ge_90pct=float(np.mean(np.array(g) > 0)) >= 0.90,
        bytes_recovered_ge_6000=m(lambda r: r['cycle2']['saved']) >= 6000,
        compute_ratio_le_1_20=m(lambda r: r['cycle2']['seconds'] / r['relink']['seconds']) <= 1.20,
        drift_le_0_002=m(lambda r: r['cycle2']['drift']) <= 0.002,
        zero_false_accepts_and_exact=all(r['cycle2']['fa'] == 0 and r['cycle2']['exact'] for r in main12),
        kill_switch_zero=all(r[a]['solved'] == 0 for r in kill for a in ('concat', 'relink', 'cycle2')),
    )
    falsified = ci(relink_only)['mean'] < 5.0
    summary = dict(
        H1_sequential_gain_pct=ci(seq), H1_holds=all(abs(ci(seq)[k]) <= 3.0 for k in ('mean', 'lo95', 'hi95')),
        H2_gain_vs_best_rival_pct=G, H2_gain_vs_relink_pct=ci(relink_only), H2_same_record_gain_pct=ci(gain(main12, 'cycle2_same_record')),
        H3_N48_gain_pct=ci(gain(n48)), unshared_control_gain_pct=ci(gain(unshared)), unshared_control_saved_vs_relink=m(lambda r: r['cycle2']['saved'] - r['relink']['saved'], unshared),
        solved_mean={a: m(lambda r: r[a]['solved']) for a in ('concat', 'relink', 'cycle2', 'int8', 'latent')}, seeds_with_gain=int(np.sum(np.array(g) > 0)),
        bytes_recovered_mean=m(lambda r: r['cycle2']['saved']), compute_ratio_mean=m(lambda r: r['cycle2']['seconds'] / r['relink']['seconds']),
        drift_mean=m(lambda r: r['cycle2']['drift']), checks=checks,
        verdict='FALSIFICADO' if falsified else ('APROBADO' if all(checks.values()) else 'PARCIAL'))
    print(json.dumps(summary, indent=1))
    if mode == 'confirm':
        code = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in ('architecture/library_merge.py', 'architecture/cprn_x_engine.py', 'experiments/inv46b_library_merge/run_inv46b.py')}
        out.write_text(json.dumps(dict(summary=summary, code_sha256=code, merge_runs=R, sequential_runs=S), indent=1))


if __name__ == '__main__':
    main()
