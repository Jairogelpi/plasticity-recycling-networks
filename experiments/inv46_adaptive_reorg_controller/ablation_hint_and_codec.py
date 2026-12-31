
"""INV-46 ablation (exploratory, NOT preregistered): is Cycle 2's gain due to the is_base_hint benchmark flag
and to the compact record that only abstraction-based skills may use?

NOTE: ablation_hint_and_codec.json was produced BEFORE the engine got the shared compact record (is_compact_ref_linear).
With the current engine 'native' already includes it, so 'native' and 'symmetric' now match in bytes per record.

codec: native = engine as is; symmetric = same compact record for any linear skill over refs (6+4k B);
generic = no compact record for anyone. hint=False passes is_base_hint=False to both arms.
Usage: python <this file> 42,43,...
"""
import os
os.environ['OMP_NUM_THREADS']='1'
import sys, json, time, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from concurrent.futures import ProcessPoolExecutor
from experiments.inv42_large_scale_cycle2_advantage.run_inv42_continual_waves_cycle2 import ContinualWaves2000Stream, _r2
from architecture.cprn_x_engine import CPRNXEngine, CPRNXNodeEntry as NE
_native = NE.record_bytes
def _symmetric(e):
    # Same lossless compact record for ANY linear-over-refs skill: 4B header + u16 ids + FP16 bias/weights = 6+4k
    b = _native(e); k = len(e.ref_ids)
    if not e.is_abs and not e.uses_raw and 1 <= k <= 3 and len(e.body) == 5 + 2 * k and e.body[0] == 0x80 and e.body[1] == 0:
        return min(b, 6 + 4 * k)
    return b
def _generic(e): return 12 + 2 * len(e.ref_ids) + len(e.body)
CODEC = {'native': _native, 'symmetric': _symmetric, 'generic': _generic}

def one(a):
    seed, hint, c2, codec = a[:4]; b_max = a[4] if len(a) > 4 else 32768; NE.record_bytes = CODEC[codec]
    st = ContinualWaves2000Stream(seed=seed)
    e = CPRNXEngine(raw_dim=6, max_refs=3, max_hidden=8, n_plastic_slots=2, b_max=b_max, enable_cycle2_reorg=c2,
                    enable_adaptive_controller=c2, enable_neural_training=True, max_total_eps=0.30, seed=seed)
    t0 = time.perf_counter(); cum = []; early = {}
    for t in range(st.n_total):
        if e.saturated_at is not None: break
        o = st.is_wave_onboarding[t]
        x, y = st.sample(t, n_train=150 if o else 45)
        e.learn_task(t, x, y, epochs=140 if o else 80, eps_cert=0.07 if o else 0.09, is_base_hint=bool(o and hint))
        cum.append(time.perf_counter() - t0)
        if t == 120:
            early = {k: _r2(e.predict(k, st.X_te), st.eval_task(k, st.X_te)) for k in range(60) if k in e.library or k in e.neural_fallbacks}
    solved = sum(1 for t in range(st.n_total) if t in e.library and _r2(e.predict(t, st.X_te), st.eval_task(t, st.X_te)) >= 0.75)
    drift = float(np.mean([max(0.0, v - _r2(e.predict(k, st.X_te), st.eval_task(k, st.X_te))) for k, v in early.items()])) if early else 0.0
    return dict(codec=codec, seed=seed, hint=hint, c2=c2, solved=solved, n=len(cum), s=cum[-1], cum=cum, saved=e.reorg_bytes_reclaimed_total,
                drift=drift, train=e.time_train_s, reorg=e.time_reorg_s, fa=e.neg_false_accepts, n_total=st.n_total)

if __name__ == '__main__':
    jobs = [(s, h, c, k) for k in CODEC for h in (True, False) for s in map(int, sys.argv[1].split(',')) for c in (True, False)]
    with ProcessPoolExecutor(14) as ex: R = list(ex.map(one, jobs))
    Path(__file__).with_suffix('.json').write_text(json.dumps([{k: v for k, v in r.items() if k != 'cum'} for r in R], indent=1))
    for i in range(0, len(R), 2):
        cx, fo = R[i], R[i+1]
        k = min(cx['n'], fo['n']) - 1
        print(f"{cx['codec']:9} seed={cx['seed']} hint={cx['hint']!s:5} cx={cx['solved']}/{cx['n']} fo={fo['solved']}/{fo['n']} of {cx['n_total']} gain={100*(cx['solved']/fo['solved']-1):+.1f}% "
              f"saved={cx['saved']} drift={cx['drift']:.5f} t={cx['s']:.1f}/{fo['s']:.1f}s ratio={cx['s']/fo['s']:.2f} same_tasks_ratio={cx['cum'][k]/fo['cum'][k]:.2f} "
              f"train={cx['train']:.1f}/{fo['train']:.1f} reorg={cx['reorg']:.1f} fa={cx['fa']}")
