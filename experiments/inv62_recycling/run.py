"""Independent sequential arms. Run from repository root with INV-60 dependencies."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'

import sys
import hashlib
import struct
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import process_time as clock
import numpy as np
from xgboost import XGBRegressor
from archive62 import LIMIT, empty, append, router_bytes, query, features, eval_body
from bounds import certify
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from architecture.plastic_core.core import PlasticCore

ROOT = Path('research/INV-62')
CACHE = Path('data/downloads/public_benchmarks/inv62.npz')
ARMS = ('R','W','F','P','Q','A','Z','TD')


def stream(seed):
    with np.load(CACHE) as data:
        keys = np.random.default_rng(6200).permutation(data.files)
        rng = np.random.default_rng(seed)
        start = (seed-6201)*50
        for key in keys[start:start+50]:
            a = data[key].astype(float)
            cut = int(.7*len(a))
            tr = a[rng.choice(cut,150,replace=False)]
            yield bytes.fromhex(key),tr[:,:6],tr[:,6],a[cut:,:6],a[cut:,6]


def stump(node):
    if 'leaf' in node:
        return struct.pack('<Be',255,node['leaf'])
    by_id = {c['nodeid']:c for c in node['children']}
    return (struct.pack('<Be',int(node['split'][1:]),node['split_condition'])
            +stump(by_id[node['yes']])+stump(by_id[node['no']]))


def direct(x,y,seed):
    def fit(kind,lam,X,Y):
        if kind==b'T':
            model = XGBRegressor(base_score=0.,max_depth=1,n_estimators=4,learning_rate=.25,
                                 objective='reg:squarederror',tree_method='hist',n_jobs=1,random_state=seed)
            trees = model.fit(X,Y).get_booster().get_dump(dump_format='json')
            return b''.join(stump(json.loads(t)) for t in trees)
        a = features(X,kind)
        g = a-a.mean(0)
        w = np.linalg.solve(g.T@g+lam*np.eye(g.shape[1]),g.T@(Y-Y.mean()))
        return np.r_[w,Y.mean()-a.mean(0)@w].astype('<f2').tobytes()
    opts = [(k,l) for k in (b'L',b'D') for l in (.1,1.)]+[(b'T',0)]
    m,sd = y[:120].mean(), max(y[:120].std(),1e-6)
    scores = []
    for k,l in opts:
        b = fit(k,l,x[:120],(y[:120]-m)/sd)
        p = m+sd*eval_body(k,b,x[120:])
        scores.append(np.mean((p-y[120:])**2))
    k,l = opts[np.argmin(scores)]
    return k,fit(k,l,x,y)


def arrays(s):
    return s.W1,s.b1,s.W2,s.w_skip,s.b2


def reset(s,seed):
    rng = np.random.default_rng(seed)
    for a in arrays(s):
        a.fill(0)
    s.W1[:] = rng.standard_normal((6,4))*np.sqrt(2/6)
    s.W2[:] = rng.standard_normal((4,1))*np.sqrt(2/4)


def encode(s):
    raw = b''.join(a.astype('<f4',copy=False).tobytes() for a in arrays(s))
    return raw,np.frombuffer(raw,'<f4').astype('<f2').tobytes()


def run(job):
    seed,arm = job
    tasks = list(stream(seed))
    start = clock()
    blob = empty(seed)
    core = slot = None
    peak = len(blob)
    cpu = dict(fit=0.,compile_verify=0.,infer=0.)
    results,seen = [],{}
    checks = rejected = 0
    size = dict(R=86,W=86,F=86,P=156,Q=78,A=242,Z=86)
    reserve = 0 if arm in ('P','TD') else 156
    for i,(key,x,y,z,t) in enumerate(tasks):
        if arm!='TD' and len(blob)+reserve+router_bytes()+size[arm]>LIMIT:
            continue
        tick = clock()
        m,sd = float(np.float32(y.mean())),float(np.float32(max(y.std(),1e-6)))
        target = (y-m)/sd
        init = seed*100+i
        if arm=='TD':
            kind,payload = direct(x,target,init)
        else:
            if slot is None:
                core = PlasticCore(6,4,1,seed=init,use_skip=True)
                slot = core.allocate_slot(i)
                assert slot.storage_bytes()==156
                ptrs = [a.ctypes.data for a in arrays(slot)]
            elif arm!='W':
                reset(slot,init)
            slot.owner_task_id=i
            core.train_slot(slot,x.astype('f'),target[:,None].astype('f'),epochs=0 if arm=='Z' else 400,lr=.02)
            assert ptrs==[a.ctypes.data for a in arrays(slot)]
        cpu['fit'] += clock()-tick
        tick = clock()
        upper = None
        if arm!='TD':
            raw,half = encode(slot)
            if arm=='P':
                kind,payload = b'P',raw
            elif arm=='Q':
                kind,payload = b'Q',half
            else:
                checks += 1
                upper = certify(raw,half)
                if upper is None:
                    rejected += 1
                    raise ValueError('uncertified release forbidden')
                kind,payload = b'C',half+struct.pack('<d',upper)
                if arm=='A':
                    kind,payload = b'A',payload+raw
            assert len(payload)==size[arm]
            del raw,half
        cost = len(blob)+router_bytes()+len(payload)+reserve
        assert cost<=LIMIT
        blob = append(blob,key,kind,m,sd,payload,i+1)
        peak = max(peak,cost)
        if arm in ('F','P','Q'):
            core = slot = None
        cpu['compile_verify'] += clock()-tick
        tick = clock()
        pred = query(blob,key,z)
        seen[key] = hashlib.sha256(pred.tobytes()).digest()
        score = float(1-np.mean((pred-t)**2)/np.var(t))
        assert np.isfinite(score)
        results.append(dict(i=i,key=key.hex(),r2=score,kind=kind.decode(),upper=upper,cost=cost))
        cpu['infer'] += clock()-tick
    tick = clock()
    if slot is not None:
        for a in arrays(slot):
            a.fill(0)
    for key,_,_,z,_ in tasks:
        if key in seen:
            assert hashlib.sha256(query(blob,key,z).tobytes()).digest()==seen[key]
    cpu['infer'] += clock()-tick
    total = clock()-start
    (ROOT/'models'/f'{seed}-{arm}.bin').write_bytes(blob)
    return dict(seed=seed,arm=arm,total=total,cpu=cpu,peak=peak,archive=len(blob),checks=checks,
                rejected=rejected,results=results)


if __name__=='__main__':
    assert hashlib.sha256(CACHE.read_bytes()).hexdigest()=='574cb7148032088c8acb166b6965bd52b1dcdf7653c30ad8e17752b6d2245386'
    assert hashlib.sha256((ROOT/'PREREGISTRATION.md').read_bytes()).hexdigest()==(ROOT/'PREREGISTRATION.sha256').read_text().split()[0]
    (ROOT/'models').mkdir(exist_ok=True)
    jobs = [(s,a) for a in ARMS for s in range(6201,6210)]
    with ProcessPoolExecutor(30) as pool:
        rows = list(pool.map(run,jobs))
    (ROOT/'results.json').write_text(json.dumps(rows,allow_nan=False,indent=1))
    print(len(rows),max(r['total'] for r in rows),max(r['peak'] for r in rows))
