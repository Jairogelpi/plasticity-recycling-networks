import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'

import hashlib
import json
import struct
import sys
from concurrent.futures import ProcessPoolExecutor
from time import process_time_ns as now
import numpy as np
from prepare import ROOT, CACHE, check, split
from deploy69 import (HEAD, REC, ARMS, CERT, scale, features, query, unpack, adapter)
from run65 import fit, compile_model, xgb


def train(code,x,y,seed,arm):
    if code == b'T':
        model = xgb.XGBRegressor(base_score=0.,max_depth=2,n_estimators=18,learning_rate=.15,
                                 tree_method='hist',objective='reg:squarederror',n_jobs=1,random_state=seed)
        model.fit(x,y)
        return model.get_booster().get_dump(dump_format='json')
    if arm == 'O' and code == b'L':
        return bytes(4*(x.shape[1]+1))
    return fit(code,x,y,seed,arm in 'ZO')


def export(code,raw,records,arm):
    if code == b'L' and arm in CERT:
        upper = adapter(arm,records,raw)
        return raw+struct.pack('<d',upper),upper
    return compile_model(code,raw,records)


def run(job):
    panel,f,n,arm = job
    name = 'HE'[panel]
    with np.load(CACHE) as data:
        a = data[name]
    rows = split(a,panel,f,n)
    start = now()
    first = a[rows[0],:6]
    lo = first.min(0).astype('<f4')
    span = np.ptp(first,axis=0).astype('<f4')
    del first
    content = lo.tobytes()+span.tobytes()
    peak = fit_ns = verify_ns = replay_ns = 0
    bounds, records, scores, previous = [],[],[],[]
    for phase,end in enumerate((8,16,20)):
        idx = rows[phase]
        x = features(arm,records,len(records),scale(a[idx,:6],lo.astype(float),span.astype(float)))
        kind = 'L' if phase and arm not in 'SXDR' else (
            'A' if arm in CERT else dict(Q='Q',S='Q',L='L',T='T',X='T',D='D',R='L')[arm])
        code = kind.encode()
        for i in range(len(records),end):
            y = a[idx,6+i]
            m,sd = float(np.float32(y.mean())),float(np.float32(max(y.std(),1e-6)))
            begin = now()
            raw = train(code,x,(y-m)/sd,69000+1000*panel+100*f+i,arm)
            del y
            mid = now()
            payload,upper = export(code,raw,records,arm)
            content += REC.pack(i,code,len(payload),m,sd)+payload
            peak = max(peak,HEAD.size+len(content)+(156 if kind in 'AQ' else 0))
            del raw
            bounds.append(upper)
            fit_ns += mid-begin
            verify_ns += now()-mid
        del x
        blob = HEAD.pack(b'I069',arm.encode(),end)+content
        records = unpack(blob)[3]
        begin = now()
        # previous is held only by the evaluator.
        for i in range(end):
            p = query(blob,i,a[rows[-1],:6])
            if i < 8*phase:
                assert np.array_equal(previous[i],p)
            else:
                previous.append(p)
                truth = a[rows[-1],6+i]
                scores.append(float(1-((truth-p)**2).sum()/((truth-truth.mean())**2).sum())
                              if np.ptp(truth) else None)
        replay_ns += now()-begin
    total = now()-start
    path = ROOT/'models'/f'{name}-{f}-{n}-{arm}.bin'
    path.write_bytes(blob)
    return dict(name=path.name,peak=peak,size=len(blob),bounds=bounds,r2=scores,
                sha256=hashlib.sha256(blob).hexdigest(),
                cpu=[v/1e9 for v in (fit_ns,verify_ns,total-fit_ns-verify_ns-replay_ns,replay_ns)])


if __name__ == '__main__':
    check(ROOT,'PREREGISTRATION.sha256')
    (ROOT/'models').mkdir(exist_ok=True)
    jobs = [(p,f,n,a) for p in range(2) for f in range(5) for n in (32,128) for a in ARMS]
    with ProcessPoolExecutor(30) as pool:
        rows = list(pool.map(run,jobs))
    (ROOT/'results.json').write_text(json.dumps(rows,allow_nan=False,indent=1))
    print(len(rows),max(r['peak'] for r in rows),max(sum(r['cpu']) for r in rows),sys.version,np.__version__,xgb.__version__)
