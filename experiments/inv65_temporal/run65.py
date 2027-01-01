"""Run from repository root with the prepared UCI panel."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'

import sys
import json
import struct
import hashlib
from concurrent.futures import ProcessPoolExecutor
from time import process_time_ns as now
import numpy as np
from deploy65 import (ARMS,ROOT,CACHE,HEAD,REC,certify,certify_adapter,scale,
                      square,signal,unpack,query)
from runtime import pack_tree
from architecture.plastic_core.core import PlasticCore
import xgboost as xgb


def fit(code,x,y,seed,zero):
    if code in (b'A',b'Q'):
        core=PlasticCore(6,4,1,seed=seed,use_skip=True)
        s=core.allocate_slot(0)
        core.train_slot(s,x.astype('f'),y[:,None].astype('f'),epochs=0 if zero else 400,lr=.02)
        return b''.join(a.astype('<f4').tobytes() for a in (s.W1,s.b1,s.W2,s.w_skip,s.b2))
    if code==b'T':
        model=xgb.XGBRegressor(base_score=0.,max_depth=2,n_estimators=24,learning_rate=.15,
                               tree_method='hist',objective='reg:squarederror',n_jobs=1,random_state=seed)
        model.fit(x,y)
        return model.get_booster().get_dump(dump_format='json')
    a=x if code==b'L' else square(x)
    g=a-a.mean(0)
    w=np.linalg.solve(g.T@g+.1*np.eye(g.shape[1]),g.T@(y-y.mean()))
    return np.r_[w,y.mean()-a.mean(0)@w].astype('<f4').tobytes()


def compile_model(code,raw,records):
    if code in (b'A',b'Q'):
        half=np.frombuffer(raw,'<f4').astype('<f2').tobytes()
        if code==b'Q':
            return half,None
        bound=certify(raw,half)
        assert bound is not None
        return half+struct.pack('<d',bound)+raw,bound
    if code==b'C':
        upper=certify_adapter(records,raw)
        return raw+struct.pack('<d',upper),upper
    if code==b'T':
        return b''.join(pack_tree(json.loads(t)) for t in raw),None
    return raw,None


def run(job):
    index,name,n,arm=job
    with np.load(CACHE) as data:
        a=data[name]
    s,t=int(.55*len(a)),int(.75*len(a))
    first,second,test=a[s-512:s],a[t-n:t],a[t:]
    assert first[-1,0]+4<=second[0,0] and second[-1,0]+4<=test[0,0]
    start=now()
    lo=first[:,1:7].min(0).astype('<f4')
    span=np.ptp(first[:,1:7],axis=0).astype('<f4')
    content=lo.tobytes()+span.tobytes()
    records={}
    peak=0
    bounds=[]
    fit_ns=verify_ns=0
    first_kind=dict(N='A',Z='A',Q='Q',S='Q',L='L',D='L',T='T',X='T')[arm]
    second_kind=dict(N='C',Z='C',Q='D',L='D',T='D',S='Q',D='D',X='T')[arm]
    for phase,(block,kind) in enumerate(((first,first_kind),(second,second_kind))):
        x=scale(block[:,1:7],lo.astype(float),span.astype(float))
        if phase and arm in 'NQZLT':
            x=signal(records,x)
        code=kind.encode()
        for j in range(4):
            i=j+4*phase
            y=block[:,7+i]
            m=float(np.float32(y.mean()))
            sd=float(np.float32(max(y.std(),1e-6)))
            begin=now()
            raw=fit(code,x,(y-m)/sd,65000+10*index+i,arm=='Z')
            mid=now()
            payload,upper=compile_model(code,raw,records)
            content+=REC.pack(i,code,len(payload),m,sd)+payload
            peak=max(peak,HEAD.size+len(content)+(156 if kind in 'AQ' else 0))
            del raw
            bounds.append(upper)
            fit_ns+=mid-begin
            verify_ns+=now()-mid
        blob=HEAD.pack(b'I065',arm.encode(),4*(phase+1))+content
        records=unpack(blob)[3]
        if phase==0:
            previous=blob
    ready=now()
    scores=[]
    for i in range(8):
        y=test[:,7+i]
        p=query(blob,i,test[:,1:7])
        if i<4:
            assert np.array_equal(p,query(previous,i,test[:,1:7]))
        scores.append(float(1-np.mean((y-p)**2)/np.var(y)))
    end=now()
    (ROOT/'models'/f'{name}-{n}-{arm}.bin').write_bytes(blob)
    return dict(name=name,n=n,arm=arm,peak=peak,size=len(blob),bounds=bounds,r2=scores,
                cpu=[v/1e9 for v in (fit_ns,verify_ns,ready-start-fit_ns-verify_ns,end-ready)],
                windows=[len(a),s,t,len(test)])


if __name__=='__main__':
    for line in (ROOT/'PREREGISTRATION.sha256').read_text().splitlines():
        digest,name=line.split()
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
    with np.load(CACHE) as data:
        names=sorted(data.files)
    assert len(names)==15
    (ROOT/'models').mkdir(exist_ok=True)
    jobs=[(i,name,n,arm) for i,name in enumerate(names) for n in (32,128) for arm in ARMS]
    with ProcessPoolExecutor(30) as pool:
        rows=list(pool.map(run,jobs))
    (ROOT/'results.json').write_text(json.dumps(rows,allow_nan=False,indent=1))
    print(len(rows),max(r['peak'] for r in rows),max(sum(r['cpu']) for r in rows),sys.version,np.__version__,xgb.__version__)
