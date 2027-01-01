"""INV-63, run from repository root with the prepared INV-62 cache."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'

import hashlib
import json
import math
import struct
import sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path
from time import process_time_ns
import numpy as np

BASE=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(BASE),str(BASE/'experiments/inv62_recycling')]
from archive62 import entries, eval_body, features, query
from bounds import certify
from architecture.plastic_core.core import PlasticCore

ROOT=BASE/'research/INV-63'
OLD=BASE/'research/INV-62'
CACHE=BASE/'data/downloads/public_benchmarks/inv62.npz'
HEAD=struct.Struct('<4scBH')
SIZE={'N':16,'Z':8,'B':8,'L':28,'D':112,'S':86}
AUX={'Z':1170,'B':28}
ARMS='NZBLDS'


def stream(seed):
    with np.load(CACHE) as data:
        order=np.random.default_rng(6200).permutation(data.files)
        rng=np.random.default_rng(seed)
        start=(seed-6201)*50
        out=[]
        for k in order[start:start+50]:
            a=data[k].astype(float)
            cut=int(.7*len(a))
            out.append((bytes.fromhex(k),a[rng.choice(cut,150,replace=False)],a[cut:]))
        return out


def ridge(x,y):
    g=x-x.mean(0)
    w=np.linalg.solve(g.T@g+.1*np.eye(x.shape[1]),g.T@(y-y.mean()))
    return np.r_[w,y.mean()-x.mean(0)@w].astype('<f4')


def standardized(y):
    m=float(np.float32(y.mean()))
    sd=float(np.float32(max(y.std(),1e-6)))
    return (y-m)/sd,m,sd


def transfer(arm,x,origin,aux):
    if arm in 'LD':
        return features(x,arm.encode())
    if arm=='B':
        p=np.frombuffer(aux,'<f4').astype(float)
        return (x@p[:-1]+p[-1])[:,None]
    bodies=([b[:78] for *_,b in entries(origin)] if arm=='N'
            else [aux[i:i+78] for i in range(0,len(aux),78)])
    assert len(bodies)==15
    return np.mean([eval_body(b'Q',b,x) for b in bodies],axis=0)[:,None]


def infer(blob,key,x):
    magic,letter,count,length=HEAD.unpack_from(blob)
    arm=letter.decode()
    assert magic==b'I063' and np.max(np.abs(x))<=1
    offset=HEAD.size+length
    origin=blob[HEAD.size:offset]
    aux=blob[offset:offset+AUX.get(arm,0)]
    offset+=len(aux)
    step=8+SIZE[arm]
    assert len(blob)==offset+step*count
    for pos in range(offset,len(blob),step):
        if blob[pos:pos+8]!=key:
            continue
        b=blob[pos+8:pos+step]
        if arm=='S':
            m,sd=struct.unpack_from('<ff',b)
            return m+sd*eval_body(b'Q',b[8:],x)
        p=np.frombuffer(b[:8] if arm=='N' else b,'<f4').astype(float)
        return transfer(arm,x,origin,aux)@p[:-1]+p[-1]
    return query(origin,key,x)


def fit_scratch(x,y,seed):
    core=PlasticCore(6,4,1,seed=seed,use_skip=True)
    s=core.allocate_slot(0)
    target,m,sd=standardized(y)
    core.train_slot(s,x.astype('f'),target[:,None].astype('f'),epochs=400,lr=.02)
    return struct.pack('<ff',m,sd)+b''.join(a.astype('<f2').tobytes() for a in (s.W1,s.b1,s.W2,s.w_skip,s.b2))


def score(y,p):
    return float(1-np.mean((y-p)**2)/np.var(y))


def run(job):
    seed,n,arm,cost=job
    tasks=stream(seed)
    origin=(OLD/'models'/f'{seed}-A.bin').read_bytes()
    zero=(OLD/'models'/f'{seed}-Z.bin').read_bytes() if arm=='Z' else None
    start=process_time_ns()
    donors=list(entries(origin))
    assert len(donors)==15 and len(origin)==3931
    errors=[]
    for i,(k,kind,m,sd,b) in enumerate(donors):
        assert k==tasks[i][0] and kind==b'A'
        upper=certify(b[86:],b[:78])
        assert upper is not None and upper==struct.unpack_from('<d',b,78)[0]
        errors.append(Fraction(upper))
    bound=sum(errors)/15
    verified=process_time_ns()
    aux=b''
    if arm=='B':
        aux=np.mean([ridge(a[:,:6],standardized(a[:,6])[0]) for _,a,_ in tasks[:15]],axis=0,dtype=float).astype('<f4').tobytes()
    elif arm=='Z':
        for i,(key,_,_,_,b) in enumerate(list(entries(zero))[:15]):
            s=PlasticCore(6,4,1,seed=seed*100+i,use_skip=True).allocate_slot(0)
            raw=b''.join(a.astype('<f2').tobytes() for a in (s.W1,s.b1,s.W2,s.w_skip,s.b2))
            assert key==tasks[i][0] and b[:78]==raw
            aux+=raw
    assert len(aux)==AUX.get(arm,0)
    ready=process_time_ns()
    archive=origin+aux
    results=[]
    for i,(key,a,_) in enumerate(tasks[15:],15):
        x,y=a[:n,:6],a[:n,6]
        upper=None
        if arm=='S':
            body=fit_scratch(x,y,seed*100+i)
        else:
            p=ridge(transfer(arm,x,origin,aux),y)
            body=p.tobytes()
            if arm=='N':
                exact=abs(Fraction(float(p[0])))*bound
                upper=math.nextafter(float(exact),math.inf)
                assert exact<=Fraction(upper)<=Fraction(3,10)
                body+=struct.pack('<d',upper)
        assert len(body)==SIZE[arm]
        archive+=key+body
        results.append(dict(key=key.hex(),bound=upper))
    blob=HEAD.pack(b'I063',arm.encode(),35,len(origin))+archive
    peak=len(blob)+(156 if arm=='S' else 0)
    assert peak<=8192
    trained=process_time_ns()
    for r,(k,_,a) in zip(results,tasks[15:]):
        r['r2']=score(a[:,6],infer(blob,k,a[:,:6]))
    done=process_time_ns()
    path=ROOT/'models'/f'{seed}-{n}-{arm}.bin'
    path.write_bytes(blob)
    assert path.read_bytes()==blob
    return dict(seed=seed,n=n,arm=arm,bytes=len(blob),peak=peak,source_cpu=cost,
                cpu=[(b-a)*1e-9 for a,b in zip([start,verified,ready,trained],[verified,ready,trained,done])],
                tasks=results)


if __name__=='__main__':
    assert hashlib.sha256((ROOT/'PREREGISTRATION.md').read_bytes()).hexdigest()==(ROOT/'PREREGISTRATION.sha256').read_text().split()[0]
    assert hashlib.sha256(CACHE.read_bytes()).hexdigest()=='574cb7148032088c8acb166b6965bd52b1dcdf7653c30ad8e17752b6d2245386'
    (ROOT/'models').mkdir(exist_ok=True)
    costs={r['seed']:r['total'] for r in json.loads((OLD/'results.json').read_text()) if r['arm']=='A'}
    jobs=[(s,n,a,costs[s]) for a in 'SNZBLD' for n in (8,32,128) for s in range(6201,6210)]
    with ProcessPoolExecutor(min(os.cpu_count() or 2,10)) as pool:
        rows=list(pool.map(run,jobs))
    (ROOT/'results.json').write_text(json.dumps(rows,allow_nan=False,indent=1))
    print(len(rows),max(r['peak'] for r in rows),max(sum(r['cpu'])+r['source_cpu'] for r in rows),sys.version,np.__version__)
