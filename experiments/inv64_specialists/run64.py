"""INV-64. All six arms start from the same raw streams with no stored models."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'

import sys
import struct
import math
import json
import hashlib
from pathlib import Path
from fractions import Fraction
from concurrent.futures import ProcessPoolExecutor
from time import process_time_ns as now
import numpy as np

BASE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(BASE/'experiments/inv63_transfer'))
from run63 import stream, CACHE, ridge, standardized, score, PlasticCore
from archive62 import entries, empty, append, eval_body as legacy_eval
from bounds import certify

ROOT=BASE/'research/INV-64'
ARMS=('N3','N15','L3','L15','P3','Z3')
HEADER=struct.Struct('<4s3sHB')
ALL=tuple(range(15))


def loo(values,y):
    # Diagonal of the ridge smoother with an unpenalized intercept.
    x=values-values.mean(axis=0)
    denom=(x*x).sum(axis=0)+.1
    fitted=y.mean()+x*((y-y.mean())@x/denom)
    h=1/len(y)+x*x/denom
    return np.mean(((y[:,None]-fitted)/(1-h))**2,axis=0)


def learn(x,y,seed,steps):
    core=PlasticCore(6,4,1,seed=seed,use_skip=True)
    s=core.allocate_slot(0)
    core.train_slot(s,x.astype('f'),y[:,None].astype('f'),epochs=steps,lr=.02)
    return b''.join(a.astype('<f4').tobytes() for a in (s.W1,s.b1,s.W2,s.w_skip,s.b2))


def compile_source(raw):
    half=np.frombuffer(raw,'<f4').astype('<f2').tobytes()
    upper=certify(raw,half)
    assert upper is not None
    return half+struct.pack('<d',upper)+raw


def eval_body(kind,body,x):
    if kind==b'L':
        w=np.frombuffer(body,'<f4').astype(float)
        assert len(w)==7
        return x@w[:-1]+w[-1]
    return legacy_eval(kind,body,x)


def query(src,key,x):
    for k,kind,m,sd,body in entries(src):
        if k==key:
            return m+sd*eval_body(kind,body,x)
    raise KeyError(key)


def project(records,x,ids):
    if len(ids)==15 and records[0][1]==b'L':
        w=np.mean([np.frombuffer(b,'<f4') for *_,b in records],axis=0,dtype=float).astype('<f4')
        return eval_body(b'L',w.tobytes(),x)
    return np.mean([eval_body(records[i][1],records[i][4],x) for i in ids],axis=0)


def target_bound(records,ids,slope):
    errors=[Fraction(struct.unpack_from('<d',records[i][4],78)[0]) for i in ids]
    exact=abs(Fraction(float(slope)))*sum(errors)/len(ids)
    upper=math.nextafter(float(exact),math.inf)
    assert exact<=Fraction(upper)<=Fraction(3,10)
    return upper


def infer(blob,key,x):
    magic,code,size,count=HEADER.unpack_from(blob)
    assert magic==b'I064' and np.max(np.abs(x))<=1
    code=code.rstrip(b'\0')
    offset=HEADER.size+size
    src=blob[HEADER.size:offset]
    routed=code.endswith(b'3')
    step=16+3*routed+8*(not code.startswith(b'L'))
    assert len(blob)==offset+step*count
    for j in range(offset,len(blob),step):
        if blob[j:j+8]==key:
            slope,intercept=struct.unpack_from('<ff',blob,j+8)
            ids=tuple(blob[j+16:j+19]) if routed else ALL
            return slope*project(list(entries(src)),x,ids)+intercept
    return query(src,key,x)


def run(job):
    seed,n,arm=job
    tasks=stream(seed)
    start=now()
    src=empty(seed)
    linear=arm.startswith('L')
    costs=[0,0]
    for i,(key,a,_) in enumerate(tasks[:15]):
        y,m,sd=standardized(a[:,6])
        x=a[:,:6]
        if linear:
            body=ridge(x,y).tobytes()
        else:
            raw=learn(x,y,seed*100+i,0 if arm=='Z3' else 400)
        mid=now()
        if not linear:
            body=compile_source(raw)
            del raw
        src=append(src,key,b'L' if linear else b'A',m,sd,body,i+1)
        costs[1]+=now()-mid
    records=list(entries(src))
    acquired=now()
    costs[0]=acquired-start-costs[1]
    archive=HEADER.pack(b'I064',arm.encode(),len(src),35)+src
    details=[]
    for key,a,_ in tasks[15:]:
        x,y=a[:n,:6],a[:n,6]
        ids=ALL
        if arm.endswith('3'):
            values=np.column_stack([eval_body(k,b,x) for _,k,_,_,b in records])
            best=np.argsort(loo(values,y),kind='stable')[:3]
            ids=tuple(map(int,(best+(7 if arm=='P3' else 0))%15))
        p=ridge(project(records,x,ids)[:,None],y)
        bound=None if linear else target_bound(records,ids,p[0])
        archive+=key+p.tobytes()+(bytes(ids) if len(ids)==3 else b'')
        if not linear:
            archive+=struct.pack('<d',bound)
        details.append(dict(key=key.hex(),ids=ids if len(ids)==3 else None,bound=bound))
    peak=max(len(archive),HEADER.size+len(src)+(28 if linear else 156))
    assert peak<=8192
    ready=now()
    for i,(key,_,a) in enumerate(tasks):
        v=score(a[:,6],infer(archive,key,a[:,:6]))
        assert math.isfinite(v)
        if i<15:
            details.append(dict(key=key.hex(),r2=v))
        else:
            details[i-15]['r2']=v
    done=now()
    costs.extend([ready-acquired,done-ready])
    (ROOT/'models'/f'{seed}-{n}-{arm}.bin').write_bytes(archive)
    return dict(seed=seed,n=n,arm=arm,peak=peak,size=len(archive),cpu=[c/1e9 for c in costs],
                source=details[35:],targets=details[:35])


if __name__=='__main__':
    assert hashlib.sha256(CACHE.read_bytes()).hexdigest()=='574cb7148032088c8acb166b6965bd52b1dcdf7653c30ad8e17752b6d2245386'
    assert hashlib.sha256((ROOT/'PREREGISTRATION.md').read_bytes()).hexdigest()==(ROOT/'PREREGISTRATION.sha256').read_text().split()[0]
    (ROOT/'models').mkdir(exist_ok=True)
    jobs=[(s,n,a) for s in range(6201,6210) for n in (8,32,128) for a in ARMS]
    with ProcessPoolExecutor(30) as pool:
        rows=list(pool.map(run,jobs))
    (ROOT/'results.json').write_text(json.dumps(rows,allow_nan=False,indent=1))
    print(len(rows),max(r['peak'] for r in rows),max(sum(r['cpu']) for r in rows),sys.version,np.__version__)
