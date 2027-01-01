"""One independent job per series, adaptation size and arm."""
from deploy66 import (ARMS,BASE,CACHE,HEAD,PAIRS,REC,ROOT,check,diagnostic,
                      phi,query,scale,unpack,width)
import sys
import json
import struct
import hashlib
from concurrent.futures import ProcessPoolExecutor
from time import process_time_ns as now
import numpy as np
from run65 import fit,compile_model,xgb


def ridge(x,y):
    g=x-x.mean(0)
    w=np.linalg.solve(g.T@g+.1*np.eye(g.shape[1]),g.T@(y-y.mean()))
    return np.r_[w,y.mean()-x.mean(0)@w].astype('<f4').tobytes()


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
    peak=0
    bounds=[]
    fit_ns=verify_ns=0
    count=width(arm)
    kind=dict(N=b'A',Z=b'A',Q=b'Q',S=b'Q',L=b'L',D=b'L',T=b'T',X=b'T')[arm[0]]
    z=[]
    for phase,block in enumerate((first,second)):
        x=scale(block[:,1:7],lo.astype(float),span.astype(float))
        if phase:
            kind={'S':b'Q','X':b'T','D':b'D'}.get(arm,b'R')
            if kind==b'R':
                x=phi(src,x)
        for j in range(4 if phase else count):
            i=j+phase*count
            if phase or j<4:
                y=block[:,7+4*phase+j]
                seed=65000+10*index+4*phase+j
            else:
                p,q=PAIRS[j-4]
                y=z[p]*z[q]
                seed=66000+10*index+j-4
            m=float(np.float32(y.mean()))
            sd=float(np.float32(max(y.std(),1e-6)))
            target=(y-m)/sd
            if not phase and j<4:
                z.append(target)
            begin=now()
            raw=ridge(x,target) if kind==b'R' else fit(kind,x,target,seed,arm=='Z14')
            mid=now()
            if kind==b'R':
                upper=check(src,raw) if arm[0] in 'NZ' else None
                payload=raw+(struct.pack('<d',upper) if upper is not None else b'')
            else:
                payload,upper=compile_model(kind,raw,{})
            content+=REC.pack(i,kind,len(payload),m,sd)+payload
            peak=max(peak,HEAD.size+len(content)+(156 if kind in (b'A',b'Q') else 0))
            bounds.append(upper)
            del raw
            fit_ns+=mid-begin
            verify_ns+=now()-mid
        blob=HEAD.pack(b'I066',arm.encode(),count+phase*4)+content
        if not phase:
            previous=blob
            _,low,ranges,src=unpack(blob)
    ready=now()
    scores=[]
    for j in range(8):
        i=j if j<4 else count+j-4
        y=test[:,7+j]
        p=query(blob,i,test[:,1:7])
        if j<4:
            assert np.array_equal(p,query(previous,i,test[:,1:7]))
        scores.append(float(1-np.mean((y-p)**2)/np.var(y)))
    end=now()
    diag=diagnostic(src,low,ranges,first,test)
    stop=now()
    (ROOT/'models'/f'{name}-{n}-{arm}.bin').write_bytes(blob)
    return dict(name=name,n=n,arm=arm,peak=peak,size=len(blob),bounds=bounds,r2=scores,
                cpu=[v/1e9 for v in (fit_ns,verify_ns,ready-start-fit_ns-verify_ns,end-ready,stop-end)],
                test=len(test),diag=diag)


if __name__=='__main__':
    assert hashlib.sha256(CACHE.read_bytes()).hexdigest()=='e674a6b369adabc85d386e0582a15641c8485f945615bfbe38ab852ec0c8a1cd'
    assert hashlib.sha256((ROOT/'PREREGISTRATION.md').read_bytes()).hexdigest()==(ROOT/'PREREGISTRATION.sha256').read_text().split()[0]
    with np.load(CACHE) as data:
        names=sorted(data.files)
    assert len(names)==15
    (ROOT/'models').mkdir(exist_ok=True)
    jobs=[(i,name,n,arm) for i,name in enumerate(names) for n in (32,128) for arm in ARMS]
    with ProcessPoolExecutor(30) as pool:
        rows=list(pool.map(run,jobs))
    (ROOT/'results.json').write_text(json.dumps(rows,allow_nan=False,indent=1))
    print(len(rows),max(r['peak'] for r in rows),max(sum(r['cpu']) for r in rows),sys.version,np.__version__,xgb.__version__)
