"""Run from repository root with INV-65 panel and INV-60 dependencies."""
from deploy68 import (ROOT,CACHE,NEW,OLD,HEADER,PARAM,CERT,scale,verify_head,zero,
                      infer,source_code,metrics)
from head import learn
from gate import gate
import run67
from time import process_time_ns as now
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import struct
import json
import hashlib
import sys


def run(job):
    index,name,n,arm=job
    if arm in OLD:
        run67.ROOT=ROOT
        return run67.run(job)
    code=source_code(arm)
    with np.load(CACHE) as data:
        a=data[name]
    s,t=int(.55*len(a)),int(.75*len(a))
    first,second,test=a[s-512:s],a[t-n:t],a[t:]
    assert first[-1,0]+4<=second[0,0] and second[-1,0]+4<=test[0,0]
    start=now()
    lo=first[:,1:7].min(0).astype('<f4')
    span=np.ptp(first[:,1:7],axis=0).astype('<f4')
    m=first[:,7:11].mean(0).astype('<f4')
    sd=np.maximum(first[:,7:11].std(0),1e-6).astype('<f4')
    fixed=lo.tobytes()+span.tobytes()+np.stack((m,sd)).tobytes()
    x=scale(first[:,1:7],lo.astype(float),span.astype(float))
    y=(first[:,7:11]-m)/sd
    active=0
    bounds=[]
    if code in 'KR':
        src=run67.source(x,y,index,code)
        fitted=now()
    else:
        raw=run67.train(x,y,67000+index,code)
        fitted=now()
        src,bounds=run67.export(raw,code)
        active=0 if code in CERT else len(raw)
        if code in CERT:
            orig=zero(raw,'f',code)
            stored=zero(src[:2*PARAM],'e',code)
        del raw
    content=fixed+src
    prior=HEADER.pack(b'I068',arm.encode(),4,len(src))+content
    peak=len(prior)+active
    compiled=now()
    _,scenarios=infer(prior,second[:,1:7])
    verification=0
    for j in range(4):
        target=second[:,11+j]
        center=float(np.float32(target.mean()))
        spread=float(np.float32(max(target.std(),1e-6)))
        coeff=learn(scenarios,(target-center)/spread,68000+10*index+j,0 if arm=='U0' else 300)
        mark=now()
        content+=struct.pack('<Bff',4+j,center,spread)+coeff
        if code in CERT:
            upper=verify_head(bounds[0],coeff,orig,stored)
            bounds.append(upper)
            content+=struct.pack('<d',upper)
        verification+=now()-mark
    blob=HEADER.pack(b'I068',arm.encode(),8,len(src))+content
    peak=max(peak,len(blob))
    ready=now()
    pred,paths=infer(blob,test[:,1:7])
    old,_=infer(prior,test[:,1:7])
    assert np.array_equal(old,pred[:,:4])
    truth=test[:,7:15]
    scores=1-np.mean((pred-truth)**2,axis=0)/np.var(truth,axis=0)
    end=now()
    quality=metrics(paths,(truth[:,:4]-m)/sd)
    stop=now()
    (ROOT/'models'/f'{name}-{n}-{arm}.bin').write_bytes(blob)
    return dict(name=name,n=n,arm=arm,size=len(blob),peak=peak,bounds=bounds,r2=scores.tolist(),
                cpu=[v/1e9 for v in (fitted-start,compiled-fitted+verification,ready-compiled-verification,end-ready,stop-end)],
                quality=quality,test=len(test))


if __name__=='__main__':
    assert hashlib.sha256(CACHE.read_bytes()).hexdigest()=='e674a6b369adabc85d386e0582a15641c8485f945615bfbe38ab852ec0c8a1cd'
    assert hashlib.sha256((ROOT/'PREREGISTRATION.md').read_bytes()).hexdigest()==(ROOT/'PREREGISTRATION.sha256').read_text().split()[0]
    gate()
    with np.load(CACHE) as data:
        names=sorted(data.files)
    assert len(names)==15
    (ROOT/'models').mkdir(exist_ok=True)
    jobs=[(i,name,n,arm) for i,name in enumerate(names) for n in (32,128) for arm in (*NEW,*OLD)]
    with ProcessPoolExecutor(30) as pool:
        rows=list(pool.map(run,jobs))
    (ROOT/'results.json').write_text(json.dumps(rows,allow_nan=False,indent=1))
    print(len(rows),max(r['peak'] for r in rows),max(sum(r['cpu']) for r in rows),sys.version,np.__version__,run67.xgb.__version__)
