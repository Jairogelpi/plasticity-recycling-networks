"""Run independent INV-67 jobs on the INV-65 panel."""
from deploy67 import (ROOT,CACHE,HEAD,NEW,LEGACY,CERT,PARAM,scale,features,
                      generate,unpack,infer,metrics,certify,certify_head,exact_features,zero)
import json
import hashlib
import math
import sys
import struct
from concurrent.futures import ProcessPoolExecutor
from time import process_time_ns as now
import numpy as np
import run66
from run65 import fit,compile_model,xgb


def loss_grad(y,t):
    # d/dy of E||Y-t|| - 1/2 E||Y-Y'|| for equiprobable atoms.
    a=y-t[:,None,:]
    diff=y[:,:,None,:]-y[:,None,:,:]
    def norm(v):
        return np.sqrt(np.einsum('...i,...i->...',v,v)+1e-8)
    d=norm(diff)
    g=a/norm(a)[:,:,None]-np.einsum('bijk,bij->bik',diff,1/d)/y.shape[1]
    return (norm(a).mean()-.5*d.mean()),g/(len(y)*y.shape[1])


def train(x,y,seed,arm):
    rng=np.random.default_rng(seed)
    if arm=='A':
        params=[rng.normal(0,.15,(6,64)),np.zeros(64)]
    else:
        params=[rng.normal(0,math.sqrt(2/6),(6,12)),np.zeros(12),
                rng.normal(0,.15,(12,64)),np.zeros(64)]
    params=[p.astype('f') for p in params]
    m=[np.zeros_like(p) for p in params]
    v=[np.zeros_like(p) for p in params]
    x,y=x.astype('f'),y.astype('f')
    for step in range(1,1 if arm=='Z' else 601):
        idx=rng.integers(len(x),size=32)
        a=x[idx]
        h=a if arm=='A' else np.maximum(0,a@params[0]+params[1])
        out=h@params[-2]+params[-1]
        _,g=loss_grad(out.reshape(-1,16,4),y[idx])
        g=g.reshape(-1,64)
        grads=[h.T@g,g.sum(0)]
        if arm!='A':
            gh=(g@params[-2].T)*(h>0)
            grads=[a.T@gh,gh.sum(0)]+grads
        for j,(p,grad) in enumerate(zip(params,grads)):
            m[j]=.9*m[j]+.1*grad
            v[j]=.999*v[j]+.001*grad**2
            p-=.005*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
    return b''.join(p.astype('<f4',copy=False).tobytes() for p in params)


def export(raw,arm):
    half=np.frombuffer(raw,'<f4').astype('<f2').tobytes()
    if arm in CERT:
        d=certify(raw,half,arm)
        return half+raw+struct.pack('<dd',d,2*d),[d,2*d]
    return half,[]


def source(x,y,index,arm):
    if arm=='K':
        ids=np.linspace(0,511,320,dtype=int)
        return np.column_stack((x,y))[ids].astype('<f2').tobytes()
    assert arm=='R'
    src=b''
    for j in range(4):
        raw=fit(b'T',x[:384],y[:384,j],65000+10*index+j,False)
        b,_=compile_model(b'T',raw,{})
        src+=struct.pack('<H',len(b))+b
    base=generate('R',src+bytes(128),x[384::8])[:,0,:]
    residuals=y[384::8]-base
    return src+(residuals-residuals.mean(0)).astype('<f2').tobytes()


def run(job):
    index,name,n,arm=job
    if arm in LEGACY:
        run66.ROOT=ROOT
        return run66.run(job)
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
    scales=np.stack((m,sd))
    rng=np.random.default_rng(67)
    proj=np.column_stack((rng.uniform(-.25,.25,(24,4)),rng.uniform(-.5,.5,24))).astype('<f2')
    fixed=lo.tobytes()+span.tobytes()+scales.tobytes()+proj.tobytes()
    x=scale(first[:,1:7],lo.astype(float),span.astype(float))
    y=(first[:,7:11]-m)/sd
    active=0
    bounds=[]
    if arm in 'KR':
        src=source(x,y,index,arm)
        fitted=now()
    else:
        raw=train(x,y,67000+index,arm)
        fitted=now()
        src,bounds=export(raw,arm)
        active=0 if arm in CERT else len(raw)
        if arm in CERT:
            orig=exact_features(zero(raw,'f',arm),proj)
            stored=exact_features(zero(src[:2*PARAM],'e',arm),proj)
        del raw
    content=fixed+src
    prior=HEAD.pack(b'I067',arm.encode(),4,len(src))+content
    peak=len(prior)+active
    compiled=now()
    _,scenarios=infer(prior,second[:,1:7])
    h=features(scenarios,proj.astype(float))
    verification=0
    for j in range(4):
        target=second[:,11+j]
        center=float(np.float32(target.mean()))
        spread=float(np.float32(max(target.std(),1e-6)))
        coeff=run66.ridge(h,(target-center)/spread)
        mark=now()
        content+=struct.pack('<Bff',4+j,center,spread)+coeff
        if arm in CERT:
            upper=certify_head(bounds[0],proj,coeff,orig,stored)
            bounds.append(upper)
            content+=struct.pack('<d',upper)
        verification+=now()-mark
    blob=HEAD.pack(b'I067',arm.encode(),8,len(src))+content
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
    with np.load(CACHE) as data:
        names=sorted(data.files)
    assert len(names)==15
    (ROOT/'models').mkdir(exist_ok=True)
    jobs=[(i,name,n,arm) for i,name in enumerate(names) for n in (32,128) for arm in (*NEW,*LEGACY)]
    with ProcessPoolExecutor(30) as pool:
        rows=list(pool.map(run,jobs))
    (ROOT/'results.json').write_text(json.dumps(rows,allow_nan=False,indent=1))
    print(len(rows),max(r['peak'] for r in rows),max(sum(r['cpu']) for r in rows),sys.version,np.__version__,xgb.__version__)
