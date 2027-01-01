"""Independent post-run check of the Z control and the two primary forecast contrasts."""
from pathlib import Path
from itertools import combinations,combinations_with_replacement
import json
import numpy as np

root=Path('research/INV-67')
rows=json.loads((root/'results.json').read_text())
saved={(r['name'],r['arm'],r['n']):r for r in rows}
with np.load('data/downloads/public_benchmarks/inv65/panel.npz') as data:
    for index,name in enumerate(sorted(data.files)):
        a=data[name]
        s,t=int(.55*len(a)),int(.75*len(a))
        past=a[s-512:s]
        x=past[:,1:7]
        low=x.min(0).astype('f').astype(float)
        span=np.ptp(x,axis=0).astype('f').astype(float)
        x=np.clip(2*(a[:,1:7]-low)/span-1,-1,1)
        m=past[:,7:11].mean(0).astype('f').astype(float)
        sd=past[:,7:11].std(0).astype('f').astype(float)
        rng=np.random.default_rng(67000+index)
        first=rng.normal(0,np.sqrt(2/6),(6,12)).astype('f').astype('e').astype(float)
        last=rng.normal(0,.15,(12,64)).astype('f').astype('e').astype(float)
        out=(np.maximum(0,x@first)@last).reshape(-1,16,4)
        mu=out.mean(1)
        u=np.clip(mu/3,-1,1)
        rng=np.random.default_rng(67)
        proj=rng.uniform(-.25,.25,(24,4)).astype('e').astype(float)
        bias=rng.uniform(-.5,.5,24).astype('e').astype(float)
        cols=[u[:,i]*u[:,j] for i,j in combinations_with_replacement(range(4),2)]
        v=np.clip(out/3,-1,1)
        cols.extend(np.maximum(0,v@w+b).mean(1) for w,b in zip(proj,bias))
        design=np.column_stack([u,*cols])
        for n in (32,128):
            pred=[v for v in (m+sd*mu[t:]).T]
            for i in range(4):
                y=a[t-n:t,11+i]
                mean=float(np.float32(y.mean()))
                std=float(np.float32(max(y.std(),1e-6)))
                z=np.column_stack((design[t-n:t],np.ones(n)))
                reg=np.column_stack((np.eye(38)*np.sqrt(.1),np.zeros(38)))
                w=np.linalg.lstsq(np.vstack((z,reg)),np.r_[(y-mean)/std,np.zeros(38)],rcond=None)[0]
                w=w.astype('f').astype(float)
                pred.append(mean+std*(design[t:]@w[:-1]+w[-1]))
            truth=a[t:,7:15]
            scores=1-np.mean((truth-np.array(pred).T)**2,axis=0)/np.var(truth,axis=0)
            assert np.allclose(scores,saved[name,'Z',n]['r2'],atol=1e-7,rtol=1e-7)
        truth=(a[t:,7:11]-m)/sd
        for arm in 'GPA':
            raw=(root/'models'/f'{name}-32-{arm}.bin').read_bytes()
            p=np.frombuffer(raw,'<f2',448 if arm=='A' else 916,328).astype(float)
            if arm=='A':
                paths=x[t:]@p[:384].reshape(6,64)+p[384:]
            else:
                h=np.maximum(0,x[t:]@p[:72].reshape(6,12)+p[72:84])
                paths=h@p[84:852].reshape(12,64)+p[852:]
            paths=paths.reshape(-1,16,4)
            if arm=='P':
                paths=np.stack([paths[:,(np.arange(16)-k)%16,i] for i,k in enumerate([0,3,7,11])],axis=2)
            es=np.linalg.norm(paths-truth[:,None,:],axis=2).mean()
            es-=sum(np.linalg.norm(paths[:,i]-paths[:,j],axis=1).mean() for i,j in combinations(range(16),2))/256
            vs=np.mean([(np.abs(paths[:,:,i]-paths[:,:,j]).mean(1)-np.abs(truth[:,i]-truth[:,j]))**2 for i,j in combinations(range(4),2)])
            assert np.allclose([es,vs],saved[name,arm,32]['quality'],atol=1e-9,rtol=1e-8)
print('240 zero-source scores and 45 pairs of probabilistic scores reproduced')
