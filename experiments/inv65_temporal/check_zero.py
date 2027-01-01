"""Independent reconstruction of Z using no archive or training code."""
import json
from pathlib import Path
import numpy as np

saved={(r['name'],r['n']):r['r2'] for r in json.loads(Path('research/INV-65/results.json').read_text()) if r['arm']=='Z'}
with np.load('data/downloads/public_benchmarks/inv65/panel.npz') as data:
    for index,name in enumerate(sorted(data.files)):
        a=data[name]
        s,t=int(.55*len(a)),int(.75*len(a))
        past=a[s-512:s]
        x=past[:,1:7]
        low=x.min(0).astype('f').astype(float)
        span=np.ptp(x,axis=0).astype('f').astype(float)
        assert np.all(span>0)
        x=np.clip(2*(a[:,1:7]-low)/span-1,-1,1)
        cols=[]
        for i in range(4):
            rng=np.random.default_rng(65000+10*index+i)
            w=(rng.standard_normal((6,4))*np.sqrt(2/6)).astype('f').astype('e').astype(float)
            v=(rng.standard_normal(4)*np.sqrt(.5)).astype('f').astype('e').astype(float)
            cols.append(np.maximum(0,x@w)@v)
        z=np.clip(np.array(cols).T/3,-1,1)
        phi=np.column_stack([z]+[z[:,i]*z[:,j] for i in range(4) for j in range(i,4)])
        for n in (32,128):
            for i in range(8):
                tr=past if i<4 else a[t-n:t]
                y=tr[:,7+i]
                m=float(np.float32(y.mean()))
                sd=float(np.float32(max(y.std(),1e-6)))
                if i<4:
                    out=cols[i][t:]
                else:
                    # Augmented least squares, intercept not penalized.
                    design=np.column_stack((phi[t-n:t],np.ones(n)))
                    reg=np.column_stack((np.eye(14)*np.sqrt(.1),np.zeros(14)))
                    w=np.linalg.lstsq(np.vstack((design,reg)),np.r_[(y-m)/sd,np.zeros(14)],rcond=None)[0]
                    w=w.astype('f').astype(float)
                    out=phi[t:]@w[:-1]+w[-1]
                target=a[t:,7+i]
                r2=1-np.sum((target-m-sd*out)**2)/np.sum((target-target.mean())**2)
                assert np.isclose(r2,saved[name,n][i],atol=1e-7,rtol=1e-7)
                if r2>=.5:
                    print(name,n,i,round(r2,5))
print('240 zero-source scores reproduced')
