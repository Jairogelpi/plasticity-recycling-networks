"""Independent zero-step replay and covariance audit without trainer or runtime imports."""
from pathlib import Path
from itertools import combinations,combinations_with_replacement
import json
import numpy as np
import struct
from fractions import Fraction

root=Path('research/INV-66')
log={(r['name'],r['arm'],r['n']):r for r in json.loads((root/'results.json').read_text())}
pairs=[(i,i) for i in range(4)]+list(combinations(range(4),2))


def norm(y):
    return float(np.float32(y.mean())),float(np.float32(max(y.std(),1e-6)))


def powers(z):
    return np.column_stack([z]+[z[:,i]*z[:,j] for i,j in pairs])


def invalid(name,x):
    raw=(root/'models'/f'{name}-32-N14.bin').read_bytes()
    pos=56
    outputs=[]
    for j in range(14):
        key,k,size,m,sd=struct.unpack_from('<BcHff',raw,pos)
        assert j==key and size==242 and k==b'A'
        w=np.frombuffer(raw,'<f2',39,pos+12).astype(float)
        pos+=12+size
        p=x@w[32:38]+w[38]
        for h in range(4):
            p+=np.maximum(0,x@w[h:24:4]+w[24+h])*w[28+h]
        outputs.append(np.clip(p/3,-1,1) if j<4 else (m+sd*p)/9)
    mat=np.empty((len(x),4,4))
    for j,(a,b) in enumerate(pairs):
        v=outputs[4+j]-outputs[a]*outputs[b]
        mat[:,a,b]=mat[:,b,a]=np.clip(v,0 if a==b else -1,1)
    assert (np.linalg.eigvalsh(mat)[:,0]<-1e-8).sum()==log[name,'N14',32]['diag']['indefinite']
    # Exact negative principal minor of the represented binary64 signals.
    for i in range(4):
        for j in range(i+1,4):
            idx=np.where(mat[:,i,i]*mat[:,j,j]-mat[:,i,j]**2 < -1e-7)[0]
            if len(idx):
                a=mat[idx[0]]
                assert Fraction(a[i,i])*Fraction(a[j,j])<Fraction(a[i,j])**2
                return True
    return False


with np.load('data/downloads/public_benchmarks/inv65/panel.npz') as data:
    witnesses=0
    for series,name in enumerate(sorted(data.files)):
        a=data[name]
        s,t=int(.55*len(a)),int(.75*len(a))
        past=a[s-512:s]
        x=past[:,1:7]
        low=x.min(0).astype('f').astype(float)
        span=np.ptp(x,axis=0).astype('f').astype(float)
        x=np.clip(2*(a[:,1:7]-low)/span-1,-1,1)
        witnesses+=invalid(name,x[t:])
        preds=[]
        src=[]
        for i in range(14):
            if i<4:
                y=past[:,7+i]
                m,sd=norm(y)
                src.append((y-m)/sd)
                seed=65000+10*series+i
            else:
                j,k=pairs[i-4]
                m,sd=norm(src[j]*src[k])
                seed=66000+10*series+i-4
            rng=np.random.default_rng(seed)
            w=(rng.standard_normal((6,4))*np.sqrt(2/6)).astype('f').astype('e').astype(float)
            v=(rng.standard_normal(4)*np.sqrt(.5)).astype('f').astype('e').astype(float)
            preds.append(m+sd*(np.maximum(0,x@w)@v))
        u=np.column_stack([np.clip((preds[j]-norm(past[:,7+j])[0])/(3*norm(past[:,7+j])[1]),-1,1) for j in range(4)])
        add=[np.clip(preds[4+h]/9-u[:,i]*u[:,j],0 if i==j else -1,1) for h,(i,j) in enumerate(pairs)]
        design=np.column_stack([u]+[u[:,i]*u[:,j] for i,j in combinations_with_replacement(range(4),2)]+add)
        for n in (32,128):
            for i in range(8):
                if i<4:
                    p=preds[i][t:]
                else:
                    y=a[t-n:t,7+i]
                    m,sd=norm(y)
                    z=np.column_stack((design[t-n:t],np.ones(n)))
                    reg=np.column_stack((np.eye(24)*np.sqrt(.1),np.zeros(24)))
                    w=np.linalg.lstsq(np.vstack((z,reg)),np.r_[(y-m)/sd,np.zeros(24)],rcond=None)[0]
                    w=w.astype('f').astype(float)
                    p=m+sd*(design[t:]@w[:-1]+w[-1])
                y=a[t:,7+i]
                r2=1-np.sum((y-p)**2)/np.sum((y-y.mean())**2)
                assert np.isclose(r2,log[name,'Z14',n]['r2'][i],atol=1e-7,rtol=1e-7)
print('240 zero-step scores reproduced, all covariance counts verified, series with negative minor:',witnesses)
