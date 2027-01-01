"""Post-run replay of both controls and the learned readout without trainer imports."""
import json
from pathlib import Path
import struct
import numpy as np

root=Path('research/INV-68')
log={(r['name'],r['arm'],r['n']):r for r in json.loads((root/'results.json').read_text())}
changes=[]
hits=[]
with np.load('data/downloads/public_benchmarks/inv65/panel.npz') as data:
    for idx,name in enumerate(sorted(data.files)):
        a=data[name]
        s,t=int(.55*len(a)),int(.75*len(a))
        past=a[s-512:s]
        x=past[:,1:7]
        low=x.min(0).astype('f').astype(float)
        span=np.ptp(x,axis=0).astype('f').astype(float)
        x=np.clip(2*(a[t:,1:7]-low)/span-1,-1,1)
        m=past[:,7:11].mean(0).astype('f').astype(float)
        sd=past[:,7:11].std(0).astype('f').astype(float)
        rng=np.random.default_rng(67000+idx)
        first=rng.normal(0,np.sqrt(2/6),(6,12)).astype('f').astype('e').astype(float)
        last=rng.normal(0,.15,(12,64)).astype('f').astype('e').astype(float)
        for arm in ('UZ','U0','UG'):
            for n in (32,128):
                blob=(root/'models'/f'{name}-{n}-{arm}.bin').read_bytes()
                p=np.frombuffer(blob,'<f2',916,89).astype(float)
                if arm in ('UZ','U0'):
                    assert np.array_equal(first,p[:72].reshape(6,12))
                    assert np.array_equal(last,p[84:852].reshape(12,64))
                    out=(np.maximum(0,x@first)@last).reshape(-1,16,4)
                else:
                    out=(np.maximum(0,x@p[:72].reshape(6,12)+p[72:84])@p[84:852].reshape(12,64)+p[852:]).reshape(-1,16,4)
                mu=out.mean(1)
                pred=[v for v in (m+sd*mu).T]
                for j in range(4):
                    pos=89+5512+j*325
                    key,center,spread=struct.unpack_from('<Bff',blob,pos)
                    assert key==4+j
                    w=np.frombuffer(blob,'<f4',77,pos+9).astype(float)
                    if arm=='U0':
                        gen=np.random.default_rng(68000+10*idx+j)
                        init=np.r_[gen.normal(0,np.sqrt(.5),48),np.zeros(12),gen.normal(0,.15,12),np.zeros(5)]
                        assert np.array_equal(w,init.astype('f'))
                    def value(paths):
                        total=mu@w[72:76]+w[76]
                        for h in range(12):
                            total+=w[60+h]*np.maximum(0,(paths-mu[:,None,:])@w[h:48:12]+w[48+h]).mean(1)
                        return total
                    answer=value(out)
                    pred.append(center+spread*answer)
                    if arm=='UG' and n==32:
                        shifted=np.stack([out[:,(np.arange(16)-k)%16,i] for i,k in enumerate([0,3,7,11])],axis=2)
                        changes.append([abs(answer-value(mu[:,None,:])).mean(),abs(answer-value(shifted)).mean()])
                y=a[t:,7:15]
                scores=1-np.mean((y-np.array(pred).T)**2,axis=0)/np.var(y,axis=0)
                assert np.allclose(scores,log[name,arm,n]['r2'],atol=1e-8,rtol=1e-8)
                if arm in ('UZ','U0') and scores.max()>=.5:
                    hits.append((name,n,arm,scores[scores>=.5]))
print('720 scores reproduced. Hits:',hits)
print('Post-run fixed UG: mean absolute output change in SD units under collapse / shift:',np.mean(changes,axis=0))
