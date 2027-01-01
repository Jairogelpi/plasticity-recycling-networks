"""Audit INV-67 from disk; never train or choose a model on test."""
import hashlib
import json
from statistics import mean
import struct
import numpy as np
from deploy67 import (ROOT,OLD,CACHE,NEW,LEGACY,CERT,PARAM,infer,unpack,
                      exact_features,zero,certify,certify_head,metrics)
from deploy66 import query as old_query, width

assert hashlib.sha256((ROOT/'PREREGISTRATION.md').read_bytes()).hexdigest()==(ROOT/'PREREGISTRATION.sha256').read_text().split()[0]
rows=json.loads((ROOT/'results.json').read_text())
db={(r['name'],r['n'],r['arm']):r for r in rows}
assert len(rows)==len(db)==450
checks=0
with np.load(CACHE) as data:
    names=sorted(data.files)
    for name in names:
        panel=data[name]
        s,t=int(.55*len(panel)),int(.75*len(panel))
        assert np.all(np.diff(panel[:,0])>=4) and s>=512 and t-s>=128
        a=panel[t:]
        for n in (32,128):
            for arm in (*NEW,*LEGACY):
                r=db[name,n,arm]
                fn=f'{name}-{n}-{arm}.bin'
                blob=(ROOT/'models'/fn).read_bytes()
                assert len(blob)==r['size']<=r['peak']<=8192
                assert sum(r['cpu'])<=30 and min(r['cpu'])>=0
                if arm in LEGACY:
                    assert blob==(OLD/'models'/fn).read_bytes()
                    pred=np.column_stack([old_query(blob,i,a[:,1:7]) for i in [*range(4),*range(width(arm),width(arm)+4)]])
                else:
                    code,lo,span,scales,proj,src,heads=unpack(blob)
                    assert code==arm and len(heads)==4
                    assert np.array_equal(lo,panel[s-512:s,1:7].min(0).astype('f'))
                    assert np.array_equal(span,np.ptp(panel[s-512:s,1:7],axis=0).astype('f'))
                    pred,paths=infer(blob,a[:,1:7])
                    truth=(a[:,7:11]-scales[0])/scales[1]
                    assert np.allclose(metrics(paths,truth),r['quality'],rtol=1e-8,atol=1e-9)
                    if arm=='G':
                        ref,baseline=paths,pred
                    if arm=='Q':
                        assert np.array_equal(pred,baseline) and np.array_equal(paths,ref)
                    if arm=='P':
                        assert np.array_equal(np.sort(paths,axis=1),np.sort(ref,axis=1))
                    if arm in CERT:
                        half=src[:2*PARAM]
                        raw=src[2*PARAM:6*PARAM]
                        d=certify(raw,half,arm)
                        assert struct.unpack_from('<dd',src,6*PARAM)==(d,2*d)
                        assert [d,2*d]==r['bounds'][:2]
                        orig=exact_features(zero(raw,'f',arm),proj)
                        stored=exact_features(zero(half,'e',arm),proj)
                        checks+=1
                        for i,(_,_,body) in enumerate(heads):
                            assert certify_head(d,proj,body[:156],orig,stored)==struct.unpack_from('<d',body,156)[0]==r['bounds'][i+2]
                            checks+=1
                y=a[:,7:15]
                scores=1-np.sum((y-pred)**2,axis=0)/np.sum((y-y.mean(0))**2,axis=0)
                assert np.allclose(scores,r['r2'],rtol=1e-8,atol=1e-9)
print('replayed',len(rows)*8,'checked',checks,'max CPU',max(sum(r['cpu']) for r in rows))
maxbound=max(v for r in rows for v in r['bounds'] if v is not None)
print('max bound',maxbound,'G coord/W1/head',*[max(max(r['bounds'][i:j]) for r in rows if r['arm']=='G') for i,j in [(0,1),(1,2),(2,6)]])
counts={}
zero_ok=True
for n in (32,128):
    for arm in (*NEW,*LEGACY):
        rr=[db[k,n,arm] for k in names]
        y=np.array([r['r2'] for r in rr])
        counts[n,arm]=(y>=.5).astype(int)
        z=counts[n,arm]
        if arm=='Z':
            print('Z max mean',max(y[:,:4].mean(1)),max(y[:,4:].mean(1)))
            zero_ok &= not z.any() and max(y[:,:4].mean(1))<.05 and max(y[:,4:].mean(1))<.05
        q=np.mean([r['quality'] for r in rr],axis=0).round(6) if arm in NEW else []
        print(n,arm,int(z[:,:4].sum()),*z[:,4:].sum(0),int(z[:,4:].sum()),int(z.sum()),
              max(r['peak'] for r in rr),round(mean(sum(r['cpu']) for r in rr),5),
              [int(z[[k.startswith(f) for k in names],4:].sum()) for f in ('air','bike','power')],q)
G=counts[32,'G']
for arm in ('P','M','A','R','K',*LEGACY):
    x=counts[32,arm]
    print('vs',arm,'wins',sum(G[:,4:].sum(1)>x[:,4:].sum(1)),'deltas',
          int(G[:,4:].sum()-x[:,4:].sum()),int(G[:,6:].sum()-x[:,6:].sum()),int(G.sum()-x.sum()))
if maxbound>.3 or not zero_ok:
    raise SystemExit(f'INVALID for confirmation. zero_ok={zero_ok}, bound_ok={maxbound<=.3}')
