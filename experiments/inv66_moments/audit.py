"""Read every binary and apply the preregistered thresholds."""
import hashlib
import json
from statistics import mean
import struct
import numpy as np
from deploy66 import ROOT,CACHE,ARMS,unpack,query,certify,check,width,diagnostic

assert hashlib.sha256((ROOT/'PREREGISTRATION.md').read_bytes()).hexdigest()==(ROOT/'PREREGISTRATION.sha256').read_text().split()[0]
rows=json.loads((ROOT/'results.json').read_text())
db={(r['name'],r['n'],r['arm']):r for r in rows}
assert len(rows)==len(db)==420
checks=0
with np.load(CACHE) as data:
    names=sorted(data.files)
    for name in names:
        panel=data[name]
        s,t=int(.55*len(panel)),int(.75*len(panel))
        assert np.all(np.diff(panel[:,0])>=4) and s>=512 and t-s>=128
        a=panel[t:]
        for n in (32,128):
            for arm in ARMS:
                r=db[name,n,arm]
                blob=(ROOT/'models'/f'{name}-{n}-{arm}.bin').read_bytes()
                code,lo,span,recs=unpack(blob)
                count=width(arm)
                assert code==arm and len(blob)==r['size']<=r['peak']<=8192
                assert len(recs)==len(r['bounds'])==count+4
                assert sum(r['cpu'])<=30 and min(r['cpu'])>=0
                assert np.array_equal(lo,panel[s-512:s,1:7].min(0).astype('f'))
                assert np.array_equal(span,np.ptp(panel[s-512:s,1:7],axis=0).astype('f'))
                preds=[]
                for i,(k,m,sd,b) in enumerate(recs):
                    if arm[0] in 'NZ':
                        if i<count:
                            assert k==b'A'
                            upper=certify(b[86:],b[:78])
                            saved=struct.unpack_from('<d',b,78)[0]
                        else:
                            assert k==b'R'
                            upper=check(recs[:count],b[:-8])
                            saved=struct.unpack_from('<d',b,len(b)-8)[0]
                        assert upper==saved==r['bounds'][i]
                        checks+=1
                    if 4<=i<count:
                        continue
                    j=i if i<4 else i-count+4
                    y=a[:,7+j]
                    p=query(blob,i,a[:,1:7])
                    preds.append(p)
                    score=1-np.sum((p-y)**2)/np.sum((y-y.mean())**2)
                    assert np.isclose(score,r['r2'][j],rtol=1e-8,atol=1e-9)
                if arm=='N14':
                    ref=np.array(preds)
                if arm=='Q14':
                    assert np.array_equal(ref,preds)
                d=diagnostic(recs[:count],lo,span,panel[s-512:s],a)
                if d:
                    for key,v in d.items():
                        assert np.allclose(v,r['diag'][key],atol=1e-9,rtol=1e-7)
print('replayed',len(rows)*8,'checked',checks,'max CPU',max(sum(r['cpu']) for r in rows))
maxbound=max(v for r in rows for v in r['bounds'] if v is not None)
print('max bound',maxbound)
counts={}
zero_ok=True
for n in (32,128):
    for arm in ARMS:
        rr=[db[k,n,arm] for k in names]
        y=np.array([r['r2'] for r in rr])
        counts[n,arm]=(y>=.5).astype(int)
        z=counts[n,arm]
        if arm=='Z14':
            print('Z max mean',max(y[:,:4].mean(1)),max(y[:,4:].mean(1)))
            zero_ok &= not z.any() and max(y[:,:4].mean(1))<.05 and max(y[:,4:].mean(1))<.05
        print(n,arm,int(z[:,:4].sum()),*z[:,4:].sum(0),int(z[:,4:].sum()),int(z.sum()),
              round(np.maximum(-1,y[:,6:]).mean(),5),max(r['peak'] for r in rr),
              round(mean(sum(r['cpu']) for r in rr),5),
              [int(z[[k.startswith(f) for k in names],4:].sum()) for f in ('air','bike','power')])
N=counts[32,'N14']
for arm in ARMS:
    x=counts[32,arm]
    print('vs',arm,'wins',sum(N[:,4:].sum(1)>x[:,4:].sum(1)),'deltas',
          int(N[:,4:].sum()-x[:,4:].sum()),int(N[:,6:].sum()-x[:,6:].sum()),int(N.sum()-x.sum()))
if maxbound>.3 or not zero_ok:
    raise SystemExit(f'INVALID for confirmation. zero_ok={zero_ok}, bound_ok={maxbound<=.3}')
