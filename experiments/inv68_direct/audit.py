"""Replay all results and apply the locked contrasts from the repository root."""
from deploy68 import (ROOT,CACHE,NEW,OLD,PARAM,infer,unpack,zero,verify_head,source_code,
                      CERT,metrics,BASE)
from head import parts,evaluate,unpack_head
import deploy67
from deploy66 import query as old_query,width
import hashlib
import json
from statistics import mean
import struct
import numpy as np
from concurrent.futures import ProcessPoolExecutor


def audit(group):
    name,n,db=group
    with np.load(CACHE) as data:
        panel=data[name]
    s,t=int(.55*len(panel)),int(.75*len(panel))
    assert np.all(np.diff(panel[:,0])>=4) and s>=512 and t-s>=128
    a=panel[t:]
    checks=0
    worst=0.
    for arm in (*NEW,*OLD):
        r=db[arm]
        fn=f'{name}-{n}-{arm}.bin'
        blob=(ROOT/'models'/fn).read_bytes()
        assert len(blob)==r['size']<=r['peak']<=8192
        assert sum(r['cpu'])<=30 and min(r['cpu'])>=0
        if arm in OLD:
            assert blob==(BASE/'research/INV-67/models'/fn).read_bytes()
            if arm in deploy67.LEGACY:
                pred=np.column_stack([old_query(blob,i,a[:,1:7]) for i in [*range(4),*range(width(arm),width(arm)+4)]])
            else:
                pred,paths=deploy67.infer(blob,a[:,1:7])
                if arm=='G':
                    assert np.array_equal(paths,ref)
        else:
            code,lo,span,scales,src,heads=unpack(blob)
            assert code==arm and len(heads)==4
            assert np.array_equal(lo,panel[s-512:s,1:7].min(0).astype('f'))
            assert np.array_equal(span,np.ptp(panel[s-512:s,1:7],axis=0).astype('f'))
            pred,paths=infer(blob,a[:,1:7])
            truth=(a[:,7:11]-scales[0])/scales[1]
            assert np.allclose(metrics(paths,truth),r['quality'],rtol=1e-8,atol=1e-9)
            if arm=='UG':
                ref,baseline=paths,pred
            if arm=='UQ':
                assert np.array_equal(pred,baseline) and np.array_equal(paths,ref)
            if arm=='UP':
                assert np.array_equal(np.sort(paths,axis=1),np.sort(ref,axis=1))
            if arm=='UM':
                assert np.array_equal(paths,np.repeat(ref.mean(1,keepdims=True),16,axis=1))
            if arm=='UZ':
                untrained=paths
            if arm=='U0':
                assert np.array_equal(paths,untrained)
            code=source_code(arm)
            if code in CERT:
                half=src[:2*PARAM]
                raw=src[2*PARAM:6*PARAM]
                d=deploy67.certify(raw,half,code)
                assert struct.unpack_from('<dd',src,6*PARAM)==(d,2*d)
                assert [d,2*d]==r['bounds'][:2]
                orig=zero(raw,'f',code)
                stored=zero(half,'e',code)
                checks+=1
                for i,(_,_,body) in enumerate(heads):
                    assert verify_head(d,body[:308],orig,stored)==struct.unpack_from('<d',body,308)[0]==r['bounds'][i+2]
                    checks+=1
            permuted=parts(paths[:,np.random.default_rng(68).permutation(16)])
            for j,(m,sd,body) in enumerate(heads):
                alt=evaluate(unpack_head(body),*permuted)[0]
                worst=max(worst,float(np.max(abs(alt-(pred[:,4+j]-m)/sd))))
    # Re-evaluate the eight task scores from each archive, including legacy ones.
        y=a[:,7:15]
        scores=1-np.sum((y-pred)**2,axis=0)/np.sum((y-y.mean(0))**2,axis=0)
        assert np.allclose(scores,r['r2'],rtol=1e-8,atol=1e-9)
    assert worst<1e-6
    return checks,worst


def report(rows):
    db={(r['name'],r['n'],r['arm']):r for r in rows}
    assert len(rows)==len(db)==660
    names=sorted({r['name'] for r in rows})
    assert len(names)==15
    groups=[(name,n,{a:db[name,n,a] for a in (*NEW,*OLD)}) for name in names for n in (32,128)]
    with ProcessPoolExecutor(6) as pool:
        replay=list(pool.map(audit,groups))
    print('replayed',len(rows)*8,'checked',sum(i for i,_ in replay),'permutation',max(v for _,v in replay))
    maxbound=max(v for r in rows for v in r['bounds'] if v is not None)
    print('max bound',maxbound,'max CPU',max(sum(r['cpu']) for r in rows))
    counts={}
    zero_ok=True
    for n in (32,128):
        for arm in (*NEW,*OLD):
            rr=[db[k,n,arm] for k in names]
            y=np.array([r['r2'] for r in rr])
            counts[n,arm]=(y>=.5).astype(int)
            z=counts[n,arm]
            if arm in ('UZ','U0'):
                print(arm,'max mean',max(y[:,:4].mean(1)),max(y[:,4:].mean(1)))
                zero_ok &= not z.any() and max(y[:,:4].mean(1))<.05 and max(y[:,4:].mean(1))<.05
            print(n,arm,int(z[:,:4].sum()),*z[:,4:].sum(0),int(z[:,4:].sum()),int(z.sum()),
                  max(r['peak'] for r in rr),round(mean(sum(r['cpu']) for r in rr),5),
                  [int(z[[k.startswith(f) for k in names],4:].sum()) for f in ('air','bike','power')],
                  round(float(np.maximum(-1,y[:,6:]).mean()),6))
    g=counts[32,'UG']
    for arm in ('UP','UM','UA','UR','UK',*OLD):
        x=counts[32,arm]
        print('vs',arm,'wins',sum(g[:,4:].sum(1)>x[:,4:].sum(1)),'deltas',
              int(g[:,4:].sum()-x[:,4:].sum()),int(g[:,6:].sum()-x[:,6:].sum()),int(g.sum()-x.sum()))
    if maxbound>.3 or not zero_ok:
        raise SystemExit(f'INVALID for confirmation. zero_ok={zero_ok}, bound_ok={maxbound<=.3}')


if __name__=='__main__':
    assert hashlib.sha256((ROOT/'PREREGISTRATION.md').read_bytes()).hexdigest()==(ROOT/'PREREGISTRATION.sha256').read_text().split()[0]
    report(json.loads((ROOT/'results.json').read_text()))
