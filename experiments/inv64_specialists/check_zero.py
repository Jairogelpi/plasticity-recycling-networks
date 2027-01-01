"""Post-run counterexample. No trainer, archived predictors or shared selector."""
from pathlib import Path
import json
import numpy as np

log=json.loads(Path('research/INV-64/results.json').read_text())
saved={(r['seed'],r['n']):r['targets'] for r in log if r['arm']=='Z3'}
with np.load('data/downloads/public_benchmarks/inv62.npz') as data:
    names=np.random.default_rng(6200).permutation(data.files)
    wins={8:0,32:0,128:0}
    mismatch=0
    for seed in range(6201,6210):
        rng=np.random.default_rng(seed)
        weights=[]
        for j in range(15):
            init=np.random.default_rng(seed*100+j)
            w=(init.standard_normal((6,4))*np.sqrt(2/6)).astype('f').astype('e').astype(float)
            v=(init.standard_normal(4)*np.sqrt(.5)).astype('f').astype('e').astype(float)
            weights.append((w,v))
        start=50*(seed-6201)
        for i,key in enumerate(names[start:start+50]):
            a=data[key].astype(float)
            cut=int(.7*len(a))
            tr=rng.choice(cut,150,replace=False)
            if i<15:
                continue
            signals=np.column_stack([np.maximum(0,a[:,:6]@w)@v for w,v in weights])
            for n in (8,32,128):
                x,y=signals[tr[:n]],a[tr[:n],6]
                if np.ptp(y)==0:
                    ids=np.arange(3)
                else:
                    loss=[]
                    for j in range(n):
                        X,Y=np.delete(x,j,axis=0),np.delete(y,j)
                        g=X-X.mean(0)
                        slope=(g.T@(Y-Y.mean()))/((g*g).sum(0)+.1)
                        loss.append((y[j]-Y.mean()-(x[j]-X.mean(0))*slope)**2)
                    ids=np.argsort(np.mean(loss,axis=0),kind='stable')[:3]
                signal=signals[:,ids].mean(1)
                z=signal[tr[:n]]
                slope=sum((z-z.mean())*(y-y.mean()))/(sum((z-z.mean())**2)+.1)
                intercept=float(np.float32(y.mean()-slope*z.mean()))
                target=a[cut:,6]
                pred=float(np.float32(slope))*signal[cut:]+intercept
                r2=1-sum((target-pred)**2)/sum((target-target.mean())**2)
                assert np.isclose(r2,saved[seed,n][i-15]['r2'],rtol=1e-8,atol=1e-9)
                mismatch+=set(ids)!=set(saved[seed,n][i-15]['ids'])
                wins[n]+=int(r2>=.75)
print('945 zero-source scores reproduced',wins,'subset mismatches',mismatch)
