"""Independent post-run check. No trainer, source archive or transfer runtime."""
import json
from pathlib import Path
import numpy as np

log=json.loads(Path('research/INV-63/results.json').read_text())
saved={(r['seed'],r['n']):r['tasks'] for r in log if r['arm']=='Z'}
with np.load('data/downloads/public_benchmarks/inv62.npz') as data:
    names=np.random.default_rng(6200).permutation(data.files)
    wins=[]
    for seed in range(6201,6210):
        rng=np.random.default_rng(seed)
        weights=[]
        for i in range(15):
            init=np.random.default_rng(seed*100+i)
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
            signal=sum(np.maximum(0,a[:,:6]@w)@v for w,v in weights)/15
            for n in (8,32,128):
                x,y=signal[tr[:n]],a[tr[:n],6]
                slope=sum((x-x.mean())*(y-y.mean()))/(sum((x-x.mean())**2)+.1)
                intercept=float(np.float32(y.mean()-slope*x.mean()))
                target=a[cut:,6]
                error=target-(float(np.float32(slope))*signal[cut:]+intercept)
                score=1-sum(error**2)/sum((target-target.mean())**2)
                assert np.isclose(score,saved[seed,n][i-15]['r2'],rtol=1e-8,atol=1e-9)
                if score>=.75:
                    wins.append((seed,i+1,n,round(float(score),5)))
print('945 zero-source predictions reproduced',wins)

# Exact cancellation example from theory/inv63_transfer.md.
from fractions import Fraction
for x in (Fraction(-1), Fraction(1)):
    assert sum([x,-x]+[0]*13)/15==0
