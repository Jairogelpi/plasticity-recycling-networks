"""Independent replay of the untrained controls without any model file."""
import json
import numpy as np
from prepare import CACHE, ROOT, split

results = {r['name']: r['r2'] for r in json.loads((ROOT/'results.json').read_text())}
for panel, name in enumerate('HE'):
    a = np.load(CACHE)[name]
    for fold in range(5):
        for n in (32,128):
            first,mid,last,test = split(a,panel,fold,n)
            lo = a[first,:6].min(0).astype('f').astype(float)
            span = np.ptp(a[first,:6],axis=0).astype('f').astype(float)
            assert span.min() > 0
            x = np.clip(2*(a[:,:6]-lo)/span-1,-1,1)
            for arm in 'ZO':
                outputs = []
                for i in range(20):
                    y = a[:,6+i]
                    idx = first if i<8 else mid if i<16 else last
                    m = float(np.float32(y[idx].mean()))
                    s = float(np.float32(max(y[idx].std(),1e-6)))
                    if i < 8:
                        rng = np.random.default_rng(69000+1000*panel+100*fold+i)
                        w = (rng.normal(size=(6,4))*np.sqrt(2/6)).astype('f').astype('e').astype(float)
                        v = (rng.normal(size=4)*np.sqrt(.5)).astype('f').astype('e').astype(float)
                        z = np.maximum(0,x@w)@v
                    elif arm == 'O':
                        z = np.zeros(len(x))
                    else:
                        h = np.clip(np.array(outputs[:16]).T,-3,3)/3
                        h = h[:,:8] if i<16 else np.c_[h,h[:,:8]*h[:,8:]]
                        design = np.c_[h,np.ones(len(x))]
                        reg = np.sqrt(.1)*np.eye(design.shape[1])[:-1]
                        coef = np.linalg.lstsq(np.vstack((design[idx],reg)),
                            np.r_[(y[idx]-m)/s,np.zeros(len(reg))],rcond=None)[0]
                        z = design@coef.astype('f')
                    outputs.append(z)
                    score = 1-np.mean((y[test]-m-s*z[test])**2)/np.var(y[test])
                    expected = results[f'{name}-{fold}-{n}-{arm}.bin'][i]
                    assert abs(score-expected)<1e-5, (i,score,expected)
                    if arm == 'O' and score >= .5:
                        print(name,fold,n,i,score)
print('800 scores reproduced')
