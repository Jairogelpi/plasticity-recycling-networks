"""Replay all archives and produce the preregistered descriptive tables."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import hashlib
import json
import numpy as np
from prepare import ROOT, CACHE, check, split
from deploy69 import ARMS, CERT, query, unpack, certify, adapter

check(ROOT,'PREREGISTRATION.sha256')
rows = json.loads((ROOT/'results.json').read_text())
assert len(rows) == 240
data = dict(np.load(CACHE))
scores = {}
for r in rows:
    file = ROOT/'models'/r['name']
    blob = file.read_bytes()
    assert hashlib.sha256(blob).hexdigest() == r['sha256']
    panel,f,n,arm = file.stem.split('-')
    a = data[panel]
    ids = split(a,'HE'.index(panel),int(f),int(n))
    if panel == 'H':
        assert not set(map(tuple,a[ids[-1],-4:])).intersection(map(tuple,a[np.concatenate(ids[:3]),-4:]))
    else:
        assert max(np.concatenate(ids[:3])) < ids[-1][0]
    key,lo,span,rec = unpack(blob)
    assert key == arm and len(rec) == 20
    assert len(blob) == r['size'] and r['peak'] == len(blob)+156*(arm=='S')
    assert r['peak'] <= 8192 and sum(r['cpu']) <= 30
    test = a[ids[-1]]
    for i,(k,m,sd,b) in enumerate(rec):
        y = test[:,6+i]
        pred = query(blob,i,test[:,:6])
        if np.ptp(y):
            np.testing.assert_allclose(r['r2'][i],1-np.mean((y-pred)**2)/np.var(y),rtol=1e-8,atol=1e-8)
        else:
            assert r['r2'][i] is None
        if arm in CERT:
            upper = certify(b[86:],b[:78]) if i < 8 else adapter(arm,rec[:8*(i//8)],b[:-8])
            assert upper == r['bounds'][i] == np.frombuffer(b,'<f8',1,78 if i<8 else len(b)-8)[0]
    scores[int(n),arm,panel,int(f)] = r['r2']

assert len(scores)==240
print('max bound',max(b for r in rows for b in r['bounds'] if b is not None))
for n in (32,128):
    print(n,'hits H/E by stage, total, post, final, final mean H/E floor -1, max peak and CPU')
    wins = {}
    for arm in ARMS:
        s = np.array([[scores[n,arm,p,f] for f in range(5)] for p in 'HE'],float)
        assert np.isfinite(s).all()
        if arm == 'C':
            ref = s
        if arm == 'Q':
            assert np.array_equal(ref,s)
        h = s>=.5
        wins[arm] = h[:,:,16:].sum(2)
        stages = np.stack([z.sum((1,2)) for z in np.split(h,[8,16],axis=2)],1)
        subset = [r for r in rows if r['name'].endswith(f'-{n}-{arm}.bin')]
        print(arm,stages.tolist(),h.sum(),h[:,:,8:].sum(),wins[arm].sum(),
              np.maximum(-1,s[:,:,16:]).mean((1,2)).round(5),
              max(r['peak'] for r in subset),round(max(sum(r['cpu']) for r in subset),4))
        if arm in 'ZO':
            print('control mean failures, max mean',[(int((v.mean(2)>=.05).sum()),float(v.mean(2).max())) for v in np.split(s,[8,16],axis=2)])
    print('strict wins', {k:int((wins['C']>wins[k]).sum()) for k in 'BFLTSXDR'})
