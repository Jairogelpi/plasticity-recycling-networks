"""Disk-only replay from public arrays. No training module or XGBoost."""
import hashlib
import json
from pathlib import Path
import struct
from statistics import mean
import numpy as np
from bounds import certify
from archive62 import entries, query, LIMIT, router_bytes, HEADER

root = Path('research/INV-62')
rows = json.loads((root/'results.json').read_text())
assert len(rows)==72
assert hashlib.sha256((root/'PREREGISTRATION.md').read_bytes()).hexdigest()==(root/'PREREGISTRATION.sha256').read_text().split()[0]
arms = ['R','W','F','P','Q','A','Z','TD']
seeds = list(range(6201,6210))
blobs = {}
with np.load('data/downloads/public_benchmarks/inv62.npz') as data:
    names = np.random.default_rng(6200).permutation(data.files)
    assert len(set(names))==459
    for r in rows:
        a,s = r['arm'],r['seed']
        blob = (root/'models'/f'{s}-{a}.bin').read_bytes()
        blobs[s,a] = blob
        records = list(entries(blob))
        assert len(records)==len(r['results'])
        assert len(blob)==r['archive']==HEADER.size+sum(router_bytes()+len(e[-1]) for e in records)
        assert r['peak']==len(blob)+(0 if a in ('P','TD') else 156)<=LIMIT
        assert r['total']<=30 and r['rejected']==0
        start = (s-6201)*50
        for j,((key,k,m,sd,b),t) in enumerate(zip(records,r['results'])):
            assert j==t['i'] and names[start+j]==key.hex()==t['key']
            assert k.decode()==t['kind']
            v = data[key.hex()].astype(float)
            test = v[int(len(v)*.7):]
            y = test[:,-1]
            p = query(blob,key,test[:,:6])
            score = 1-np.sum((p-y)**2)/np.sum((y-y.mean())**2)
            assert abs(t['r2']-score)<=1e-10*max(1,abs(score))
            if k in (b'A',b'C'):
                bound, = struct.unpack('<d',b[78:86])
                assert 0<=bound<=.30 and bound==t['upper']
                if k==b'A':
                    assert certify(b[86:],b[:78])==bound
for s in seeds:
    assert blobs[s,'R']==blobs[s,'F']
    for e,f in zip(entries(blobs[s,'R']),entries(blobs[s,'Q'])):
        assert e[0]==f[0] and e[4][:78]==f[4]
print('Replay OK',len(blobs),sum(len(r['results']) for r in rows),'checks',sum(r['checks'] for r in rows))
print('max bound',max(t['upper'] or 0 for r in rows for t in r['results']))
scores = {}
for a in arms:
    rr = sorted([r for r in rows if r['arm']==a],key=lambda r:r['seed'])
    assert [r['seed'] for r in rr]==seeds
    def good(r,n):
        return sum(t['r2']>=.75 and t['i']<n for t in r['results'])
    values = [good(r,50) for r in rr]
    scores[a] = values
    early = mean(good(r,20) for r in rr)
    vals = (mean(len(r['results']) for r in rr),early,mean(values),mean(values)-early,
            mean(r['archive'] for r in rr),max(r['peak'] for r in rr),mean(r['total'] for r in rr),
            max(r['total'] for r in rr),*(mean(r['cpu'][k] for r in rr) for k in ('fit','compile_verify','infer')))
    print(a,values,*(round(f,5) for f in vals))
    if a=='Z':
        zero = [mean(t['r2'] for t in r['results']) for r in rr]
        print('zero',zero,'max individual',max(t['r2'] for r in rr for t in r['results']))
        zero_valid = max(zero)<.05 and max(values)==0
for a in ('P','W','Q','TD','A'):
    print(a,round(mean(scores['R'])/mean(scores[a])-1,5),sum(i>j for i,j in zip(scores['R'],scores[a])))
if not zero_valid:
    raise SystemExit("INVALID: zero-step control failed. All contrasts descriptive only.")
