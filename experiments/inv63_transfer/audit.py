"""Replay all old and new predictions and calculate the fixed decision criteria."""
from statistics import mean
from run63 import ROOT, OLD, HEAD, SIZE, AUX, ARMS, stream, infer, query, score, np, json, struct

rows=json.loads((ROOT/'results.json').read_text())
seeds=range(6201,6210)
levels=(8,32,128)
assert len(rows)==len(seeds)*len(levels)*len(ARMS)
groups={(r['seed'],r['n'],r['arm']):r for r in rows}
assert len(groups)==len(rows)
for s in seeds:
    tasks=stream(s)
    old=(OLD/'models'/f'{s}-A.bin').read_bytes()
    for n in levels:
        for a in ARMS:
            r=groups[s,n,a]
            blob=(ROOT/'models'/f'{s}-{n}-{a}.bin').read_bytes()
            assert len(blob)==r['bytes']==8+len(old)+AUX.get(a,0)+35*(8+SIZE[a])
            assert blob[HEAD.size:HEAD.size+len(old)]==old
            assert r['peak']==len(blob)+(156 if a=='S' else 0)<=8192
            assert r['source_cpu']+sum(r['cpu'])<=30
            for key,_,test in tasks[:15]:
                x=test[:,:6]
                assert np.array_equal(infer(blob,key,x),query(old,key,x))
            assert len(r['tasks'])==35
            for i,(key,_,test) in enumerate(tasks[15:]):
                t=r['tasks'][i]
                assert key.hex()==t['key']
                val=score(test[:,6],infer(blob,key,test[:,:6]))
                assert np.isclose(val,t['r2'],rtol=1e-10,atol=1e-12)
                if a=='N':
                    assert 0<=t['bound']<=.30 and struct.unpack_from('<d',blob,HEAD.size+len(old)+24*i+16)[0]==t['bound']
counts={}
valid=True
for n in levels:
    for a in ARMS:
        rr=[groups[s,n,a] for s in seeds]
        counts[n,a]=[sum(t['r2']>=.75 for t in r['tasks']) for r in rr]
        avg=[mean(t['r2'] for t in r['tasks']) for r in rr]
        if a=='Z':
            valid &= max(avg)<.05 and sum(counts[n,a])==0
        print(n,a,sum(counts[n,a]),counts[n,a],rr[0]['peak'],round(mean(sum(r['cpu']) for r in rr),6),round(max(avg),4))
print('max CPU',max(sum(r['cpu'])+r['source_cpu'] for r in rows),'source mean',mean(r['source_cpu'] for r in rows))
print('max bound',max(t['bound'] or 0 for r in rows for t in r['tasks']))
for a in ARMS:
    print('N vs',a,'wins',sum(i>j for i,j in zip(counts[8,'N'],counts[8,a])), 'cpu', [round(mean(groups[s,8,a]['cpu'][i] for s in seeds),6) for i in range(4)])
print('zero valid',valid)
if not valid:
    raise SystemExit('INVALID for neural attribution. Descriptive only.')
