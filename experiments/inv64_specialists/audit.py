"""Read back every program, verify thresholds and report the preregistered contrasts."""
from statistics import mean
from run64 import (ROOT,HEADER,ARMS,ALL,stream,infer,score,certify,entries,eval_body,query,
                   target_bound,np,struct,json,hashlib,loo)

assert hashlib.sha256((ROOT/'PREREGISTRATION.md').read_bytes()).hexdigest()==(ROOT/'PREREGISTRATION.sha256').read_text().split()[0]
rows=json.loads((ROOT/'results.json').read_text())
seeds=range(6201,6210)
levels=(8,32,128)
groups={(r['seed'],r['n'],r['arm']):r for r in rows}
assert len(groups)==len(rows)==162
checks=0
for s in seeds:
    tasks=stream(s)
    for n in levels:
        for a in ARMS:
            r=groups[s,n,a]
            blob=(ROOT/'models'/f'{s}-{n}-{a}.bin').read_bytes()
            magic,arm,size,count=HEADER.unpack_from(blob)
            assert magic==b'I064' and arm.rstrip(b'\0').decode()==a and count==35
            src=blob[HEADER.size:HEADER.size+size]
            linear=a.startswith('L')
            assert len(blob)==r['size']<=r['peak']<=8192 and sum(r['cpu'])<=30
            old=list(entries(src))
            assert len(old)==15
            for i,(k,kind,m,sd,b) in enumerate(old):
                assert k==tasks[i][0]
                if not linear:
                    assert kind==b'A' and certify(b[86:],b[:78])==struct.unpack_from('<d',b,78)[0]
                    checks+=1
                else:
                    assert kind==b'L'
            off=HEADER.size+size
            for i,(k,tr,te) in enumerate(tasks):
                x=te[:,:6]
                p=infer(blob,k,x)
                t=(r['source']+r['targets'])[i]
                assert t['key']==k.hex() and np.isclose(score(te[:,6],p),t['r2'],rtol=1e-9,atol=1e-10)
                if i<15:
                    assert np.array_equal(query(src,k,x),p)
                    continue
                assert blob[off:off+8]==k
                m,bias=struct.unpack_from('<ff',blob,off+8)
                off+=16
                ids=ALL
                if a.endswith('3'):
                    ids=tuple(blob[off:off+3])
                    off+=3
                    assert list(ids)==t['ids'] and len(set(ids))==3 and max(ids)<15
                    values=np.column_stack([eval_body(kind,b,tr[:n,:6]) for _,kind,_,_,b in old])
                    expected=np.argsort(loo(values,tr[:n,6]),kind='stable')[:3]
                    assert tuple((expected+(7 if a=='P3' else 0))%15)==ids
                if not linear:
                    assert target_bound(old,ids,m)==t['bound']==struct.unpack_from('<d',blob,off)[0]
                    off+=8
            assert off==len(blob)
print('replayed',len(rows)*50,'source checks',checks,'max bound',max(t['bound'] or 0 for r in rows for t in r['targets']))
scores={}
valid=True
for n in levels:
    for a in ARMS:
        rr=[groups[s,n,a] for s in seeds]
        scores[n,a]=[sum(t['r2']>=.75 for t in r['targets']) for r in rr]
        src=sum(t['r2']>=.75 for r in rr for t in r['source'])
        total=sum(scores[n,a])
        avg=max(mean(t['r2'] for t in r['targets']) for r in rr)
        print(n,a,total,src,total+src,scores[n,a],max(r['peak'] for r in rr),round(mean(sum(r['cpu']) for r in rr),5),round(avg,4))
        if a=='Z3':
            valid &= total==0 and avg<.05
for a in ARMS:
    print('wins vs',a,sum(x>y for x,y in zip(scores[32,'N3'],scores[32,a])))
print('max CPU',max(sum(r['cpu']) for r in rows))
if not valid:
    raise SystemExit('INVALID for neural attribution. Descriptive only.')
