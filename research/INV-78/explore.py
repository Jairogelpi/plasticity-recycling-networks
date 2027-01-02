"""Post-hoc only. Refit the unchanged, unpenalized control and check its saved outputs."""
import run as r
import numpy as np
from ranks import encode,decode
import json,random,struct
from collections import Counter

def epoch(A,y,ids):
    a=np.array(ids,copy=True)
    residual=A[a].sum(0)-32*y
    for j,i in enumerate(a):
        residual-=A[i]
        loss=A@residual
        k=loss.argmin()
        if loss[i]!=loss[k]: a[j]=k
        residual+=A[a[j]]
    return a

def test():
    rng=random.Random(78)
    for k in range(1,65):
        for _ in range(10):
            ids=rng.sample(range(512),k)
            a=ids+rng.choices(ids,k=64-k)
            rng.shuffle(a)
            for mode in ('fixed','types','resume'):
                b=encode(a,mode)
                assert decode(b,mode)==(a if mode=='resume' else sorted(a))
                try: decode(b[:-1],mode)
                except ValueError: pass
                else: raise AssertionError('short input')
    results=json.loads((r.ROOT/'results.json').read_text())
    data=list(r.dataset())
    sizes=[]
    changes=[0,0]
    n=0
    rows=[]
    for seed in range(7800,7810):
        blobs={m:[] for m in ['fixed','types','resume','ordered']}
        for t,(sets,_) in enumerate(data):
            (X,y),_,(TX,ty)=sets
            W=r.bank(seed,t)
            A=np.ascontiguousarray(r.votes(X,W).T)
            a=r.fit(A,y,0)
            original=results['rows'][(seed-7800)*5+t]['free']
            assert original==dict(**r.metrics(r.votes(TX,W[a]),ty),types=len(set(a)),payload=len(r.encode(W[a])))
            idx=sorted(a)
            for m in blobs:
                buf=r.index_code(a) if m=='ordered' else encode(a,m)
                blobs[m].append(buf)
            next_w=epoch(A,y,a)
            sorted_w=epoch(A,y,idx)
            changes[0]+=int(Counter(next_w)!=Counter(sorted_w))
            changes[1]+=int(not np.array_equal(r.votes(TX,W[next_w]).sum(1),r.votes(TX,W[sorted_w]).sum(1)))
            assert np.array_equal(next_w,epoch(A,y,decode(blobs['resume'][-1],'resume')))
            rows.append((seed,t,len(set(a))))
            n+=len(TX)
        sizes.append({m:len(r.archive(seed,v)) for m,v in blobs.items()})
        for m,v in blobs.items():
            raw=r.archive(seed,v)
            _,s,_=struct.unpack_from('<4sIB',raw)
            for t,buf in r.read(raw):
                W=r.bank(s,t)
                old=blobs['ordered'][t]
                orig=[(int.from_bytes(old,'little')>>(9*i))&511 for i in range(64)]
                ids=orig if m=='ordered' else decode(buf,m)
                assert Counter(ids)==Counter(orig)
                if m=='resume': assert ids==orig
                T=data[t][0][2][0]
                assert np.array_equal(r.votes(T,W[orig]).sum(1),r.votes(T,W[ids]).sum(1))
    out=dict(mean_bytes={m:sum(v[m] for v in sizes)/len(sizes) for m in blobs},
        sizes=sizes,head_count=len(rows),test_predictions_per_format=n,
        changes_after_sort=dict(different_multisets=changes[0],different_test_scores=changes[1]),
        roundtrip_cases=640*3,rejected_truncations=640*3)
    print(out)
    (r.ROOT/'exploration.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__': test()
