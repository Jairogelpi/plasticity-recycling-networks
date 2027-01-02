"""Exploratory change to the optimizer. Both branches sort before every pass."""
import run as r
from explore import epoch
from ranks import encode,decode
import json
import numpy as np
def main():
    data=list(r.dataset())
    rows=[]; sizes=[]; archives={}
    for seed in range(7800,7810):
        blobs=[]
        for t,(sets,_) in enumerate(data):
            (X,y),_,(TX,ty)=sets
            W=r.bank(seed,t)
            A=np.ascontiguousarray(r.votes(X,W).T)
            full=np.arange(64)
            buf=encode(full,'types')
            for j in range(8):
                full=epoch(A,y,sorted(full))
                loaded=decode(buf,'types')
                compact=epoch(A,y,loaded)
                assert np.array_equal(full,compact)
                buf=encode(compact,'types')
                assert sorted(full)==decode(buf,'types')
                if j==3:
                    blobs.append(buf)
                    V=r.votes(TX,W[full])
                    restored=r.votes(TX,r.bank(seed,t)[decode(buf,'types')])
                    assert np.array_equal(V.sum(1),restored.sum(1))
                    rows.append(dict(seed=seed,task=t,types=len(set(full)),**r.metrics(V,ty)))
        buf=r.archive(seed,blobs)
        sizes.append(len(buf))
        archives[seed]=buf.hex()
    out=dict(mean_bytes=sum(sizes)/10,sizes=sizes,matched_epochs=400,
        means={k:float(np.mean([row[k] for row in rows])) for k in ['acc','div','types']},
        acc_by_task=[float(np.mean([row['acc'] for row in rows if row['task']==t])) for t in range(5)],rows=rows)
    (r.ROOT/"archives.json").write_text(json.dumps(archives,indent=1)+"\n")
    print({k:v for k,v in out.items() if k!='rows'})
    (r.ROOT/'canonical.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__': main()
