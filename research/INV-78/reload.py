"""Reload all five heads for each seed without fitting."""
import run as r
from ranks import decode
import json
import numpy as np
def main():
    data=list(r.dataset())
    report=json.loads((r.ROOT/'canonical.json').read_text())
    archives=json.loads((r.ROOT/'archives.json').read_text())
    assert len(archives)==10
    total=0
    for i,seed in enumerate(range(7800,7810)):
        buf=bytes.fromhex(archives[str(seed)])
        assert len(buf)==report['sizes'][i]
        assert buf[:9]==r.struct.pack('<4sIB',b'I078',seed,5)
        for t,blob in r.read(buf):
            row=report['rows'][5*i+t]
            ids=decode(blob,'types')
            assert len(set(ids))==row['types'] and t==row['task'] and seed==row['seed']
            X,y=data[t][0][2]
            metrics=r.metrics(r.votes(X,r.bank(seed,t)[ids]),y)
            assert all(row[k]==v for k,v in metrics.items())
            total+=len(y)
    assert total==3640
    print('PASS: 10 archives, 50 heads, 3640 predictions, all metrics matched')
if __name__=='__main__': main()
