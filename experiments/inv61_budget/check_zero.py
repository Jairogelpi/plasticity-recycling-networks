"""Independent zero-step reconstruction. No imports from the training pipeline."""
import io
import json
import struct
import zipfile
from pathlib import Path
import numpy as np
import openpyxl

root = Path('research/INV-61')
base = Path('data/downloads/public_benchmarks')
with zipfile.ZipFile(base/'inv61/9.zip') as archive:
    mpg = np.array([s.split()[:8] for s in archive.read('auto-mpg.data').splitlines() if b'?' not in s],float)
sheet = openpyxl.load_workbook(base/'inv60/ENB2012_data.xlsx',data_only=True).active
energy = np.array([r[:10] for r in sheet.iter_rows(min_row=2,values_only=True) if r[0] is not None],float)
cases = {'mpg':(mpg[:,1:],mpg[:,0]),'heat':(energy[:,:8],energy[:,8]),'cool':(energy[:,:8],energy[:,9])}
counts = [0,0]
for row in json.loads((root/'results.json').read_text()):
    if row['arm'] != 'zero':
        continue
    f = io.BytesIO((root/'models'/f"{row['seed']}-zero.bin").read_bytes())
    assert f.read(4) == b'B61\x0a'
    for _ in range(10):
        size,n = struct.unpack('<BH',f.read(3))
        name = f.read(size).decode()
        body = f.read(n)
        d,tag,h = body[:3]
        assert tag == ord('N')
        rng = np.random.default_rng(h)
        w = (rng.standard_normal((d,h))*np.sqrt(2/d)).astype('f').astype('<f2')
        v = (rng.standard_normal(h)*np.sqrt(2/h)).astype('f').astype('<f2')
        assert body[11+8*d:] == w.tobytes()+bytes(2*h)+v.tobytes()+bytes(2*d+2)
        counts[0] += 1
        if name not in cases:
            continue
        x,y = cases[name]
        groups,index = np.unique(x,axis=0,return_inverse=True)
        perm = np.random.default_rng(row['seed']).permutation(len(groups))
        train = np.isin(index.ravel(),perm[:int(.6*len(groups))])
        test = np.isin(index.ravel(),perm[int(.8*len(groups)):])
        lo = x[train].min(0).astype('f').astype(float)
        span = np.ptp(x[train],axis=0).astype('f').astype(float)
        z = np.clip(2*(x[test]-lo)/span-1,-1,1)
        p = np.maximum(0,z@w.astype(float))@v.astype(float)
        pred = p*float(np.float32(y[train].std()))+float(np.float32(y[train].mean()))
        r2 = 1-np.sum((pred-y[test])**2)/np.sum((y[test]-y[test].mean())**2)
        assert abs(r2-row['tasks'][name]['test']) < 1e-8
        counts[1] += 1
assert counts == [100,30]
print(counts)
