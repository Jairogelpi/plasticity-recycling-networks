import csv
import hashlib
import io
import zipfile
from pathlib import Path
from urllib.request import urlretrieve
import numpy as np

BASE = Path(__file__).resolve().parents[2]
ROOT = BASE/'research/INV-69'
DATA = BASE/'data/downloads/public_benchmarks/inv69'
CACHE = DATA/'panel.npz'


def check(folder, manifest):
    for line in (ROOT/manifest).read_text('utf-8-sig').splitlines():
        digest, name = line.split()
        assert hashlib.sha256((folder/name).read_bytes()).hexdigest() == digest


def split(a, panel, fold, n):
    if panel == 0:
        groups, ids = np.unique(a[:, -4:], axis=0, return_inverse=True)
        chosen = np.random.default_rng(6900).permutation(len(groups))[fold::5]
        mask = np.isin(ids.ravel(), chosen)
        train, test = np.flatnonzero(~mask), np.flatnonzero(mask)
    else:
        cut = len(a)*(5+fold)//10
        train = np.arange(cut)
        test = np.arange(cut, len(a)*(6+fold)//10)
    rows = np.random.default_rng(6910+10*panel+fold).permutation(train)
    assert len(rows) >= 640+n and not np.intersect1d(rows, test).size
    return rows[:512], rows[512:640], rows[640:640+n], test


if __name__ == '__main__':
    check(ROOT, 'PREREGISTRATION.sha256')
    DATA.mkdir(parents=True, exist_ok=True)
    for k, slug in [(447,'condition+monitoring+of+hydraulic+systems'), (374,'appliances+energy+prediction')]:
        path = DATA/f'{k}.zip'
        if not path.exists():
            urlretrieve(f'https://archive.ics.uci.edu/static/public/{k}/{slug}.zip', path)
    check(DATA, 'data.sha256')
    with zipfile.ZipFile(DATA/'447.zip') as z:
        means, deviations = [], []
        for name in 'PS1 PS2 PS3 PS4 PS5 PS6 EPS1 FS1 FS2 TS1 TS2 TS3 TS4 VS1'.split():
            v = np.array([np.asarray(line.split(),dtype=float) for line in z.open(name+'.txt')])
            means.append(v.mean(1))
            deviations.append(v.std(1))
            del v
        h = np.column_stack(means+deviations[6:]+[np.loadtxt(z.open('profile.txt'))[:,:4]])
    with zipfile.ZipFile(DATA/'374.zip') as z:
        rows = sorted(csv.DictReader(io.TextIOWrapper(z.open('energydata_complete.csv'))),
                      key=lambda row: row['date'])
        keys = 'T_out Press_mm_hg RH_out Windspeed Visibility Tdewpoint'.split()
        keys += [f'{s}{i}' for s in ('T','RH_') for i in range(1,9)]
        keys += ['T9','RH_9','Appliances','lights']
        e = np.array([[float(r[k]) for k in keys] for r in rows])
    assert h.shape == (2205,26) and e.shape == (19735,26)
    assert np.isfinite(h).all() and np.isfinite(e).all()
    np.savez_compressed(CACHE, H=h, E=e)
    print(h.shape, e.shape)
