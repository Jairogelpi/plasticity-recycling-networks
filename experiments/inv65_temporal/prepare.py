"""Build the common forecasting panel from raw public UCI files."""
import csv
import hashlib
import io
from datetime import date
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
import numpy as np

DATA=Path('data/downloads/public_benchmarks/inv65')
DATA.mkdir(exist_ok=True,parents=True)
slugs={'235':'individual+household+electric+power+consumption','275':'bike+sharing+dataset',
       '501':'beijing+multi+site+air+quality+data'}
for line in Path('research/INV-65/data.sha256').read_text().splitlines():
    digest,name=line.split()
    path=DATA/name
    if not path.exists():
        key=path.stem
        with urlopen(f'https://archive.ics.uci.edu/static/public/{key}/{slugs[key]}.zip',timeout=120) as r:
            path.write_bytes(r.read())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest

panel={}
def add(name,series):
    windows=[]
    for h in sorted(series):
        idx=[h-1,h-2,h-3,h-24,h,h+1,h+2,h+3]
        if h%4 or not all(i in series for i in idx):
            continue
        clock=(h%24)*np.pi/12
        z=np.array([series[i] for i in idx])
        future=z[4:]
        windows.append([h,*z[:4],np.sin(clock),np.cos(clock),*future,future.mean(),
                        future.max(),np.ptp(future),max(abs(np.diff(future)))])
    a=np.array(windows,dtype='<f8')
    assert np.isfinite(a).all() and min(np.diff(a[:,0]))>=4
    s,t=int(.55*len(a)),int(.75*len(a))
    assert s>=512 and t-s>=128 and t<len(a)
    panel[name]=a
    print(name,len(a),s,t,len(a)-t)

with ZipFile(DATA/'275.zip') as archive:
    bikes={'casual':{},'registered':{}}
    for r in csv.DictReader(io.TextIOWrapper(archive.open('hour.csv'))):
        h=date.fromisoformat(r['dteday']).toordinal()*24+int(r['hr'])
        for key in bikes:
            assert h not in bikes[key]
            bikes[key][h]=float(r[key])
    for key,v in bikes.items():
        add('bike_'+key,v)
with ZipFile(DATA/'501.zip') as outer:
    with ZipFile(io.BytesIO(outer.read('PRSA2017_Data_20130301-20170228.zip'))) as archive:
        for path in sorted(archive.namelist()):
            if not path.endswith('.csv') or '__MACOSX' in path:
                continue
            series={}
            for r in csv.DictReader(io.TextIOWrapper(archive.open(path))):
                if r['PM2.5']=='NA':
                    continue
                h=date(int(r['year']),int(r['month']),int(r['day'])).toordinal()*24+int(r['hour'])
                assert h not in series
                series[h]=float(r['PM2.5'])
            add('air_'+r['station'],series)
with ZipFile(DATA/'235.zip') as archive:
    rows=archive.open('household_power_consumption.txt')
    next(rows)
    hours={}
    for line in rows:
        day,tm,value,_=line.split(b';',3)
        if value in (b'?',b''):
            continue
        hours.setdefault((day,tm[:2]),{})[int(tm[3:5])]=float(value)
    series={}
    for (day,hr),values in hours.items():
        if len(values)==60:
            d,m,y=map(int,day.split(b'/'))
            series[date(y,m,d).toordinal()*24+int(hr)]=sum(values.values())/60
    add('power',series)
assert len(panel)==15
np.savez_compressed(DATA/'panel.npz',**panel)
