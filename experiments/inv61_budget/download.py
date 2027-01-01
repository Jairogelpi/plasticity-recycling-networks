"""Run after INV-60 download.py."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

d = Path('data/downloads/public_benchmarks/inv61')
d.mkdir(exist_ok=True, parents=True)
for line in Path('research/INV-61/data.sha256').read_text().splitlines():
    digest, filename = line.split()
    key = filename.split('.')[0]
    slug = {'9':'auto+mpg','29':'computer+hardware','477':'real+estate+valuation+data+set'}[key]
    path = d / filename
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(f'https://archive.ics.uci.edu/static/public/{key}/{slug}.zip', timeout=60) as r:
            data = r.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(filename)
    if not path.exists():
        path.write_bytes(data)
    print(filename, 'OK')
