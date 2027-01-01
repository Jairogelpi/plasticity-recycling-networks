"""Turn INV-59 public cache into anonymous product keys and numeric arrays only."""
import hashlib
from pathlib import Path
import numpy as np

cache = Path('data/downloads/public_benchmarks/inv59_tasks.npz')
assert hashlib.sha256(cache.read_bytes()).hexdigest() == '0abb6a4460b9618003814fe4d76e3efae11d07b6cfb2f5a7d9a4407c3c356d0b'
with np.load(cache) as data:
    names = sorted(k for k in data.files if k.startswith('confirm/'))
    records = {hashlib.sha256(k.encode()).hexdigest()[:16]: data[k] for k in names}
    assert len(records)==459 and all(a.shape[1]==7 and np.isfinite(a).all() for a in records.values())
    np.savez_compressed(cache.with_name('inv62.npz'),**records)
