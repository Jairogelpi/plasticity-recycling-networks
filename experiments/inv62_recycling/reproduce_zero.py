"""Independent reproduction of the post-run counterexample. No trainer or archive reader."""
from pathlib import Path
import hashlib
import numpy as np

cache = Path('data/downloads/public_benchmarks/inv59_tasks.npz')
with np.load(cache) as data:
    names = sorted(k for k in data.files if k.startswith('confirm/'))
    order = np.random.default_rng(6200).permutation(names)
    samples = np.random.default_rng(6201)
    for k in order[:16]:
        a = data[k].astype(float)
        cut = int(.7*len(a))
        indices = samples.choice(cut,150,replace=False)
    assert hashlib.sha256(k.encode()).hexdigest()[:16]=='3dc9158ded0c3d31'
train = a[indices,-1]
x,y = a[cut:,:6],a[cut:,6]
rng = np.random.default_rng(620115)
w = (rng.standard_normal((6,4))*np.sqrt(2/6)).astype('f').astype('e').astype(float)
v = (rng.standard_normal(4)*np.sqrt(2/4)).astype('f').astype('e').astype(float)
z = np.array([sum(max(0.,sum(row[i]*w[i,j] for i in range(6)))*v[j] for j in range(4)) for row in x])
p = float(np.float32(train.mean())) + float(np.float32(max(train.std(),1e-6)))*z
score = 1-sum((p-y)**2)/sum((y-y.mean())**2)
assert abs(score-.7584781068361375)<1e-10
print(len(y),score)
