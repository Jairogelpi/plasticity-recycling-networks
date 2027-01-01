"""Post-run diagnostic, without refitting. Exact collision and empirical size of feature changes."""
import numpy as np
from fractions import Fraction as F
from deploy67 import ROOT, CACHE, unpack, infer, features

blob=(ROOT/'models/air_Tiantan-32-G.bin').read_bytes()
proj=unpack(blob)[4]
assert (proj[:,4]!=0).all()
# Two laws with different ranges but the same means. Stay on one side of all hinges.
eps=min(abs(F(float(row[-1]))) for row in proj)/2
v=[eps,-eps,eps,-eps]
assert eps<1
for row in proj:
    w=list(map(F,map(float,row)))
    delta=sum(w[i]*v[i]/3 for i in range(4))
    assert (max(0,w[4]+delta)+max(0,w[4]-delta))/2==max(0,w[4])
print('Exact collision, ranges 0 vs',2*eps)
changes=[]
with np.load(CACHE) as data:
    for name in sorted(data.files):
        a=data[name]
        test=a[int(.75*len(a)):,1:7]
        b=(ROOT/'models'/f'{name}-32-G.bin').read_bytes()
        assert np.array_equal(unpack(b)[4],proj)
        _,paths=infer(b,test)
        full=features(paths,proj)[:,14:]
        collapsed=features(np.repeat(paths.mean(1,keepdims=True),16,axis=1),proj)[:,14:]
        changes.append(abs(full-collapsed))
diff=np.vstack(changes)
print(diff.shape,'fraction <=1e-10',np.mean(diff<=1e-10),'mean absolute change',diff.mean())
