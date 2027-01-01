import io
import math
import struct
import sys
from fractions import Fraction as Q
import numpy as np
from prepare import BASE

sys.path.insert(0,str(BASE/'experiments/inv65_temporal'))
from deploy65 import HEAD, REC, scale, square, predict, read_tree, origin, EPS, certify

ARMS = 'CFBLTQZOSXDR'
CERT = 'CFBZO'


def router_bytes(count):
    return HEAD.size + count*REC.size


def unpack(blob):
    magic, arm, n = HEAD.unpack_from(blob)
    assert magic == b'I069' and n in (8,16,20)
    lo, span = np.frombuffer(blob,'<f4',12,HEAD.size).astype(float).reshape(2,6)
    pos = HEAD.size+48
    records = []
    for i in range(n):
        j,k,size,m,sd = REC.unpack_from(blob,pos)
        assert j == i and sd > 0
        pos += REC.size
        records.append((k,m,sd,blob[pos:pos+size]))
        pos += size
    assert pos == len(blob) == router_bytes(n)+48+sum(len(r[-1]) for r in records)
    return arm.decode(),lo,span,records


def value(record,x):
    k,_,_,b = record
    if k != b'T':
        return predict(k,b,x)
    f = io.BytesIO(b)
    y = sum(read_tree(f,x) for _ in range(18))+np.zeros(len(x))
    assert not f.read()
    return y


def features(arm,records,i,x):
    if i < 8 or arm in 'SXDR':
        return x
    def signals(start,z):
        return np.clip(np.column_stack([value(r,z) for r in records[start:start+8]]),-3,3)/3
    a = signals(0,x)
    if i >= 16 and arm != 'F':
        b = signals(8,np.column_stack((a,x)) if arm == 'B' else a)
        a = np.column_stack((a,b,a*b))
    return np.column_stack((a,x)) if arm == 'B' else a


def query(blob,i,raw):
    arm,lo,span,records = unpack(blob)
    rec = records[i]
    return rec[1]+rec[2]*value(rec,features(arm,records,i,scale(raw,lo,span)))


def weights(raw):
    return list(map(Q,struct.unpack(f'<{len(raw)//4}f',raw)))


def affine(w,z):
    assert len(w) == len(z)+1
    return sum(a*b for a,b in zip(w,z))+w[-1]


def propagated(arm,records,final,mode):
    # Evaluate exact zero witnesses or propagate componentwise uniform errors.
    def clip(v):
        return min(Q(3),max(Q(-3),v))/3
    skip = [Q(0)]*6 if arm == 'B' else []
    a,b = [],[]
    for _,_,_,p in records[:8]:
        if mode == 'error':
            a.append(Q(struct.unpack_from('<d',p,78)[0])/3)
        else:
            a.append(clip(origin(p[86:],'f') if mode == 'ref' else origin(p[:78],'e')))
    if not final or arm == 'F':
        return a+skip
    for _,_,_,p in records[8:16]:
        b.append(Q(struct.unpack('<d',p[-8:])[0])/3 if mode == 'error'
                 else clip(affine(weights(p[:-8]),a+skip)))
    return a+b+[u+v if mode == 'error' else u*v for u,v in zip(a,b)]+skip


def adapter(arm,records,raw):
    w = weights(raw)
    final = len(records) == 16
    errors = propagated(arm,records,final,'error')
    def bound(v):
        return sum(abs(u-t) for u,t in zip(w,v))+sum(abs(u)*e for u,e in zip(w,errors))
    false = weights(raw[:-4]+struct.pack('<f',float(w[-1])+4))
    ref = affine(w,propagated(arm,records,final,'ref'))
    assert abs(ref-affine(false,propagated(arm,records,final,'half'))) > EPS
    assert bound(false) > EPS
    upper = math.nextafter(float(bound(w)),math.inf)
    assert bound(w) <= Q(upper) <= EPS
    return upper
