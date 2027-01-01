"""Pure deployment format and continuous substitution checks."""
import sys
import struct
import io
import math
from fractions import Fraction as Q
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(BASE),str(BASE/'experiments/inv62_recycling'),str(BASE/'experiments/inv61_budget')]
from bounds import certify, origin, EPS
from archive62 import eval_body
from runtime import read_tree

ROOT=BASE/'research/INV-65'
CACHE=BASE/'data/downloads/public_benchmarks/inv65/panel.npz'
HEAD=struct.Struct('<4scB')
REC=struct.Struct('<BcHff')
ARMS='NQZLTDXS'


def scale(x,low,span):
    return np.where(span==0,0,np.clip(2*(x-low)/np.where(span==0,1,span)-1,-1,1))


def square(x):
    i,j=np.triu_indices(x.shape[1])
    return np.column_stack((x,x[:,i]*x[:,j]))


def unpack(blob):
    magic,arm,count=HEAD.unpack_from(blob)
    assert magic==b'I065' and count in (4,8)
    low,span=np.frombuffer(blob,'<f4',count=12,offset=HEAD.size).astype(float).reshape(2,6)
    pos=HEAD.size+48
    records={}
    for i in range(count):
        key,k,size,m,sd=REC.unpack_from(blob,pos)
        pos+=REC.size
        assert key==i and sd>0
        records[key]=(k,m,sd,blob[pos:pos+size])
        pos+=size
    assert pos==len(blob)
    return arm.decode(),low,span,records


def predict(k,b,x):
    if k in (b'A',b'Q'):
        return eval_body(k,b,x)
    if k==b'T':
        f=io.BytesIO(b)
        val=np.zeros(len(x))+sum(read_tree(f,x) for _ in range(24))
        assert not f.read()
        return val
    assert k in (b'L',b'D',b'C')
    z=x if k==b'L' else square(x)
    w=np.frombuffer(b,'<f4',count=z.shape[1]+1).astype(float)
    return z@w[:-1]+w[-1]


def signal(records,x):
    return np.clip(np.column_stack([predict(records[j][0],records[j][3],x) for j in range(4)]),-3,3)/3


def query(blob,i,raw):
    arm,lo,span,records=unpack(blob)
    k,m,sd,b=records[i]
    x=scale(raw,lo,span)
    if i>=4 and arm in 'NQZLT':
        x=signal(records,x)
    return m+sd*predict(k,b,x)


def composition_bound(records,reference,candidate):
    # Both maps use the same fixed adapter in deployment. Allow a changed
    # adapter here so the rejection test exercises the same bound.
    w=list(map(Q,struct.unpack('<15f',reference)))
    v=list(map(Q,struct.unpack('<15f',candidate)))
    d=[Q(struct.unpack_from('<d',records[i][3],78)[0])/3 for i in range(4)]
    errors=d+[d[i]+d[j] for i in range(4) for j in range(i,4)]
    return sum(abs(a-b) for a,b in zip(w,v))+sum(abs(a)*e for a,e in zip(w,errors))


def at_zero(records,adapter,original):
    z=[]
    for i in range(4):
        b=records[i][3]
        val=origin(b[86:],'f') if original else origin(b[:78],'e')
        z.append(min(Q(3),max(Q(-3),val))/3)
    phi=z+[z[i]*z[j] for i in range(4) for j in range(i,4)]+[Q(1)]
    return sum(Q(w)*v for w,v in zip(struct.unpack('<15f',adapter),phi))


def certify_adapter(records,adapter):
    false=adapter[:-4]+struct.pack('<f',struct.unpack_from('<f',adapter,56)[0]+4.)
    assert abs(at_zero(records,adapter,True)-at_zero(records,false,False))>EPS
    assert composition_bound(records,adapter,false)>EPS
    bound=composition_bound(records,adapter,adapter)
    upper=math.nextafter(float(bound),math.inf)
    assert Q(upper)>=bound
    return upper
