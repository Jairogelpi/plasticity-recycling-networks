"""Binary runtime and rational certificate for uniform joint trajectory laws."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'
from pathlib import Path
import math
import sys
import struct
from fractions import Fraction as F
import numpy as np

BASE=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(BASE/'experiments/inv66_moments'),str(BASE/'experiments/inv65_temporal')]
from deploy66 import CACHE,scale,square,predict

ROOT=BASE/'research/INV-67'
OLD=BASE/'research/INV-66'
HEAD=struct.Struct('<4scBH')
NEW='GQZPMARK'
CERT='GZPM'
LEGACY=('N4','N14','L4','T4','D','X','S')
SHIFT=(0,3,7,11)
EPS=F(3,10)
PARAM=6*12+12+12*64+64
PAIRS=[(i,j) for i in range(4) for j in range(i,4)]


def up(x):
    v=math.nextafter(float(x),math.inf)
    assert F(v)>=x
    return v


def exact(body,fmt):
    return [F(w) for w in struct.unpack('<916'+fmt,body)]


def bound(raw,half):
    a=exact(raw,'f')
    b=exact(half,'e')
    err=[]
    mag=[]
    for i in range(12):
        ids=range(i,84,12)
        err.append(sum(abs(a[j]-b[j]) for j in ids))
        mag.append(max(F(0),a[72+i]+sum(abs(a[j]) for j in range(i,72,12))))
    limits=[]
    for j in range(64):
        e=abs(a[852+j]-b[852+j])
        for i in range(12):
            idx=84+64*i+j
            e+=abs(a[idx]-b[idx])*mag[i]+abs(b[idx])*err[i]
        limits.append(e)
    return max(limits)


def zero(body,fmt,arm):
    w=exact(body,fmt)
    v=[w[852+j]+sum(max(F(0),w[72+i])*w[84+64*i+j] for i in range(12)) for j in range(64)]
    rows=[v[j:j+4] for j in range(0,64,4)]
    if arm=='P':
        rows=[[rows[(k-SHIFT[j])%16][j] for j in range(4)] for k in range(16)]
    if arm=='M':
        rows=[[sum(c)/16 for c in zip(*rows)]]*16
    return rows


def certify(raw,half,arm):
    # Shift an entire marginal. Its mean separates the two laws at x=0.
    bad=bytearray(half)
    for k in range(16):
        pos=2*(852+4*k)
        struct.pack_into('<e',bad,pos,struct.unpack_from('<e',half,pos)[0]+4.)
    a,b=zero(raw,'f',arm),zero(bad,'e',arm)
    assert abs(sum(x[0]-y[0] for x,y in zip(a,b))/16)>EPS
    assert bound(raw,bad)>EPS
    return up(bound(raw,half))


def exact_features(rows,proj):
    def clip(v):
        return min(F(3),max(F(-3),v))/3
    u=[clip(sum(c)/16) for c in zip(*rows)]
    out=u+[u[i]*u[j] for i,j in PAIRS]
    for row in proj:
        w=list(map(F,map(float,row)))
        out.append(sum(max(F(0),w[4]+sum(w[i]*clip(v[i]) for i in range(4))) for v in rows)/16)
    return out+[F(1)]


def head_bound(d,proj,ref,candidate):
    # Hidden projections may be larger than one, hence the explicit magnitude.
    e=F(d)/3
    changes=[e]*4+[2*e]*10
    maxima=[F(1)]*14
    for row in proj:
        w=list(map(F,map(float,row)))
        s=sum(map(abs,w[:4]))
        changes.append(s*e)
        maxima.append(max(F(0),s+w[4]))
    w=list(map(F,struct.unpack('<39f',ref)))
    v=list(map(F,struct.unpack('<39f',candidate)))
    return sum(abs(a)*b for a,b in zip(w,changes))+sum(abs(a-b)*c for a,b,c in zip(w,v,maxima+[F(1)]))


def certify_head(d,proj,body,orig,stored):
    bad=body[:-4]+struct.pack('<f',struct.unpack_from('<f',body,152)[0]+4.)
    def apply(b,x):
        return sum(F(v)*z for v,z in zip(struct.unpack('<39f',b),x))
    assert abs(apply(body,orig)-apply(bad,stored))>EPS
    assert head_bound(d,proj,body,bad)>EPS
    return up(head_bound(d,proj,body,body))


def unpack(blob):
    magic,letter,count,size=HEAD.unpack_from(blob)
    arm=letter.decode()
    assert magic==b'I067' and arm in NEW and count in (4,8)
    lo,span=np.frombuffer(blob,'<f4',12,HEAD.size).astype(float).reshape(2,6)
    scales=np.frombuffer(blob,'<f4',8,HEAD.size+48).astype(float).reshape(2,4)
    proj=np.frombuffer(blob,'<f2',120,HEAD.size+80).astype(float).reshape(24,5)
    off=HEAD.size+320
    source=blob[off:off+size]
    off+=size
    heads=[]
    for i in range(4,count):
        key,m,sd=struct.unpack_from('<Bff',blob,off)
        assert i==key and sd>0
        off+=9
        length=156+8*(arm in CERT)
        heads.append((m,sd,blob[off:off+length]))
        off+=length
    assert off==len(blob)
    return arm,lo,span,scales,proj,source,heads


def generate(arm,source,x):
    if arm=='K':
        bank=np.frombuffer(source,'<f2').astype(float).reshape(320,10)
        dist=np.zeros((len(x),320))
        for j in range(6):
            dist+=(x[:,j,None]-bank[:,j])**2
        return bank[np.argsort(dist,axis=1,kind='stable')[:,:16],6:]
    if arm=='R':
        offset=0
        cols=[]
        for _ in range(4):
            length=struct.unpack_from('<H',source,offset)[0]
            offset+=2
            cols.append(predict(b'T',source[offset:offset+length],x))
            offset+=length
        return np.column_stack(cols)[:,None,:]+np.frombuffer(source,'<f2',offset=offset).astype(float).reshape(16,4)
    if arm=='A':
        p=np.frombuffer(source,'<f2').astype(float)
        return (x@p[:384].reshape(6,64)+p[384:]).reshape(-1,16,4)
    p=np.frombuffer(source,'<f2',PARAM).astype(float)
    hidden=np.maximum(0,x@p[:72].reshape(6,12)+p[72:84])
    y=(hidden@p[84:852].reshape(12,64)+p[852:]).reshape(-1,16,4)
    if arm=='P':
        return np.stack([np.roll(y[:,:,j],k,axis=1) for j,k in enumerate(SHIFT)],axis=2)
    if arm=='M':
        return np.repeat(y.mean(1,keepdims=True),16,axis=1)
    return y


def features(y,proj):
    u=np.clip(y.mean(1),-3,3)/3
    v=np.clip(y,-3,3)/3
    relu=np.maximum(0,v@proj[:,:4].T+proj[:,4])
    return np.column_stack((square(u),relu.mean(1)))


def infer(blob,raw):
    arm,lo,span,scales,proj,src,heads=unpack(blob)
    y=generate(arm,src,scale(raw,lo,span))
    pred=scales[0]+y.mean(1)*scales[1]
    if heads:
        z=features(y,proj)
        for m,sd,b in heads:
            v=np.frombuffer(b,'<f4',39).astype(float)
            pred=np.column_stack((pred,m+sd*(z@v[:-1]+v[-1])))
    return pred,y


def metrics(y,truth):
    # Exact expectation over the 16 atoms, including the zero self-distances.
    energy=np.linalg.norm(y-truth[:,None,:],axis=2).mean(1)
    for i in range(15):
        energy-=np.linalg.norm(y[:,i,None,:]-y[:,i+1:,:],axis=2).sum(1)/256
    vs=[]
    for i,j in PAIRS:
        if i!=j:
            vs.append((abs(truth[:,i]-truth[:,j])-abs(y[:,:,i]-y[:,:,j]).mean(1))**2)
    return [float(energy.mean()),float(np.mean(vs))]
