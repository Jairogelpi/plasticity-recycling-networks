"""Archive, deployment and continuous substitution checks for INV-66."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'

import sys
import struct
import math
from fractions import Fraction as Q
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(BASE/'experiments/inv65_temporal'))
from deploy65 import CACHE,REC,scale,square,predict,origin,EPS,certify

ROOT=BASE/'research/INV-66'
ARMS=('N4','N8','N14','Q14','Z14','L4','L8','L14','T4','T8','T14','D','X','S')
PAIRS=[(i,i) for i in range(4)]+[(i,j) for i in range(4) for j in range(i+1,4)]
HEAD=struct.Struct('<4s3sB')


def width(arm):
    return int(arm[1:]) if len(arm)>1 else 4


def unpack(blob):
    magic,code,count=HEAD.unpack_from(blob)
    arm=code.rstrip(b'\0').decode()
    assert magic==b'I066' and arm in ARMS and count in (width(arm),width(arm)+4)
    lo,span=np.frombuffer(blob,'<f4',count=12,offset=HEAD.size).astype(float).reshape(2,6)
    pos=HEAD.size+48
    records=[]
    for i in range(count):
        key,k,size,m,sd=REC.unpack_from(blob,pos)
        pos+=REC.size
        assert key==i and sd>0
        records.append((k,m,sd,blob[pos:pos+size]))
        pos+=size
    assert pos==len(blob)
    return arm,lo,span,records


def phi(src,x):
    preds=np.column_stack([predict(k,b,x) for k,m,sd,b in src])
    u=np.clip(preds[:,:4],-3,3)/3
    columns=[square(u)]
    for h,(i,j) in enumerate(PAIRS[:len(src)-4],4):
        _,m,sd,_=src[h]
        c=(preds[:,h]*sd+m)/9-u[:,i]*u[:,j]
        columns.append(np.clip(c,0 if i==j else -1,1)[:,None])
    return np.hstack(columns)


def query(blob,i,raw):
    arm,lo,span,recs=unpack(blob)
    k,m,sd,b=recs[i]
    x=scale(raw,lo,span)
    if i<width(arm) or arm in ('D','X','S'):
        return m+sd*predict(k,b,x)
    assert k==b'R'
    z=phi(recs[:width(arm)],x)
    w=np.frombuffer(b,'<f4',count=z.shape[1]+1).astype(float)
    return m+sd*(z@w[:-1]+w[-1])


def adapter_bound(src,reference,candidate):
    # All features are bounded by one on the full box.
    w=[Q(float(v)) for v in np.frombuffer(reference,'<f4')]
    v=[Q(float(t)) for t in np.frombuffer(candidate,'<f4')]
    e=[Q(struct.unpack_from('<d',b,78)[0]) for k,m,sd,b in src]
    d=[x/3 for x in e[:4]]
    errors=d+[d[i]+d[j] for i in range(4) for j in range(i,4)]
    for h,(i,j) in enumerate(PAIRS[:len(src)-4],4):
        errors.append(Q(src[h][2])*e[h]/9+d[i]+d[j])
    assert len(v)==len(w)==len(errors)+1
    return sum(abs(a-b) for a,b in zip(w,v))+sum(abs(a)*err for a,err in zip(w,errors))


def at_zero(src,body,original):
    z=[origin(b[86:],'f') if original else origin(b[:78],'e') for k,m,sd,b in src]
    u=[min(Q(3),max(Q(-3),a))/3 for a in z[:4]]
    vec=u+[u[i]*u[j] for i in range(4) for j in range(i,4)]
    for h,(i,j) in enumerate(PAIRS[:len(src)-4],4):
        k,m,sd,b=src[h]
        c=(Q(m)+Q(sd)*z[h])/9-u[i]*u[j]
        vec.append(min(Q(1),max(Q(0 if i==j else -1),c)))
    return sum(Q(float(w))*a for w,a in zip(np.frombuffer(body,'<f4'),vec+[Q(1)]))


def check(src,body):
    false=body[:-4]+struct.pack('<f',struct.unpack('<f',body[-4:])[0]+4.)
    assert abs(at_zero(src,body,True)-at_zero(src,false,False))>EPS
    assert adapter_bound(src,body,false)>EPS
    bound=adapter_bound(src,body,body)
    upper=math.nextafter(float(bound),math.inf)
    assert Q(upper)>=bound
    return upper


def diagnostic(src,lo,span,train,test):
    if len(src)==4:
        return None
    def eval_moments(a):
        v=phi(src,scale(a[:,1:7],lo,span))
        r=np.column_stack([(a[:,7+i]-src[i][1])/(3*src[i][2]) for i in range(4)])-v[:,:4]
        truth=np.column_stack([r[:,i]*r[:,j] for i,j in PAIRS[:len(src)-4]])
        return v[:,14:],truth
    _,prior=eval_moments(train)
    pred,actual=eval_moments(test)
    out={}
    for name,subset in [('diag',slice(0,4)),('cross',slice(4,10))]:
        if name=='cross' and len(src)<14:
            continue
        out[name]=[float(np.mean((p[:,subset]-actual[:,subset])**2)) for p in (pred,prior.mean(0,keepdims=True))]
    if len(src)==14:
        M=np.empty((len(test),4,4))
        for k,(i,j) in enumerate(PAIRS):
            M[:,i,j]=M[:,j,i]=pred[:,k]
        out['indefinite']=int(np.sum(np.linalg.eigvalsh(M)[:,0]<-1e-8))
    return out
