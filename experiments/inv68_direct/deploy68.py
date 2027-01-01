"""Binary inference and exact substitution checks for centered scenario readers."""
from pathlib import Path
import struct
import sys
from fractions import Fraction as F

BASE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(BASE/'experiments/inv67_scenarios'))
from deploy67 import CACHE,CERT,PARAM,generate,zero,scale,up,EPS,metrics
from head import np,evaluate,parts,unpack_head

ROOT=BASE/'research/INV-68'
NEW=('UG','UQ','UP','UM','UA','UR','UK','UZ','U0')
OLD=('G','P','M','A','R','K','N4','N14','L4','T4','D','X','S')
HEADER=struct.Struct('<4s2sBH')


def source_code(arm):
    return 'Z' if arm=='U0' else arm[1]


def exact_apply(paths,body):
    p=list(map(F,struct.unpack('<77f',body)))
    mu=[sum(col)/16 for col in zip(*paths)]
    out=p[76]+sum(p[72+i]*mu[i] for i in range(4))
    for j in range(12):
        out+=p[60+j]*sum(max(F(0),p[48+j]+sum(p[12*i+j]*(s[i]-mu[i]) for i in range(4))) for s in paths)/16
    return out


def head_bound(d,ref,candidate):
    # The supported comparison fixes the reader except for a possible bias fault.
    assert ref[:-4]==candidate[:-4]
    p=list(map(F,struct.unpack('<77f',ref)))
    norm=sum(map(abs,p[72:76]))+2*sum(abs(p[60+j])*sum(abs(p[12*i+j]) for i in range(4)) for j in range(12))
    return F(d)*norm+abs(p[76]-F(struct.unpack_from('<f',candidate,304)[0]))


def verify_head(d,body,orig,stored):
    bad=body[:-4]+struct.pack('<f',struct.unpack_from('<f',body,304)[0]+4.)
    assert abs(exact_apply(orig,body)-exact_apply(stored,bad))>EPS
    assert head_bound(d,body,bad)>EPS
    return up(head_bound(d,body,body))


def unpack(blob):
    magic,letter,count,size=HEADER.unpack_from(blob)
    arm=letter.decode()
    assert magic==b'I068' and arm in NEW and count in (4,8)
    lo,span=np.frombuffer(blob,'<f4',12,HEADER.size).astype(float).reshape(2,6)
    scales=np.frombuffer(blob,'<f4',8,HEADER.size+48).astype(float).reshape(2,4)
    offset=HEADER.size+80
    src=blob[offset:offset+size]
    offset+=size
    heads=[]
    for i in range(4,count):
        key,m,sd=struct.unpack_from('<Bff',blob,offset)
        assert i==key and sd>0
        offset+=9
        length=308+8*(source_code(arm) in CERT)
        heads.append((m,sd,blob[offset:offset+length]))
        offset+=length
    assert offset==len(blob)
    return arm,lo,span,scales,src,heads


def infer(blob,raw):
    arm,lo,span,scales,src,heads=unpack(blob)
    paths=generate(source_code(arm),src,scale(raw,lo,span))
    mu,z=parts(paths)
    pred=scales[0]+mu*scales[1]
    for m,sd,b in heads:
        value=evaluate(unpack_head(b),mu,z)[0]
        pred=np.column_stack((pred,m+sd*value))
    return pred,paths
