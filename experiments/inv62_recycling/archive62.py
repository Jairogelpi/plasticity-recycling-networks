"""Archive runtime. No trainer, witnesses or task labels needed for inference."""
import io
import struct
import numpy as np

LIMIT = 4096
HEADER = struct.Struct('<4sIII')
ROUTE = struct.Struct('<8scHff')


def router_bytes():
    return ROUTE.size


def empty(seed):
    return HEADER.pack(b'R062',seed,0,0)


def append(blob, key, kind, m, sd, payload, position):
    magic,seed,n,_ = HEADER.unpack_from(blob)
    route = ROUTE.pack(key,kind,len(payload),m,sd)
    return HEADER.pack(magic,seed,n+1,position)+blob[HEADER.size:]+route+payload


def entries(blob):
    f = io.BytesIO(blob)
    magic,seed,n,pos = HEADER.unpack(f.read(HEADER.size))
    assert magic==b'R062' and n<=pos<=50
    for _ in range(n):
        key,kind,size,m,sd = ROUTE.unpack(f.read(router_bytes()))
        data = f.read(size)
        assert len(data)==size
        yield key,kind,m,sd,data
    assert not f.read()


def features(x, kind):
    if kind==b'L':
        return x
    i,j = np.triu_indices(6)
    return np.column_stack((x,x[:,i]*x[:,j]))


def eval_body(kind, data, x):
    if kind in (b'L',b'D'):
        coeff = np.frombuffer(data,'<f2').astype(float)
        return features(x,kind)@coeff[:-1]+coeff[-1]
    if kind==b'T':
        f = io.BytesIO(data)
        def walk():
            j,threshold = struct.unpack('<Be',f.read(3))
            return threshold if j==255 else np.where(x[:,j]<threshold,walk(),walk())
        y = sum(walk() for _ in range(4))+np.zeros(len(x))
        assert not f.read()
        return y
    assert kind in (b'P',b'Q',b'C',b'A')
    p = np.frombuffer(data,'<f4' if kind==b'P' else '<f2',count=39).astype(float)
    return np.maximum(0,x@p[:24].reshape(6,4)+p[24:28])@p[28:32]+x@p[32:38]+p[38]


def query(blob,key,x):
    assert x.shape[1]==6 and np.max(np.abs(x))<=1
    for name,kind,m,sd,data in entries(blob):
        if name==key:
            return m+sd*eval_body(kind,data,x)
    raise KeyError(key)
