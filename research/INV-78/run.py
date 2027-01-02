"""Finite engineering experiment. See PREREGISTRATION.md."""
import os
for v in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[v]='1'
import sys,json,time,struct
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'INV-77'))
from codec import Codec
codec=Codec(63,64)  # 64 ternary digits total, no extra bias
def dataset():
    X,Y=load_digits(return_X_y=True)
    X=X.astype(np.int32)-8
    for t in range(5):
        sets=[[],[],[]]
        for c in (2*t,2*t+1):
            ids=np.flatnonzero(Y==c)
            for s,piece in zip(sets,np.split(ids,[len(ids)*3//5,len(ids)*4//5])):
                s.extend(piece)
        known={X[i].tobytes() for i in sets[0]+sets[1]}
        n=len(sets[2])
        sets[2]=[i for i in sets[2] if X[i].tobytes() not in known]
        yield [(X[s],2*(Y[s]%2)-1) for s in sets],n-len(sets[2])
def bank(seed,t):
    W=np.random.default_rng([seed,t]).integers(-1,2,(512,64),dtype=np.int32)
    assert len(np.unique(W,axis=0))==512
    return W
def votes(X,W):
    return np.where(X@W.T>=0,1,-1)
def fit(A,y,lam,unique=False):
    a=np.arange(64)
    freq=np.bincount(a,minlength=512)
    r=A[a].sum(0)-32*y
    for _ in range(4):
        for j,i in enumerate(a):
            r-=A[i]
            freq[i]-=1
            cost=2*(A@r)+lam*len(y)*(freq==0)
            if unique: cost[freq>0]=10**15
            k=cost.argmin()
            if cost[i]==cost[k]: k=i
            a[j]=k
            r+=A[k]
            freq[k]+=1
    assert not unique or len(set(a))==64
    return a
def metrics(V,y):
    s=V.sum(1)
    return dict(acc=float(((s>=0)==(y>0)).mean()),
                div=float(((64*64-s*s)/(2*64*63)).mean()))
def code(w):
    return sum((int(x)+1)*3**k for k,x in enumerate(w))
def uncode(i):
    return [(i//(3**k))%3-1 for k in range(64)]
def encode(W):
    return codec.save(Counter(map(code,W)))
def infer(payload,X):
    b=codec.load(payload)
    return votes(X,np.array([uncode(i) for i in b]))@np.array(list(b.values()))
def index_code(a):
    assert min(a)>=0 and max(a)<512
    return sum(int(i)<<(9*j) for j,i in enumerate(a)).to_bytes(72,'little')
def archive(seed,blobs):
    return struct.pack('<4sIB',b'I078',seed,len(blobs))+b''.join(
        struct.pack('<BH',t,len(b))+b for t,b in enumerate(blobs))
def read(buf):
    tag,seed,n=struct.unpack_from('<4sIB',buf)
    assert tag==b'I078'
    pos=9
    for _ in range(n):
        t,k=struct.unpack_from('<BH',buf,pos)
        pos+=3
        yield t,buf[pos:pos+k]
        pos+=k
    assert pos==len(buf)
def evaluate(seed,data):
    track={m:[] for m in ['free','chosen','distinct','index','linear','zero']}
    old=[]
    rows=[]
    for t,(sets,dropped) in enumerate(data):
        (X,y),(VX,vy),(TX,ty)=sets
        start=time.perf_counter()
        W=bank(seed,t)
        A=np.ascontiguousarray(votes(X,W).T)
        V=votes(VX,W)
        base=time.perf_counter()-start
        shortlist=[]
        for lam in [0,1,4,16,64,256]:
            start=time.perf_counter()
            a=fit(A,y,lam)
            b=encode(W[a])
            val=metrics(V[:,a],vy)
            elapsed=time.perf_counter()-start
            if lam==0:
                ref=val
                free=a
                cost=elapsed
            if val['acc']>=ref['acc']-.01 and val['div']>=.9*ref['div']:
                shortlist.append((len(b),-val['acc'],lam,a))
            base+=elapsed
        _,_,lam,a=min(shortlist,key=lambda z:z[:3])
        ids=dict(free=free,chosen=a,distinct=fit(A,y,0,True),zero=np.arange(64))
        T=votes(TX,W)
        row=dict(seed=seed,task=t,n=len(ty),excluded=dropped,lam=lam,
                 selection_s=base,free_fit_encode_validation_s=cost)
        for name,ix in ids.items():
            b=encode(W[ix])
            track[name].append(b)
            score=T[:,ix].sum(1)
            assert np.array_equal(score,infer(b,TX))
            row[name]={**metrics(T[:,ix],ty),'types':len(set(ix)),'payload':len(b)}
        # A direct, library-free implementation can regenerate a seeded bank.
        ib=index_code(a)
        track['index'].append(ib)
        order=[(int.from_bytes(ib,'little')>>(9*k))&511 for k in range(64)]
        assert np.array_equal(a,order)
        assert np.array_equal(votes(TX,bank(seed,t)[order]).sum(1),T[:,a].sum(1))
        mu=X[y>0].mean(0)
        nu=X[y<0].mean(0)
        lin=np.r_[mu-nu,(nu@nu-mu@mu)/2].astype('<f4')
        track['linear'].append(lin.tobytes())
        row['linear']=dict(acc=float(((TX@lin[:-1]+lin[-1]>=0)==(ty>0)).mean()))
        old.append(T[:,a].sum(1))
        for j,buf in read(archive(seed,track['chosen'])):
            assert np.array_equal(old[j],infer(buf,data[j][0][2][0]))
        rows.append(row)
    sizes={k:len(archive(seed,v)) for k,v in track.items()}
    assert max(sizes.values())<=5000
    return rows,sizes
def main():
    data=list(dataset())
    rows=[]; sizes=[]
    for seed in range(7800,7810):
        r,s=evaluate(seed,data)
        rows+=r; sizes.append(s)
    avg=lambda k,p='acc',rs=rows:float(np.mean([r[k][p] for r in rs]))
    table={k:{'bytes':float(np.mean([s[k] for s in sizes])),
              'acc':avg(k if k!='index' else 'chosen')} for k in sizes[0]}
    for k in ['free','chosen','distinct','zero']:
        table[k].update(div=avg(k,'div'),types=avg(k,'types'))
    tasks=[{k:avg(k,'acc',[r for r in rows if r['task']==i]) for k in ['free','chosen','linear']} for i in range(5)]
    gates=dict(A=table['chosen']['bytes']<=.5*table['free']['bytes'],
        B=avg('chosen')>=max(.9,avg('free')-.01) and all(t['chosen']>=t['free']-.03 for t in tasks),
        C=avg('chosen','div')>=.9*avg('free','div'),
        D=all(t['chosen']>.85 for t in tasks[1:]),control=avg('chosen')>=avg('zero')+.15)
    summary=dict(table=table,tasks=tasks,gates=gates,selected=Counter(r['lam'] for r in rows),
                 selection_s=sum(r['selection_s'] for r in rows),free_s=sum(r['free_fit_encode_validation_s'] for r in rows))
    print(json.dumps(summary,indent=2))
    (ROOT/'results.json').write_text(json.dumps(dict(summary=summary,rows=rows,sizes=sizes),indent=1)+'\n')
if __name__=='__main__': main()
