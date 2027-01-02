"""Finite engineering checks, no claim of model accuracy or competitive speed."""
import json
from itertools import product
from random import Random

def raw(w):
    return sum(4*a*b for a,b in w)

def pack(w):
    return encode(sum((a+b)**2 for a,b in w),sum((a-b)**2 for a,b in w))

def encode(u,v):
    return [u-v] if not u or not v else [u,v]

def decode(c):
    if len(c)==1:
        return max(0,c[0]),max(0,-c[0])
    return c

def output(c):
    u,v=decode(c)
    return u-v

def full(w,event):
    if event[0]=='grow':
        return event[1]+w
    x,y,r=event
    g=r*x*(x*raw(w)-y)
    return [(a-g*b,b-g*a) for a,b in w]

def step(c,event):
    u,v=decode(c)
    if event[0]=='grow':
        a,b=decode(pack(event[1]))
        return encode(u+a,v+b)
    x,y,r=event
    g=r*x*(x*(u-v)-y)
    return encode(u*(1-g)**2,v*(1+g)**2)

def saved(c):
    return json.dumps(c,separators=(',',':')).encode('ascii')

def checks():
    pairs=list(product(range(-2,3),repeat=2))
    n=0
    for w in product(pairs,repeat=2):
        for event in product(range(-1,2),range(-2,3),range(3)):
            assert pack(full(w,event))==step(pack(w),event)
            n+=1
    print('one-step checks',n)
    rng=Random(7501)
    w=[rng.choice(pairs) for _ in range(1024)]
    c=pack(w)
    print('initial JSON bytes, expanded / compact / direct two-moment representation',
          len(saved(w)), len(saved(c)),len(saved([raw(w),sum(a*a+b*b for a,b in w)])))
    for i in range(1000):
        # Bounded deterministic stress inputs, not an external learning task.
        if i%7==0:
            e=('grow',[rng.choice(pairs) for _ in range(4)])
        else:
            e=(1,raw(w)+rng.choice([-1,0,1]),1)
        w=full(w,e)
        c=step(json.loads(saved(c)),e)
        assert output(c)==raw(w) and c==pack(w)
    print('1000 mixed steps with checkpoint reload: OK')
    # Same packed state, different behavior under unmodelled coordinate masks.
    a,b=[(1,2),(3,4)],[(3,4),(1,2)]
    assert pack(a)==pack(b)
    def masked(z):
        return raw(full(z[:1],(1,raw(z[:1])-1,1))+z[1:])
    assert masked(a)!=masked(b)
    # Large values, even with no new parameters.
    c=pack([(1,4)])
    sizes=[len(saved(c))]
    for _ in range(6):
        c=step(c,(1,0,1))
        sizes.append(len(saved(c)))
    print('outside-contract mask outputs',masked(a),masked(b))
    print('unstable stream compact JSON bytes',sizes)
if __name__=='__main__':
    checks()
