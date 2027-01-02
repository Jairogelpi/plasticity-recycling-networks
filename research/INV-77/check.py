import os, json, subprocess, random
from collections import Counter
from pathlib import Path
from codec import Codec,train
os.chdir(Path(__file__).parent)
def expanded(w,d,t):
    p=3**(t%(d+1))
    u=3**(d+1)
    s=sum((i//p)%3 for i in w)
    op=t%5
    if op<2:
        i,j=(0,(s+t+1)%u) if op==0 else ((t+1)%u,0)
        if i in w:
            w.remove(i)
            w.append(j)
        return w
    if op==2: return [i-i//p%3*p for i in w]
    if op==3: return [(i+s*p)%u for i in w]
    return [i if i%2==0 else 0 for i in w]

trace=subprocess.check_output(['lean','--run','Trace.lean'],env={**os.environ,'LEAN_PATH':'.'},text=True).splitlines()
assert len(trace)==1000
idx=0
modes=Counter()
for d in (2,8,32,128):
    codec=Codec(d,512)
    w=[(i%16)*(3**d+5)%codec.limit for i in range(512)]
    b=Counter(w)
    for t in range(250):
        w=expanded(w,d,t)
        b=train(b,d,t)
        raw=bytes(json.loads(trace[idx]))
        idx+=1
        assert codec.load(b'\x00'+raw)==Counter(w)==b
        assert len(raw)==len(b)*(codec.k+codec.m)
        out=codec.save(b)
        modes[out[0]]+=1
        b=codec.load(out)
        assert b==Counter(w)
print('1000 mixed transitions agree across Lean bytes, Python full, sparse and reloaded hybrid')
print('d n types sparse raw selected_with_tag mode packed_dictionary_bits_rounded_to_bytes')
rng=random.Random(77)
for d,n,types in [(2,255,27),(2,255,2),(8,512,512),(32,4096,32),(128,4096,32),(128,4096,4096)]:
    c=Codec(d,n)
    ids=set()
    while len(ids)<types: ids.add(rng.randrange(c.limit))
    arr=list(ids)
    b=Counter(arr[j%types] for j in range(n))
    out=c.save(b)
    modes[out[0]]+=1
    assert c.load(out)==b
    print(d,n,types,*c.sizes(b)[:2],len(out),['sparse','raw','dense','packed'][out[0]],(types*(c.bits+n.bit_length())+7)//8)
assert len(modes)==4
c=Codec(2,255)
for bad in (b'',bytes([0,2,1,2,254]),bytes([0,27,255]),bytes([0,1,254]),bytes([0,2]),bytes([1,0]),bytes([2,0]),bytes([9])):
    try: c.load(bad)
    except ValueError: continue
    raise AssertionError('malformed state accepted')
print('8 malformed states rejected')
for _ in range(400):
    d=rng.choice([0,1,2,3,7,10,31,64,127,128,255])
    n=rng.choice([1,2,7,8,15,16,128,255,256,512,1024])
    c=Codec(d,n)
    ids=[rng.randrange(c.limit) for _ in range(rng.randrange(1,n+1))]
    b=Counter(rng.choice(ids) for _ in range(n))
    out=c.save(b)
    assert c.load(out)==b and len(out)<=c.raw+1
print('400 additional roundtrips including width and dimension boundaries')
# Exact INV-76 controller. Its previous dense implementation is the comparator.
import runpy
legacy=runpy.run_path(str(Path(__file__).parent.parent/'INV-76'/'check.py'))
dense_step,dense_pack,unit=(legacy[n] for n in ('run','pack','change'))
from codec import regroup
c=Codec(2,255)
w=[(i*17+i//7)%27 for i in range(255)]
old=dense_pack(w)
b=Counter(w)
for t in range(1000):
    x,y=t%2,t//2%2
    target=510*(x*y if t//100%2==0 else x^y)
    old=dense_step(old,x,y,target)
    p=sum(n*unit(i,x,y,0)[0] for i,n in b.items())
    g=(target>p)-(target<p)
    b=regroup(b,lambda i:unit(i,x,y,g)[1])
    out=c.save(b)
    b=c.load(out)
    assert bytes(b[i] for i in range(27))==old
print('1000 INV-76 checkpoints match; final types and bytes',len(b),len(out))
