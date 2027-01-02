"""Cross-language equivalence and exact payloads, not an accuracy benchmark."""
import json, math, os, subprocess
from pathlib import Path
os.chdir(Path(__file__).parent)
def pack(w):
    if len(w)>255 or any(i not in range(27) for i in w):
        raise ValueError('out of contract')
    return bytes(w.count(i) for i in range(27))

def change(i,x,y,d):
    a,b,c=(i//k%3-1 for k in (1,3,9))
    z=a*x+b*y+c
    clamp=lambda v:max(0,min(2,1+v))
    j=clamp(a+d*x)+3*clamp(b+d*y)+9*clamp(c+d) if abs(z)<=1 else i
    return clamp(z),j

def run(b,x,y,t):
    p=sum(n*change(i,x,y,0)[0] for i,n in enumerate(b))
    d=(t>p)-(t<p)
    acc=bytearray(27)
    for i,n in enumerate(b):
        acc[change(i,x,y,d)[1]]+=n
    return bytes(acc)

# Stars and bars, fixed total 255. Rank the 26 separator positions.
count=math.comb(281,26)
size=((count-1).bit_length()+7)//8
def rank(b):
    if len(b)!=27 or sum(b)!=255:
        raise ValueError('fixed width required')
    v=sum(math.comb(sum(b[:j])+j-1,j) for j in range(1,27))
    return v.to_bytes(size,'little')

def unrank(payload):
    v=int.from_bytes(payload,'little')
    if len(payload)!=size or v>=count:
        raise ValueError('bad rank')
    pos=280
    sep=[281]
    for j in range(26,0,-1):
        while math.comb(pos,j)>v: pos-=1
        sep.append(pos)
        v-=math.comb(pos,j)
        pos-=1
    sep.append(-1)
    return bytes(reversed([a-b-1 for a,b in zip(sep,sep[1:])]))

if __name__=='__main__':
    trace=subprocess.check_output(['lean','--run','Trace.lean'],text=True,
        env={**os.environ,'LEAN_PATH':str(Path.cwd())}).splitlines()
    assert len(trace)==1000
    w=[(i*17+i//7)%27 for i in range(255)]
    b=pack(w)
    initial=sum(v>0 for v in b)
    support=initial
    def scores(b):
        return [sum(n*change(j,x,y,0)[0] for j,n in enumerate(b)) for x,y in [(0,0),(1,0),(0,1),(1,1)]]
    print("initial scores",scores(b))
    for i,line in enumerate(trace):
        x,y=i%2,i//2%2
        t=510*(x*y if i//100%2==0 else x^y)
        p=sum(change(j,x,y,0)[0] for j in w)
        w=[change(j,x,y,(t>p)-(t<p))[1] for j in w]
        b=run(unrank(rank(b)),x,y,t)
        assert b==pack(w)==bytes(json.loads(line))==unrank(rank(b))
        now=sum(v>0 for v in b)
        assert now<=support
        support=now
        if i%100==99:
            print(i+1,"AND" if i//100%2==0 else "XOR",support,scores(b))
    for j in range(27):
        b1=pack([j]*255)
        assert unrank(rank(b1))==b1
    try: pack([0]*256)
    except ValueError: pass
    else: raise AssertionError('overflow')
    print('1000 exact checkpoints, 27 single-bin roundtrips, overflow rejected')
    print('bytes: 5-bit array', (255*5+7)//8,'histogram',len(b),'rank',size)
    print('occupied states first / last:',initial,sum(v>0 for v in b))
