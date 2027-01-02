"""Exploratory finite control: full truth tables. No held-out examples."""
from check import pack,change,rank,unrank
phi=[[change(j,x,y,0)[0]-1 for x,y in [(0,0),(1,0),(0,1),(1,1)]] for j in range(27)]
def score(b):
    return [sum(n*v for n,v in zip(b,col)) for col in zip(*phi)]
def best(b,target):
    s=score(b)
    def loss(a): return sum(max(0,10-t*x)**2 for t,x in zip(target,a))
    l=loss(s)
    if not l: return (0,0,0)
    return min((loss([v+p-q for v,p,q in zip(s,phi[j],phi[i])]),i,j)
        for i,n in enumerate(b) if n for j in range(27))
def test():
    w=[13]*255
    b=pack(w)
    for episode in range(10):
        target=[-1,-1,-1,1] if episode%2==0 else [-1,1,1,-1]
        steps=0
        for k in range(256):
            if all(a*t>=10 for a,t in zip(score(b),target)): break
            loss,i,j=best(b,target)
            steps+=1
            w.remove(i)
            w.insert(0,j)
            c=bytearray(b)
            c[i]-=1
            c[j]+=1
            b=unrank(rank(c))
            assert b==pack(w)
        m=min(a*t for a,t in zip(score(b),target))
        print(episode,steps,score(b),sum(n>0 for n in b),"min margin",m)
        assert m>0
if __name__=='__main__': test()
