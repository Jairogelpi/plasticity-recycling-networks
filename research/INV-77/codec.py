"""Counts by occupied type. External schema: d inputs, n units, ternary weights plus bias."""
from collections import Counter

class Codec:
    def __init__(self,d,n):
        if d<0 or n<1: raise ValueError('schema')
        self.d,self.n=d,n
        self.limit=3**(d+1)
        self.bits=(self.limit-1).bit_length()
        self.k=(d+4)//4
        self.m=(n.bit_length()+7)//8
        self.raw=(n*self.bits+7)//8
    def validate(self,b):
        if sum(b.values())!=self.n or any(not 0<=i<self.limit or c<1 for i,c in b.items()):
            raise ValueError('invalid histogram')
    def sizes(self,b):
        return (len(b)*(self.k+self.m),self.raw,self.limit*self.m,(len(b)*(self.bits+self.n.bit_length())+7)//8)
    def save(self,b):
        self.validate(b)
        lengths=self.sizes(b)
        mode=lengths.index(min(lengths))
        count=lambda n:n.to_bytes(self.m,'little')
        if mode==0:
            data=b''.join(i.to_bytes(self.k,'little')+count(n) for i,n in sorted(b.items()))
        elif mode==1:
            # Arbitrary order is immaterial to allowed policies.
            v=0
            for i,n in b.items():
                for _ in range(n): v=(v<<self.bits)|i
            data=v.to_bytes(self.raw,'little')
        elif mode==3:
            width=self.bits+self.n.bit_length()
            v=0
            for i,n in sorted(b.items()):
                v=(v<<width)|(i<<self.n.bit_length())|n
            data=v.to_bytes(lengths[3],'little')
        else:
            data=b''.join(count(b.get(i,0)) for i in range(self.limit))
        assert len(data)==min(lengths)
        return bytes([mode])+data
    def load(self,buf):
        if not buf: raise ValueError('empty')
        mode,data=buf[0],buf[1:]
        num=lambda z:int.from_bytes(z,'little')
        b=Counter()
        if mode==0:
            a=self.k+self.m
            if len(data)%a or len(data)>self.n*a: raise ValueError('length')
            for pos in range(0,len(data),a):
                i=num(data[pos:pos+self.k])
                if i in b: raise ValueError('duplicate')
                b[i]=num(data[pos+self.k:pos+a])
        elif mode==1 and len(data)==self.raw:
            v=num(data)
            for _ in range(self.n):
                b[v% (1<<self.bits)]+=1
                v>>=self.bits
            if v: raise ValueError('padding')
        elif mode==2 and len(data)==self.limit*self.m:
            for p in range(0,len(data),self.m):
                n=num(data[p:p+self.m])
                if n: b[p//self.m]=n
        elif mode==3:
            q=self.n.bit_length()
            width=self.bits+q
            if len(data)>(self.n*width+7)//8: raise ValueError('length')
            v=num(data)
            while v:
                n=v% (1<<q)
                i=(v>>q)% (1<<self.bits)
                if i in b: raise ValueError('duplicate')
                b[i]=n
                v>>=width
            if len(data)!=(len(b)*width+7)//8: raise ValueError('padding')
        else: raise ValueError('mode or length')
        self.validate(b)
        return b

def move(b,i,j):
    if b.get(i,0) and i!=j:
        b[i]-=1
        if not b[i]: del b[i]
        b[j]+=1

def regroup(b,g):
    out=Counter()
    for i,n in b.items(): out[g(i)]+=n
    return out

def train(b,d,t):
    p=3**(t%(d+1))
    u=3**(d+1)
    s=sum(n*((i//p)%3) for i,n in b.items())
    op=t%5
    if op==0: move(b,0,(s+t+1)%u)
    if op==1: move(b,(t+1)%u,0)
    if op==2: b=regroup(b,lambda i:i-(i//p%3)*p)
    if op==3: b=regroup(b,lambda i:(i+s*p)%u)
    if op==4: b=regroup(b,lambda i:i if i%2==0 else 0)
    return b
