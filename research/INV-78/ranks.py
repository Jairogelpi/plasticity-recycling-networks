"""Exploratory codecs for 64 votes from the same deterministic bank of 512."""
from math import comb, factorial
from collections import Counter
from itertools import accumulate

def width(n):
    return ((n-1).bit_length()+7)//8

def rank(items):
    return sum(comb(x,i) for i,x in enumerate(items,1))

def unrank(n,k,r):
    if not 0<=r<comb(n,k): raise ValueError('bad subset')
    rev=[]
    for j in range(k,0,-1):
        lo,hi=j-1,n
        while hi-lo>1:
            mid=(lo+hi)//2
            if comb(mid,j)<=r: lo=mid
            else: hi=mid
        rev.append(lo)
        r-=comb(lo,j)
        n=lo
    return rev[::-1]

def ways(freq):
    v=factorial(sum(freq.values()))
    for count in freq.values(): v//=factorial(count)
    return v

def permutation(seq):
    freq=Counter(seq)
    v=ways(freq)
    r=0
    for remaining,x in zip(range(len(seq),0,-1),seq):
        r+=v*sum(q for y,q in freq.items() if y<x)//remaining
        v=v*freq[x]//remaining
        freq[x]-=1
    return r

def restore(seq,r):
    freq=Counter(seq)
    v=ways(freq)
    if not 0<=r<v: raise ValueError('bad order')
    result=[]
    for remaining in range(len(seq),0,-1):
        for x in sorted(freq):
            block=v*freq[x]//remaining
            if r<block:
                result.append(x)
                v=block
                freq[x]-=1
                break
            r-=block
    return result

def encode(seq,mode):
    a=list(map(int,seq))
    if len(a)!=64 or min(a)<0 or max(a)>=512: raise ValueError('indices')
    if mode=='fixed':
        return rank([x+i for i,x in enumerate(sorted(a))]).to_bytes(36,'little')
    if mode not in ('types','resume'): raise ValueError('mode')
    freq=Counter(a)
    k=len(freq)
    ids=sorted(freq)
    sep=[x-1 for x in list(accumulate(freq[i] for i in ids))[:-1]]
    n=comb(63,k-1)
    r=rank(ids)*n+rank(sep)
    buf=bytes([k])+r.to_bytes(width(comb(512,k)*n),'little')
    if mode=='resume':
        buf+=permutation(a).to_bytes(width(ways(freq)),'little')
    return buf

def decode(buf,mode):
    num=lambda b:int.from_bytes(b,'little')
    if mode=='fixed':
        if len(buf)!=36: raise ValueError('length')
        return [v-i for i,v in enumerate(unrank(575,64,num(buf)))]
    if not buf or not 1<=buf[0]<=64: raise ValueError('types')
    k=buf[0]
    n=comb(63,k-1)
    p=1+width(comb(512,k)*n)
    a,b=divmod(num(buf[1:p]),n)
    ids=unrank(512,k,a)
    edges=[0]+[1+x for x in unrank(63,k-1,b)]+[64]
    seq=[x for i,x in enumerate(ids) for _ in range(edges[i+1]-edges[i])]
    if mode=='types' and len(buf)==p: return seq
    if mode=='resume' and len(buf)==p+width(ways(Counter(seq))):
        return restore(seq,num(buf[p:]))
    raise ValueError('length or mode')
