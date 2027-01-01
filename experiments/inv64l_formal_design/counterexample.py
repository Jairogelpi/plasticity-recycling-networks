"""Exact finite counterexample to identifying representational transfer from sparse labels.
Exploratory logical control only; no architecture superiority claim.
"""
from itertools import product

def dot(a, x):
    return sum(v*w for v,w in zip(a,x)) % 2

def main():
    xs = list(product((0,1), repeat=4))
    # Library contains two functions; use their observed outputs to choose queries.
    base = ((1,1,0,0), (0,1,1,0))
    tasks = [tuple((a*base[0][i]+b*base[1][i])%2 for i in range(4))
             for a,b in product((0,1),repeat=2)]
    signature = lambda t, qs: tuple(dot(t,x) for x in qs)
    qs = next((x,y) for x in xs for y in xs
              if len({signature(t,(x,y)) for t in tasks}) == 4)
    aliases = {t:[u for u in xs if signature(u,qs)==signature(t,qs)]
               for t in tasks}
    assert all(len(a)==4 for a in aliases.values())
    assert all(sum(u in tasks for u in a)==1 for a in aliases.values())
    unit = [tuple(int(i==j) for i in range(4)) for j in range(4)]
    assert len({signature(t,unit) for t in xs})==16
    assert len({signature(t,xs) for t in xs})==16
    print("queries:", qs)
    print("in-family unique: 4/4; queries: 2 vs 4")
    print("out-of-family aliases per in-family target: 3")
    print("exact full-domain audit distinguishes 16/16 targets")

if __name__ == "__main__":
    main()
