"""Exact example: equal first and second moments need not identify extremes."""
from itertools import product,combinations_with_replacement
from fractions import Fraction as Q


def moments(parity):
    paths=[v for v in product((0,1), repeat=4) if sum(v)%2==parity]
    def features(v):
        return (*v,*(v[i]*v[j] for i,j in combinations_with_replacement(range(4),2)),
                max(v),max(v)-min(v),max(abs(x-y) for x,y in zip(v,v[1:])))
    return tuple(Q(sum(c),len(c)) for c in zip(*(features(v) for v in paths)))


even,odd=moments(0),moments(1)
assert even[:14]==odd[:14]
assert even[14:]==(Q(7,8),Q(3,4),Q(3,4))
assert odd[14:]==(1,1,1)
print(even,odd)
