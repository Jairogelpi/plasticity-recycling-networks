"""Post-run counterexample with exact moments, independent of all learned models."""
from fractions import Fraction as Q


def moments(paths):
    def features(p):
        return (*p, Q(sum(p),4), max(p), max(p)-min(p), max(abs(u-v) for u,v in zip(p,p[1:])))
    return tuple(Q(sum(c),len(c)) for c in zip(*(features(p) for p in paths)))


flat=moments([(1,1,1,1)])
alternating=moments([(0,2,0,2),(2,0,2,0)])
assert flat[:5]==alternating[:5]==(1,1,1,1,1)
assert flat[5:]==(1,0,0) and alternating[5:]==(2,2,2)
print('Equal point forecasts, different expected peak, range and ramp')
