"""Comprobación corregida de una partición. INV-73 no exigía que las hojas estuvieran en el dominio."""
import math


def check_cover(l, u, lo, hi, Y):
    """Hojas enteras, no vacías, dentro de [l, u], disjuntas y con el mismo volumen que el dominio. Duales finitos y >= 0."""
    boxes = [([int(v) for v in a], [int(v) for v in b]) for a, b in zip(lo, hi)]
    if not boxes or len(lo) != len(hi) or len(Y) != len(boxes): return False
    if any(float(v) != int(v) for a in (lo, hi) for r in a for v in r): return False
    if not all(math.isfinite(v) and v >= 0 for r in Y for v in r): return False
    l, u = [int(v) for v in l], [int(v) for v in u]
    if any(len(a) != len(l) or len(b) != len(l) or not all(p <= q <= r <= s for p, q, r, s in zip(l, a, b, u)) for a, b in boxes): return False
    size = lambda a, b: math.prod(q - p + 1 for p, q in zip(a, b))
    if sum(size(a, b) for a, b in boxes) != size(l, u): return False
    return all(any(b[k] < c[k] or d[k] < a[k] for k in range(len(l))) for i, (a, b) in enumerate(boxes) for c, d in boxes[:i])
