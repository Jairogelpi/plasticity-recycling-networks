"""Refutación independiente de theory/lean/CPRN/Lifetime.lean por enumeración exacta.

No usa Lean: calcula por programación dinámica el MEJOR aprendiz adaptativo sin errores
(cualquier árbol de decisión con la misma memoria) y lo compara con la política de la biblioteca.
"""
from functools import lru_cache
from itertools import combinations, product


def family(n, r, known, q):
    """Tareas compatibles con el historial: soporte en algún S que contiene known, |S| <= r."""
    return frozenset(
        f for f in product(range(q), repeat=n)
        if len(set(known) | {i for i, v in enumerate(f) if v}) <= r)


@lru_cache(None)
def optimum(tasks):
    """Peor caso mínimo de etiquetas entre todos los árboles adaptativos exactos."""
    if len(tasks) <= 1:
        return 0
    best = None
    for i in range(len(next(iter(tasks)))):
        parts = {}
        for f in tasks:
            parts.setdefault(f[i], set()).add(f)
        if len(parts) > 1:
            cost = 1 + max(optimum(frozenset(p)) for p in parts.values())
            best = cost if best is None else min(best, cost)
    return best


def policy(n, r, known):
    return r if len(known) == r else n


def lifetime(n, r, tasks):
    known, cost, rows = [], 0, []
    for f in tasks:
        full = len(known) == r
        cost += r if full else n
        if not full:
            known += [i for i in range(n) if f[i] and i not in known]
        rows.append([f[i] for i in known])
    decoded = [tuple(dict(zip(known, row)).get(i, 0) for i in range(n)) for row in rows]
    return decoded, cost, len(known) + sum(map(len, rows))


def main():
    cases = 0
    for q, top in ((2, 4), (3, 3)):
        for n in range(1, top + 1):
            for r in range(n + 1):
                for k in range(r + 1):
                    for known in combinations(range(n), k):
                        got, want = policy(n, r, known), optimum(family(n, r, known, q))
                        assert got == want, (q, n, r, known, got, want)
                        cases += 1
    runs = 0
    for n in range(1, 5):
        for r in range(n + 1):
            for S in combinations(range(n), r):
                tasks = [f for f in product(range(2), repeat=n) if all(i in S for i in range(n) if f[i])]
                for seq in product(tasks, repeat=3 if len(tasks) <= 8 else 2):
                    out, cost, cells = lifetime(n, r, seq)
                    assert out == list(seq) and cells <= r + len(seq) * r and cost <= len(seq) * n
                    runs += 1
    # Control negativo: si la promesa |S| <= r es falsa, la biblioteca falla en silencio.
    out, _, _ = lifetime(3, 1, [(1, 0, 0), (0, 1, 0)])
    assert out[1] != (0, 1, 0)
    print(f"optimalidad: {cases} historiales; secuencias exactas: {runs}; control negativo: falla como debe")


if __name__ == "__main__":
    main()
