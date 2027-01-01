"""Refutación independiente de theory/lean/CPRN/Online.lean (ruido acotado, r y n desconocidos).

Enumera TODOS los mundos pequeños. No importa nada de architecture/ ni de Lean.
"""
from itertools import combinations, product


def run(b, L, tasks):
    """Referencia mínima: tasks = [(ask, [(i, obs), ...]), ...]."""
    known, rows, labels, mistakes = [], [], 0, 0
    for ask, uses in tasks:
        g = {i: ask[i] for i in known}
        labels += len(known)
        for i, o in uses:
            if i not in known and abs(o - b[i]) > L:
                known.append(i)
                g[i] = o
                mistakes += 1
        rows.append([g[i] for i in known])
    return known, rows, labels, mistakes


def read(b, known, row, i):
    return dict(zip(known, row)).get(i, b[i])


def worlds(n, L, values):
    """Todas las verdades con todos los ruidos enteros en [-L, L], una observación por entrada."""
    for f in product(values, repeat=n):
        for noise in product(range(-L, L + 1), repeat=n):
            yield f, [v + e for v, e in zip(f, noise)]


def main():
    n, b, cases, loose = 2, (0, 0), 0, 0
    for L, values in ((0, (0, 1)), (1, (0, 1, 3)), (1, (0, 2, 3))):
        ws = list(worlds(n, L, values))
        for (f1, y1), (f2, y2) in product(ws, repeat=2):
            S = [i for i in range(n) if f1[i] or f2[i]]
            for order in ((0, 1), (1, 0), (1,)):
                # la consulta usa ruido de signo contrario al de la observación
                tasks = [([2 * f[i] - y[i] for i in range(n)], [(i, y[i]) for i in order])
                         for f, y in ((f1, y1), (f2, y2))]
                known, rows, labels, mistakes = run(b, L, tasks)
                assert mistakes == len(known) <= len(S) and set(known) <= set(S)
                assert labels <= 2 * len(S)
                for f, row in zip((f1, f2), rows):
                    for i in order:
                        err = abs(read(b, known, row, i) - f[i])
                        assert err <= 2 * L
                        if abs(f[i] - b[i]) > 2 * L or f[i] == b[i]:
                            assert err <= L
                        loose += err > L
                cases += 1
    assert loose > 0  # sin margen, el factor 2L sí se alcanza: la cota no es holgura del papel

    # Cota inferior: todo predictor determinista de historial -> respuesta puede ser forzado a |S| fallos.
    forced = 0
    histories = [h for k in range(3) for h in product((0, 1), repeat=k)]
    for table in product((0, 1), repeat=len(histories)):
        rule, h = dict(zip(histories, table)), ()
        for _ in range(3):
            h += (1 - rule[h],)
        forced += 1
    # Control negativo: observación fuera de la cota de ruido -> se guarda una posición falsa.
    known, *_ = run((0,), 1, [([0], [(0, 2)])])
    assert known == [0]
    print(f"online: {cases} mundos; errores entre L y 2L: {loose}; predictores forzados: {forced}; control negativo: correcto")


if __name__ == "__main__":
    main()
