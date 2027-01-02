"""Repasa con el verificador corregido las demostraciones propias de los días de prueba de INV-73.
Uso: python recheck_inv73.py DATOS SALIDA.json"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from run_inv74 import FAMILIES, corrected, task_solve

if __name__ == '__main__':
    out = {}
    for name, make in FAMILIES.items():
        P = make(Path(sys.argv[1]))
        with ProcessPoolExecutor(5) as ex:
            S = list(ex.map(task_solve, [(P, b) for b in P.B[200:260]])); V = [v for v in ex.map(corrected, [(P, s) for s in S]) if v]
        out[name] = dict(covers=len(V), ok=sum(bool(o) for o, _ in V), controls=sum(len(r) for _, r in V), rejected=sum(bool(x) for _, r in V for x in r))
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1)); print(out)
