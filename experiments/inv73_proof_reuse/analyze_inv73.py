"""Criterios preregistrados de INV-73. Uso: python analyze_inv73.py RESULTADOS"""
import json, sys
from pathlib import Path
import numpy as np
K = 5
out = {}
for f in sorted(Path(sys.argv[1]).glob('*.json')):
    if f.name == 'summary.json': continue
    J = json.loads(f.read_text()); R = J['runs']; n = J['tests']; C = np.array([r['C'] for r in R])
    hit = np.array([any(r['cover']) for r in R]); near = np.array([any(r['cover'][j] for j in r['order'][:K]) for r in R])
    v = np.array([r.get('verify', np.nan) for r in R]); ok = ~np.isnan(v)
    def part(w): # fallo del procedimiento = coste completo propio
        P = [r for r in R if r['proved']]; return float(1 - sum((r['partial'][w] if r['partial'][w] is not None else max(r['lps'], 4000)) for r in P) / sum(r['lps'] for r in P))
    out[J['family']] = dict(tests=n, optimal=len(R), proved=int(sum(r['proved'] for r in R)), lib_proved=J['lib_proved'], covers_ok=J['covers_ok'], controls=J['controls'], cert_kB=J['cert_bytes'] / 1e3,
        unsound=sum(r['unsound'] for r in R), self_ok=int(sum(r.get('self', False) for r in R)),
        hit_stored=float(sum(any(r['stored']) for r in R) / n), hit_oracle=float(hit.sum() / n), hit_near5=float(near.sum() / n), same_solution=float(sum(any(r['same_x']) for r in R) / n),
        hit_by_library={m: float(sum(any(r['cover'][-m:]) for r in R) / n) for m in (25, 50, 100, 200)},
        gap_median=float(np.median([r['gap'] for r in R])), leaves_median=float(np.median([r['leaves'] for r in R if r['proved']])),
        solve_median_s=float(np.median(C)), verify_median_s=float(np.nanmedian(v)), solve_over_verify=float(np.median(C[ok] / v[ok])),
        oracle_speedup=float(C.sum() / np.where(hit & ok, np.nan_to_num(v), C).sum()), warm_speedup=float(C.sum() / sum(r['warm'] for r in R)), given_solution_speedup=float(C.sum() / sum(r['given'] for r in R)),
        partial_saving_oracle=part('oracle'), partial_saving_near=part('near'))
F = list(out.values())
H = dict(H1_seleccion=sum(x['hit_oracle'] >= .90 for x in F) >= 2, H2_generacion=all(x['solve_over_verify'] >= 10 for x in F), H3_hueco_red=sum(x['hit_oracle'] - x['hit_near5'] >= .10 for x in F) >= 2, H4_parcial=sum(x['partial_saving_oracle'] >= .90 for x in F) >= 2)
valid = len(F) == 3 and all(x['unsound'] == 0 and x['covers_ok'] and x['self_ok'] == x['proved'] and x['controls']['n'] > 0 and x['controls']['rejected'] == x['controls']['n'] for x in F)
H['valido'] = valid; H['entrenar_red'] = bool(valid and (H['H1_seleccion'] or H['H4_parcial']) and H['H2_generacion'] and H['H3_hueco_red'])
s = json.dumps(dict(criterios=H, familias=out), indent=1, ensure_ascii=False); (Path(sys.argv[1]) / 'summary.json').write_text(s, encoding='utf-8'); print(s)
