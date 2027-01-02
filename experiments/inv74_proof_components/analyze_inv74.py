"""Criterios preregistrados de INV-74. Uso: python analyze_inv74.py RESULTADOS"""
import json, sys
from pathlib import Path
out = {}
for f in sorted(Path(sys.argv[1]).glob('*.json')):
    if f.name == 'summary.json': continue
    J = json.loads(f.read_text()); R = J['runs']; N = [r for r in R if not r['trivial']]; Q = [r for r in N if r['proved']]; s = lambda k, X=Q: sum(r[k] for r in X)
    miss, C = 0.0, s('C')  # solo días con demostración propia: favorece a la hipótesis
    out[J['family']] = dict(tests=J['tests'], optimal=len(R), trivial=len(R) - len(N), nontrivial=len(N), proved=len(Q), pool=J['pool'], covers=[J['covers_ok'], J['covers']], controls=[J['rejected'], J['controls']],
        unsound=sum(r.get('unsound', 0) for r in R), leaves=s('leaves'), closed_oracle=s('closed') / max(1, s('leaves')), closed_simple=s('closed_simple') / max(1, s('leaves')), complete_days=sum(r['closed'] == r['leaves'] for r in Q),
        speed_oracle=C / (miss + s('verify') + s('lp_open')), speed_oracle_lp10=C / (miss + s('verify') + s('lp_open') / 10), speed_simple=C / (miss + s('verify') + s('lp_open_simple')), speed_structure_only=C / (miss + s('verify') + s('lp_all')), speed_perfect_proof=C / (miss + s('verify')))
F = list(out.values())
H = dict(K1_margen=sum(x['speed_oracle'] >= 10 for x in F) >= 2, K2_hueco_red=sum(x['closed_oracle'] - x['closed_simple'] >= .10 for x in F) >= 2,
    valido=len(F) == 3 and all(x['unsound'] == 0 and x['covers'][0] == x['covers'][1] and x['controls'][1] > 0 and x['controls'][0] == x['controls'][1] for x in F))
H['entrenar_red'] = all(H.values())
s = json.dumps(dict(criterios=H, familias=out), indent=1, ensure_ascii=False); (Path(sys.argv[1]) / 'summary.json').write_text(s, encoding='utf-8'); print(s)
