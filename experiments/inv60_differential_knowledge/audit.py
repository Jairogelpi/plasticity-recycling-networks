"""Independent audit of saved scores, no training or model selection on test."""
import json
from pathlib import Path
from statistics import mean
from math import isfinite

doc = json.loads(Path('research/INV-60/results.json').read_text())
print(doc['versions'])
rows = doc['rows']
families = ('net', 'xgb', 'direct')
panel = ('concrete', 'airfoil', 'yacht', 'heat', 'cool', 'red', 'white', 'compose')
assert len(rows) == 80
for r in rows:
    assert r['selector'] == max(families, key=lambda k: max(r[k]['validation']))
    assert isfinite(r['zero'])
    for k in families:
        vals = r[k]['validation']
        assert len(vals) == 6 and all(map(isfinite, vals)) and isfinite(r[k]['test'])
        options = {'net': [[h,n] for h in (4,8,16) for n in (400,1200)],
                   'xgb': [[d,n] for d in (2,4,8) for n in (150,500)],
                   'direct': [[f,l] for f in ('hinge','cross') for l in (.1,10)] + [['spectral',1],['spectral',3]]}
        assert r[k]['config'] == options[k][vals.index(max(vals))]
print('target | net | xgb | direct | selector | delta XGB [min,max] wins | delta direct [min,max] wins | zero mean/max')
h1 = h2 = 0
for name in panel:
    group = [r for r in rows if r['name'] == name]
    assert sorted(r['seed'] for r in group) == list(range(600,610))
    scores = [mean(r[k]['test'] for r in group) for k in families]
    scores.append(mean(r[r['selector']]['test'] for r in group))
    fields = [name] + [f'{s:.4f}' for s in scores]
    passes = []
    for k in families[1:]:
        diff = [r['net']['test']-r[k]['test'] for r in group]
        wins = sum(d > 0 for d in diff)
        fields.append(f'{mean(diff):+.4f} [{min(diff):+.4f},{max(diff):+.4f}] {wins}')
        passes.append(mean(diff) >= .02 and wins >= 8)
    zero = [r['zero'] for r in group]
    print(' | '.join(fields + [f'{mean(zero):.4f}/{max(zero):.4f}']))
    assert mean(zero) < .05
    if name in panel[:3]:
        h1 += passes[0]
        h2 += all(passes)
    if name == 'compose':
        assert scores[0]-scores[1] >= .1
print('H1, H2', h1, h2)
for k in families:
    print(k, [sum(r[k]['cpu'][i] for r in rows) for i in range(3)],
          [mean(r[k]['bytes'] for r in rows) if k != 'direct' else None],
          sum(r['selector']==k for r in rows if r['name'] != 'compose'))
