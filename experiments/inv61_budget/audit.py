"""Audit saved binaries. With --replay recompute R² from the source tables."""
import json, sys, math
from pathlib import Path
from statistics import mean
from collections import Counter

root = Path('research/INV-61')
rows = json.loads((root / 'results.json').read_text())
arms = ('H', 'N', 'T', 'D', 'TD', 'zero')
names = ['estate','mpg','hardware','concrete','airfoil','yacht','heat','cool','red','white']
assert len(rows) == 60
if '--replay' in sys.argv:
    from run import panel, split, query, r2
    data = panel()
scores, fresh = {}, {}
for a in arms:
    rr = sorted([r for r in rows if r['arm']==a], key=lambda r:r['seed'])
    assert [r['seed'] for r in rr] == list(range(700,710))
    for r in rr:
        blob = (root / 'models' / f"{r['seed']}-{a}.bin").read_bytes()
        assert len(blob) == r['bytes'] == 4 + sum(t['route']+t['bytes'] for t in r['tasks'].values())
        assert len(blob) <= 4096 and set(r['tasks']) == set(names)
        for k,t in r['tasks'].items():
            assert t['family'] in {'H':'NTD','zero':'N'}.get(a,a) and math.isfinite(t['test'])
            if '--replay' in sys.argv:
                x,y = split(data[k],r['seed'])[-1]
                assert abs(r2(query(blob,k,x),y)-t['test']) < 1e-8
    def score(r, keys):
        return mean(max(-1.,r['tasks'][k]['test']) for k in keys)
    scores[a] = [score(r,names) for r in rr]
    fresh[a] = [score(r,names[:3]) for r in rr]
    cpu = [sum(r['cpu']) for r in rr]
    print(a,*(round(v,5) for v in (mean(scores[a]),mean(fresh[a]),mean(sum(t['test']>=.75 for t in r['tasks'].values()) for r in rr),mean(r['bytes'] for r in rr),mean(cpu),max(cpu))),Counter(t['family'] for r in rr for t in r['tasks'].values()))
print('max zero mean',max(mean(r['tasks'][k]['test'] for r in rows if r['arm']=='zero') for k in names))
for a in arms[1:-1]:
    print('H vs',a,round(mean(scores['H'])-mean(scores[a]),5),sum(x>y for x,y in zip(scores['H'],scores[a])))
print('fresh vs TD',mean(fresh['H'])-mean(fresh['TD']))
for k in names:
    print(k, *(round(mean(max(-1.,r['tasks'][k]['test']) for r in rows if r['arm']==a),4) for a in arms))
print('CPU compliance',all(sum(r['cpu'])<=30 for r in rows))
