"""Check active 17 MW calls after the new fallback budget was commissioned."""
from pathlib import Path
import os,json,hashlib,sys
D=Path(os.environ['D']);F=D.parent/'qlk_gridfinal17';r=F/'results/full17'
def obj(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert not sys.flags.optimize
v=[obj(p)for p in r.glob('check_*.json')]
accepted={a['trial']for a in v if a['t']>77.125}
assert max(a['t']for a in v)==80 and all(a['passed']for a in v)
steps={a['qlk_end']:a for a in map(json.loads,(r/'step_data.jsonl').open())if a['trial']in accepted}
events={a['i']:a for a in map(json.loads,(r/'radial_work.jsonl').open())if a.get('i')in steps}
assert len(steps)==len(events)==sum(a['base']+a['half']for a in v if a['trial']in accepted)
hi=[]
for i,q in events.items():
    assert q['reason']=='fresh_official_cli' and q['executable']=='9445622b94407c349d32bd93c86b7240657127684b121b97dff94c19d274f727'
    assert q['budget'] in (20_000_000,160_000_000)
    if q['budget']==160_000_000:
        assert q['independent320M']==q['outputs']and len(q['outputs'])==64
        hi.append(dict(call=i,when=steps[i]['t'],history=steps[i]['branch'],outputs=q['outputs'],check=q['independent320M'],source=sha(r/f'call{i:05d}.npz')))
data=dict(sections=len(accepted),ended=len(steps),high=hi,ledger=sha(r/'radial_work.jsonl'),program=sha(Path(__file__)))
f=F/'evidence/cubature14208/extended_checks.json'
if not f.exists():
    with f.open('x') as g:json.dump(data,g,indent=2,sort_keys=True)
assert obj(f)==data
print('EXTENDED_BUDGETS',len(accepted),len(steps),len(hi),[a['call']for a in hi],sha(f))
