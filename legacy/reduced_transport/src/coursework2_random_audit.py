"""Independently check matched random-init ablation outputs."""
from pathlib import Path
import hashlib,json,pickle
import numpy as np
from standalone_transport import VOLUMES

base=Path('coursework2'); directory=base/'random_initialization'
records=json.loads((directory/'metrics.json').read_text())
protocol=json.loads((directory/'protocol.json').read_text())
assert len(records['cases'])==6
assert all(hashlib.sha256((base/path).read_bytes()).hexdigest()==expected
           for path,expected in protocol['fixed_input_hashes'].items())
weights=VOLUMES/VOLUMES.sum()
maximum=0.
for row in records['cases']:
    if not row['complete']:
        continue
    name,power=row['group'],row['power_MW']
    with np.load(directory/f'{name}_{power}MW.npz') as data, np.load(base/f'teacher_{power}MW.npz') as reference:
        trajectory=data['profiles']; truth=reference['profiles'][::8]
        assert np.array_equal(data['t_s'],np.arange(0,81,2))
        assert np.array_equal(trajectory[0],truth[0])
        assert np.array_equal(data['reference'],truth)
    assert trajectory.shape==(41,25,3) and np.all(np.isfinite(trajectory)&(trajectory>0))
    recompute=np.sqrt(((trajectory[1:]-truth[1:])**2*weights[None,:,None]).sum(axis=1).mean(axis=0))
    maximum=max(maximum,float(np.max(np.abs(recompute-row['rmse']))))
assert maximum<1e-12
histories={g:json.loads((directory/f'{g}_history.json').read_text()) for g in ('C_random','S_random')}
assert histories['C_random']['validation'][0]==histories['S_random']['validation'][0]
for h in histories.values():
    assert h['updates']==120 and h['samples']==117
    assert h['best_update']==min(h['validation'],key=lambda x:x[1])[0]
old=json.loads((base/'validated/metrics.json').read_text())['mean_rmse']
new=records['mean_rmse']
relative=lambda x,y:[100*(1-a/b) for a,b in zip(x,y)]
comparisons={}
if all(new.values()):
    comparisons={'C_random_vs_S_random':relative(new['C_random'],new['S_random']),
                 'C_random_vs_C_from_B':relative(new['C_random'],old['C'])}
result=dict(passed=True,trajectory_runs=len(records['cases']),recompute_max_absolute_difference=maximum,
    initial_sha256=hashlib.sha256((directory/'random_initial.pkl').read_bytes()).hexdigest(),
    means=new,comparisons_pct_reduction=comparisons,validation=histories)
(directory/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False))
print(json.dumps(result,indent=2,allow_nan=False))
