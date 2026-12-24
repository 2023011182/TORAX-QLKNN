"""Recompute final matched continuation metrics and check the validation gate."""
from pathlib import Path
import hashlib,json
import numpy as np
from standalone_transport import VOLUMES

base=Path('coursework2'); out=base/'random_continued'
protocol=json.loads((out/'protocol.json').read_text())
summary=json.loads((out/'training_summary.json').read_text())
assert summary['stabilized'] and summary['updates_per_arm']%120==0
assert max(summary['replay_absolute_differences'].values())<=1e-10
weights=VOLUMES/VOLUMES.sum()
metrics=json.loads((out/'metrics.json').read_text())
assert len(metrics['cases'])==6
maximum=0.
for row in metrics['cases']:
    if not row['complete']:
        continue
    p=row['power_MW']; g=row['group']
    with np.load(out/f'{g}_{p}MW.npz') as saved, np.load(base/f'teacher_{p}MW.npz') as teacher:
        actual=saved['profiles']; truth=teacher['profiles'][::8]
        assert actual.shape==(41,25,3) and np.all(np.isfinite(actual)&(actual>0))
        assert np.array_equal(saved['reference'],truth) and np.array_equal(saved['t_s'],np.arange(0,81,2))
        assert np.array_equal(actual[0],truth[0])
    independent=np.sqrt((((actual[1:]-truth[1:])**2)*weights[None,:,None]).sum(axis=1).mean(axis=0))
    maximum=max(maximum,float(np.max(np.abs(independent-row['rmse']))))
assert maximum<1e-12
for name,data in summary['histories'].items():
    assert hashlib.sha256((base/'random_initialization'/f'{name}.pkl').read_bytes()).hexdigest()==protocol['checkpoints'][name]
    h=dict(data['validation']); at=summary['updates_per_arm']
    for last in (at-120,at):
        vals=[h[i] for i in range(last-120,last+1,20)]
        assert (max(vals)-min(vals))/min(vals)<=.01
    assert data['best_update']==min(h,key=h.get)
older=json.loads((base/'validated/metrics.json').read_text())['mean_rmse']
new=metrics['mean_rmse']
def relative(a,b):return None if a is None or b is None else [100*(1-x/y) for x,y in zip(a,b)]
result=dict(pass_audit=True,updates_per_arm=summary['updates_per_arm'],
    trajectory_success_count=sum(r['complete'] for r in metrics['cases']),
    max_absolute_rmse_recompute_error=maximum,mean_rmse=new,
    plateau=summary['plateau'], B_initialized_means={'C':older['C'],'S':older['single']},
    C_vs_S_random_pct_decrease=relative(new['C_random'],new['S_random']),
    C_vs_S_B_init_pct_decrease=relative(older['C'],older['single']),
    C_random_vs_C_B_init_pct_decrease=relative(new['C_random'],older['C']),
    best_updates={g:h['best_update'] for g,h in summary['histories'].items()})
(out/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False))
print(json.dumps(result,indent=2,allow_nan=False))
