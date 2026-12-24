"""Recompute held-out metrics from saved arrays and verify training artifacts."""
import hashlib
import json
import pickle
from pathlib import Path
import numpy as np
from standalone_transport import VOLUMES

ROOT=Path(__file__).resolve().parents[1]/'coursework2'/'validated'
metrics=json.loads((ROOT/'metrics.json').read_text())
teacher_audits=json.loads((ROOT.parent/'teacher_audits.json').read_text())
weights=VOLUMES/VOLUMES.sum()
assert len(teacher_audits)==7 and all(x['verified'] for x in teacher_audits.values())
assert {(r['group'],r['power_MW']) for r in metrics['cases']} == {(g,p) for g in ('A','B','C','single','analytic_discrete') for p in (17,21,23)}
hashes={}
maximum=0.
for row in metrics['cases']:
    name,power=row['group'],row['power_MW']
    path=ROOT/f'{name}_{power}MW.npz'
    hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path) as data, np.load(ROOT.parent/f'teacher_{power}MW.npz') as teacher:
        predicted,reference=data['profiles'],teacher['profiles'][::8]
        assert np.array_equal(reference,data['reference'])
        assert np.array_equal(data['t_s'],np.arange(0.,81.,2.))
        assert predicted.shape==(41,25,3) and np.all(np.isfinite(predicted)&(predicted>0))
        assert np.array_equal(predicted[0],reference[0])
        rmse = np.sqrt((np.mean((predicted[1:]-reference[1:])**2,axis=0)*weights[:,None]).sum(axis=0))
        maximum=max(maximum,float(np.max(np.abs(rmse-row['rmse']))))
assert maximum<1e-12
assert json.loads((ROOT/'gradient_audit.json').read_text())['passed']
params={}
for name in ('A','B','C','single'):
    path=ROOT/f'{name}.pkl'
    hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open('rb') as stream:params[name]=pickle.load(stream)
for name,base in (('B','A'),('C','B'),('single','B')):
    updated=[bool(np.any(a!=b)) for layer,prior in zip(params[name],params[base]) for a,b in zip(layer,prior)]
    history=json.loads((ROOT/f'{name}_history.json').read_text())
    if name=='B' or history['best_update']>0:
        assert all(updated)
(ROOT/'audit.json').write_text(json.dumps(dict(passed=True,teacher_trajectories=7,
    test_trajectories=12,analytic_diagnostics=3,rmse_recompute_max_difference=maximum,sha256=hashes),indent=2))
print('AUDIT_PASS',maximum)
