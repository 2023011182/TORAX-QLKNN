"""Independent split, source, normalization, and mode-coverage acceptance checks."""
import json,hashlib
from pathlib import Path
import numpy as np
import h5py
from prepare_points import LABELS,BG
ROOT=Path(__file__).resolve().parents[1]
sets={s:np.load(ROOT/f'data/point_{s}.npz') for s in ['train','val','test']}
summary=json.loads((ROOT/'data/point_data_summary.json').read_text())
receipt=json.loads((ROOT/'data/public/DOWNLOAD_COMPLETE.json').read_text())
assert receipt['md5']=='ad5b69e2e670f33c48b5e8242e4c0196'
groups={s:{tuple(i) for i in d['grid_indices'][:,BG]} for s,d in sets.items()}
for a,b in [('train','val'),('train','test'),('val','test')]:
 assert not (groups[a]&groups[b]),(a,b,'background group leakage')
 assert not np.intersect1d(sets[a]['row_id'],sets[b]['row_id']).size
for s,d in sets.items():
 assert d['X'].shape==(len(d['row_id']),9)
 assert d['Y'].shape==(len(d['row_id']),8)
 assert np.isfinite(d['X']).all() and np.isfinite(d['Y']).all()
 assert np.array_equal(d['scales'],sets['train']['Y'].std(0))
 assert np.all(d['scales']>0)
for k in [0,3,6]:
 assert np.any(sets['train']['Y'][:,k]<=1e-4) and np.any(sets['train']['Y'][:,k]>1e-4),('No stable/unstable coverage',k)
assert len(sets['train']['X'])>=128 and len(sets['val']['X'])>=32
checks=[];rng=np.random.default_rng(20261210)
with h5py.File(ROOT/'data/public/Zeffcombo_prepared.nc.1','r') as h:
 for s in ['train','val']:
  d=sets[s];chosen=rng.choice(len(d['X']),min(16,len(d['X'])),replace=False)
  for i in chosen:
   idx=tuple(d['grid_indices'][i]);raw=np.array([h[v][idx] for v in LABELS],dtype=float)
   error=float(np.max(np.abs(raw-d['Y'][i])));assert error==0
   checks.append({'split':s,'row_id':int(d['row_id'][i]),'max_abs_error':error})
report={'accepted':True,'dataset_md5':receipt['md5'],'source_direct_comparisons':checks,'group_counts':{s:len(g) for s,g in groups.items()},'row_counts':{s:len(d['X']) for s,d in sets.items()},'disjoint_background_groups':True,'point_sha256':{s:hashlib.sha256((ROOT/f'data/point_{s}.npz').read_bytes()).hexdigest() for s in sets},'zero_flux_candidates_rejected_by_rule':summary['zero_flux_candidates_rejected_by_rule']}
p=ROOT/'results/POINT_DATA_READY.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2));tmp.replace(p)
print('POINT_DATA_ACCEPTED',json.dumps(report),flush=True)
