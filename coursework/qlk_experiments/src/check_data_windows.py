"""Check unit conventions, time alignment and the training / validation split without any solver or optimizer calls."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
import train_joint as j
import trainable_qlknn as q
X=Path(__file__).resolve().parents[1]
D=X.parent/'qlk_reference'
assert X==Path(j.ROOT)==Path(q.ROOT)
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
def obj(x):return json.loads(x.read_text())
for k,h in obj(X/'checks/input_hashes.json').items():assert sha(X/k)==h
tr=[];schedules=[]
for g,p in [('train',18),('train',20),('train',22),('val',19)]:
 f=X/f'references/ref_{g}_{p}.pkl'
 state=j.load_reference(f)
 assert state['complete'] and state['verified'] and state['power_MW']==p
 assert len(state['states'])==len(state['posts'])==41
 y=np.stack([j.get_profiles(z)for z in state['states']])
 assert y.shape==(41,25,3) and np.isfinite(y).all()and np.min(y)>0
 with np.load(D/f'deliverables/{p}MW/reference_2s.npz',allow_pickle=False)as data:
    fields=np.stack([data[k]for k in ('T_i_keV','T_e_keV','n_e_m3')],axis=-1)
    times=data['t_s']
    ratios=fields/y
    print('UNITS',p,ratios[0,0],np.max(np.abs(ratios/ratios[0,0]-1)),flush=True)
    np.testing.assert_allclose(y*ratios[0,0],fields,rtol=5.e-12,atol=0)
    assert np.array_equal([z.t for z in state['states']],times)and np.array_equal(times,np.arange(41)*2.)
 windows=j.make_windows(state)
 assert len(windows)==39 and np.all([len(z['states'])>=2 and len(z['posts'])>=2 for z in windows])
 for i,win in enumerate(windows):
    assert np.array_equal(win['times'],times[i:i+3]) and np.array_equal(win['targets'],y[i+1:i+3]) and float(win['power'])==p
    schedules.append(dict(group=g,power=p,t0=2*i,t1=2*i+2,t2=2*i+4))
 if g=='train':tr.append(state)
 print('WINDOWED',g,p,len(windows),flush=True)
s,w=j.training_scales(tr)
s=np.array(s); w=np.array(w)
print('SCALES',s.shape,s.flatten()[:4],w.shape,float(np.sum(w)),np.count_nonzero(w),flush=True)
assert np.isfinite(s).all()and np.min(s)>0 and w.size==25 and np.isclose(w.sum(),1) and not (w<0).any()
cfg=obj(X/'configs/baseline.json')
assert all(cfg['transport']['core_transport_models']['qlknn'][f'include_{k}'] for k in ('ITG','TEM','ETG'))
with np.load(X/'data/point_train.npz',allow_pickle=False)as a:
 assert list(q.OUTPUT_NAMES)==list(a['output_names'])and list(q.FEATURE_NAMES)==list(a['feature_names'])
digest=dict(training=117,validation=39,windows=schedules,scales=s.ravel().tolist(),weight=w.ravel().tolist(),units=ratios[0,0].tolist(),no_optimization=True)
(X/'checks/training_windows.json').write_text(json.dumps(digest,allow_nan=False,indent=2))
print('SOURCE_VERIFIED',len(schedules),sha(X/'checks/training_windows.json'))
