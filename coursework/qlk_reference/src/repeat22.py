"""Compare direct recomputation following the cloud session interruption."""
from export_checked import *
path=D/'results/full22'
a=[json.loads(s) for s in (path/'step_data.jsonl').read_text().splitlines() if s]
ref=[x for x in a if x['trial']=='27.75_28_2884']
new=[x for x in a if x['trial'].startswith('27.75_28_') and x['trial']=='27.75_28_2969']
bykey={(x['branch'],x['t']):x for x in new}
assert len(ref)>0
pairs=[(x,bykey[(x['branch'],x['t'])]) for x in ref if (x['branch'],x['t']) in bykey]
assert len(ref)==len(pairs),(len(ref),len(pairs))
keys=['Ti0','Te','ne','q','efi_GB','efe_GB','pfe_GB']
vals=[]
for x,y in pairs:
    assert x['h']==y['h'] and x['qlk_end']!=y['qlk_end']
    with np.load(path/('call%05d.npz'%x['qlk_end'])) as l,np.load(path/('call%05d.npz'%y['qlk_end'])) as r:
        assert l['mode']==r['mode']==1
        vals.append([np.max(np.abs(l[k][7:24]-r[k][7:24])) for k in keys])
rel={'completed_through_s':27.5,'min_repeated_t_s':min(x['t'] for x in ref),'max_repeated_t_s':max(x['t'] for x in ref),
     'states_repeated':len(ref),'fields_max_abs':dict(zip(keys,np.max(vals,axis=0).tolist())),
     'axis_max_abs':float(np.max([np.max(abs(np.array(a['axis'])-np.array(b['axis']))) for a,b in pairs])),
     'identical':bool(np.max(vals)==0.)}
save(path/'restart_27p5_check.json',rel)
print(json.dumps(rel))

