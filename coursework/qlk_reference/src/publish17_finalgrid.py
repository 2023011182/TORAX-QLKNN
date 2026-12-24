"""Add one new 17 MW delivery after the independent calculation has passed. Original results directory is never touched."""
from pathlib import Path
import json,sys,os,subprocess,shutil,hashlib,numpy as np
D=Path(os.environ['D'])
C=D.parent; B=C/'qlk_gridfinal17'
assert not sys.flags.optimize and D.name=='qlk_reference' and C.name=='coursework'
def obj(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
f=B/'deliverables/17MW'
from_case=B/'results/full17'
origin=D/'results/full17'
parent=C/'qlk_gridcheck17'
old=parent/'results/full17'
evidence=B/'evidence'
assert sha(evidence/'immutable_prefix.json')=='8450caf55a3e1923a9f494ae9527a45abc62178bf958c78f3ccc490cce6fbbb5'
rec=obj(evidence/'time_grid_study.json')
assert sha(old/'resume.pkl')==rec['old_resume'] and sha(old/'check_74.5625.json')==rec['old_checks']
assert rec['parent']==sha(parent/'evidence/time_grid_study.json')
assert sha(parent/'evidence/immutable_prefix.json')=='0680b74d469c0cea40cdb6c655d173d7ceb7d7feb705e0d7845e923623358d2f'
first=obj(parent/'evidence/time_grid_study.json')
assert sha(origin/'resume.pkl')==first['old_resume']and sha(origin/'check_72.json')==first['old_checks']
assert sha(origin/'cfg.json')==sha(old/'cfg.json')==sha(from_case/'cfg.json')
assert sha(f/'configuration.json')==sha(from_case/'cfg.json')or obj(f/'configuration.json')==obj(from_case/'cfg.json')
assert obj(f/'configuration.json')==obj(old/'cfg.json')
checks=sorted([obj(z)for z in from_case.glob('check_*.json')],key=lambda x:x['t'])
v=obj(f/'validation.json');l=obj(f/'lineage.json')
assert v['power_MW']==l['MW']==17 and v['end_s']==l['end_s']==80 and v['complete'] and v['matched_geometry']
assert v['temporal_threshold']==.01 and all(v['grid_comparison'][k]['max_ratio']<.01 for k in ('T_i_keV','T_e_keV','n_e_m3'))
assert all(v[x]['max_discrete_residual']<=1.e-8 and l[x]['max_timing_gap_s']<1.e-10 for x in ('base','half'))
assert checks[0]['t0']==0 and checks[-1]['t']==80 and all(q['passed'] and q['checked_through_s']==q['t'] and q['maxres']<=1.e-8 and max(q['maxdiff'])<.01 for q in checks)
assert all(x['t']==y['t0']for x,y in zip(checks,checks[1:]))
assert len(checks)==len(obj(f/'accepted_timesteps.json'))
at66=[j for j,ck in enumerate(checks)if ck['t']==66];assert at66==[260]
assert checks[320]['t']==73.5 and checks[321]['t0']==73.5
assert max(x['dt'] for x in checks[321:])<=1./128+1.e-12
for z in checks[:321]:
    for n in [f"interval_{z['t']:g}.pkl",f"check_{z['t']:g}.json"]:
        assert sha(from_case/n)==sha(old/n)
        if z['t']<=66: assert sha(from_case/n)==sha(origin/n)
with np.load(f/'reference_2s.npz',allow_pickle=False)as m,np.load(f/'fine_all_steps.npz',allow_pickle=False)as h:
    assert np.array_equal(m['t_s'],np.arange(0,81,2))and m['T_i_keV'].shape==(41,25)
    idx=np.searchsorted(h['t_s'],m['t_s'])
    for p in ('t_s','T_i_keV','T_e_keV','n_e_m3','psi_Wb'):
        assert np.isfinite(m[p]).all()and np.array_equal(h[p][idx],m[p])
subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=f,check=True)
for fname in ('torax_states_2s.pkl','coarse_all_steps.npz','fine_all_steps.npz','profiles_2s.csv','physical_fluxes.npz'):assert (f/fname).stat().st_size>0
d=D/'deliverables/17MW'
binding=B/'evidence/17MW_delivery.json'
assert not d.is_symlink() and f.resolve()!=d.resolve()
e=dict(origin='qlk_gridfinal17/deliverables/17MW',destination='qlk_reference/deliverables/17MW',
    manifest=sha(f/'SHA256SUMS'),prefix=rec['prefix'],study=sha(evidence/'time_grid_study.json'),checks=len(checks),
    parent_still_intact=rec['old_resume'],original_intact=first['old_resume'],parent_study=rec['parent'],verification=sha(Path(__file__)),time_threshold=.01,
    standalone_differences=[x['time_s']for x in v.get('standalone',[])if not x['all_identical']])
if not binding.exists():
    assert not d.exists()
    with binding.open('x')as g:json.dump(e,g,indent=2)
assert obj(binding)==e
d.mkdir(exist_ok=True)
for src in sorted(f.iterdir(),key=lambda z:z.name=='SHA256SUMS'):
    assert src.is_file()and not src.is_symlink() and not (d/src.name).is_symlink()
    dst=d/src.name
    if not dst.exists():
        with src.open('rb')as fi,dst.open('xb')as fo:shutil.copyfileobj(fi,fo)
    assert sha(src)==sha(dst)
subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=d,check=True)
print('ADDED_NEW_REFERENCE',len(checks),sha(d/'SHA256SUMS'),e['standalone_differences'])
