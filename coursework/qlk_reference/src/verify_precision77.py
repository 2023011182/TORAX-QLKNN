"""Independent audit of the one high-cubature retry on the accepted path, plus all untouched preceding checkpoints."""
import hashlib, json,os,sys,subprocess
from pathlib import Path
import numpy as np
D=Path(os.environ['D'])
F=D.parent/'qlk_gridfinal17';r=F/'results/full17';pr=F/'evidence/cubature14208'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def obj(p):return json.loads(p.read_text())
assert D.name=='qlk_reference'and not sys.flags.optimize
p=pr/'controller.json';assert sha(p)=='ebbf23a68755f4556d00b9151aa00b6db52146313b0bb2190f4f149139067eb0'
controller=obj(p)
for key,h in controller['prefix_sha256'].items():assert sha(r/key)==h
for key,h in controller['versions'].items():assert sha(F/'src'/key)==h
for key,h in controller['source'].items():assert sha(F/'src'/(key+'.py'))==h
protocol=obj(r/'protocol_14207.json')
assert all(protocol['code'][k]==h for k,h in controller['versions'].items())
assert protocol['actual_executable']==sha(D.parent/'vendor/QuaLiKiz/QuaLiKiz')=='9445622b94407c349d32bd93c86b7240657127684b121b97dff94c19d274f727'
assert float(protocol['cap_dt'])==0.0078125 and float(protocol['hold_until'])==80.
old=next((r/'direct_integration_review').glob('14208_80000000_*'))
assert sha(old/'parameters.json')=='7cd12595ada10d837d2625223e960cef8f311954123905d051511866e1723f86'
inputs=obj(old/'parameters.json')
files=('efi_GB','efe_GB','pfe_GB')
outputs={}
checks={}
for b in (160,320):
    q=pr/f'run_{b}';c=pr/f'check_{b}.json';proof=obj(c)
    assert proof['ok']and proof['exe']==protocol['actual_executable']and not proof['warnings']
    assert proof['log']==sha(q/'replay.log') and proof['input']==sha(q/'parameters.json')
    plan=obj(q/'parameters.json')
    assert plan['xpoint_base']['meta']['maxpts']==b*1e6
    plan['xpoint_base']['meta']['maxpts']=80.e6
    assert plan==inputs
    checks[str(b)]=sha(c)
    for k in files:
        f=q/f'output/{k}.dat'
        assert sha(f)==proof['channels'][k]['sha']
        u=np.loadtxt(f);assert np.isfinite(u).all()
        if b==160:outputs[k]=u
        else:assert np.array_equal(outputs[k],u)
chk=obj(r/'check_77.1875.json')
assert chk['t0']==77.125 and chk['t']==77.1875 and chk['passed']and max(chk['maxdiff'])<.01 and chk['maxres']<=1.e-8
steps=[z for z in map(json.loads,(r/'step_data.jsonl').open()) if z['trial']==chk['trial']]
assert len(steps)==chk['base']+chk['half']
found=[]
for row in steps:
    k0=row['qlk_end'];f=r/f'call{k0:05d}.npz'
    with np.load(f,allow_pickle=False)as z:
        if not all(np.array_equal(z[k][7:24],np.asarray(v))for k,v in inputs['scan_dict'].items()):continue
        diff={k:float(np.max(abs(z[k][7:24]-outputs[k])))for k in files}
        assert max(diff.values())==0.
        found.append(dict(t=row['t'],branch=row['branch'],index=k0,source=sha(f),maxdiff=diff))
assert len(found)>=1 and 14217 in [x['index']for x in found]
retry=next((r/'direct_integration_review').glob('14217_20000000*'))
prior=next((r/'direct_integration_review').glob('14208_20000000*'))
assert sha(retry/'parameters.json')==sha(prior/'parameters.json')
for v in [retry,prior,old]:assert 'integral is still not converged' in (v/'failure.log').read_text()
data=dict(controller=sha(p),checks=checks,driver=sha(Path(__file__)),before=len(controller['prefix_sha256'])//2,all_saved_fluxes_match=found,accepted=sha(r/'check_77.1875.json'),parameters=sha(old/'parameters.json'),isolated_caps=[160000000,320000000],protocol=sha(r/'protocol_14207.json'),note='Every old accepted interval file and check was preserved. Every input at each matching active face, and both ion species and both electron fluxes, compared at file precision. Reference values were computed by the production solver, not copied from the replays.')
d=pr/'accepted_reproduction.json'
raw=json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n'
if not d.exists():
    with d.open('x')as f:f.write(raw)
assert d.read_text()==raw
print('VERIFIED_HIGH_BUDGET',data['before'],len(found),found[0]['t'],found[0]['branch'],found[0]['index'],sha(d))
