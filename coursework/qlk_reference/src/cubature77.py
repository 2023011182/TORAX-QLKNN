"""Isolate one failed integrand on the original hardware, altering only the cubature budget. Audit only, no archive writes."""
from pathlib import Path
import copy,hashlib,json,os,subprocess,sys,time
import numpy as np
from qualikiz_tools.qualikiz_io.inputfiles import QuaLiKizPlan
from qualikiz_tools.qualikiz_io.qualikizrun import QuaLiKizRun
C=Path(os.environ['D']).parent; F=C/'qlk_gridfinal17'
r=F/'results/full17'
def obj(z):return json.loads(z.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):
    raw=json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n'
    if not p.exists():
        with p.open('x')as g:g.write(raw)
    assert p.read_text()==raw
assert not sys.flags.optimize and C.name=='coursework'
assert not Path('/proc/468119').exists() and not Path('/proc/468125').exists()
assert sha(r/'resume.pkl')=='e43334e3fb373eca0d256e96ff78f7aee25398bd21162f68ec5b59077f315da6'
assert max(float(v.stem[6:]) for v in r.glob('check_*.json'))==77.125
assert subprocess.run(['pgrep','-x','mpirun|qlk_yield|qlk_repeat|QuaLiKiz|advance_relief1|advance_fresh17'],capture_output=True).returncode==1
bin=C/'vendor/QuaLiKiz/QuaLiKiz'
assert sha(bin)==obj(r/'protocol_12806.json')['actual_executable']=='9445622b94407c349d32bd93c86b7240657127684b121b97dff94c19d274f727'
p0=next((r/'direct_integration_review').glob('14208_20000000_*'))/'parameters.json'
p1=next((r/'direct_integration_review').glob('14208_80000000_*'))/'parameters.json'
assert sha(p1)=='7cd12595ada10d837d2625223e960cef8f311954123905d051511866e1723f86'
for z in (p0,p1):
    assert 'integral is still not converged' in (z.parent/'failure.log').read_text()
scan=obj(p1);check=obj(p0)
assert check['xpoint_base']['meta']['maxpts']==20.e6
check['xpoint_base']['meta']['maxpts']=80.e6
assert scan==check and len(scan['scan_dict']['rho'])==17
out=F/'evidence/cubature14208'
out.mkdir(exist_ok=True)
budget=int(sys.argv[1])
assert budget in (160,320,640) and len(sys.argv)==2
name='run_'+str(budget);work=out/name
assert not work.exists()
plan=QuaLiKizPlan.from_json(str(p1))
plan['xpoint_base']['meta']['maxpts']=float(budget*10**6)
run=QuaLiKizRun(str(out),name,os.path.relpath(bin,work),qualikiz_plan=plan)
run.prepare();run.generate_input()
params=work/'parameters.json'
j=obj(params)
assert j['xpoint_base']['meta']['maxpts']==float(budget*10**6)
j['xpoint_base']['meta']['maxpts']=80.e6
assert j==scan
print('CUBATURE_BEGIN',budget,sha(bin),flush=True)
with (work/'replay.log').open('xb')as f:
    res=subprocess.run(['mpirun','--oversubscribe','--bind-to','none','-np','14',str(bin)],cwd=work,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,timeout=780)
txt=(work/'replay.log').read_text(errors='replace')
bad=[s for s in txt.splitlines()if any(k in s.lower() for k in ['not converged','exceeds','warning','fatal','failed','nan','error','abort','timed out'])]
outfiles={}
for nm in ['efi_GB','efe_GB','pfe_GB']:
    p=work/f'output/{nm}.dat'
    if not p.exists():continue
    u=np.loadtxt(p)
    assert u.shape[0]==17 and np.isfinite(u).all()
    outfiles[nm]=dict(sha=sha(p),shape=list(u.shape))
done=res.returncode==0 and 'Hurrah! QuaLiKiz Job completed!' in txt and not bad and len(outfiles)==3
d=dict(case_id=14208,maxpts=budget*10**6,original=sha(p1),input=sha(params),exe=sha(bin),code=sha(Path(__file__)),returncode=res.returncode,log=sha(work/'replay.log'),warnings=bad,ok=done,channels=outfiles)
save(out/f'check_{budget}.json',d)
print('CUBATURE_REPLAY',budget,done,len(bad),len(outfiles),res.returncode,flush=True)
if bad:print('CUBATURE_WARNING',bad[0][:84],flush=True)
for smaller in (160,320):
    if smaller>=budget or not (out/f'check_{smaller}.json').is_file():continue
    ref=obj(out/f'check_{smaller}.json')
    if not(ref['ok'] and done):continue
    diffs={}
    for k,v in outfiles.items():
        q=out/f'run_{smaller}/output/{k}.dat'
        assert sha(q)==ref['channels'][k]['sha']
        a=np.loadtxt(q);b=np.loadtxt(work/f'output/{k}.dat')
        assert a.shape==b.shape
        diffs[k]=float(np.max(abs(a-b)))
    save(out/f'compare_{smaller}_{budget}.json',dict(first=smaller,second=budget,abs_diff=diffs,identical=all(x==0 for x in diffs.values())))
    print('CUBATURE_CHECK',smaller,budget,list(diffs.values()),flush=True)
assert sha(r/'resume.pkl')=='e43334e3fb373eca0d256e96ff78f7aee25398bd21162f68ec5b59077f315da6'
