"""Independent postmortem only. This program never writes state, resume or call files."""
from worker import *
from export_checked import sha,save
import sys
assert not sys.flags.optimize
p=int(sys.argv[1])
assert p in (17,21,23)
r=D/'results'/f'full{p}'
for i in map(int,sys.argv[2:]):
    inputs=sorted((r/'failed_calls').glob('%d_*/parameters.json'%i))
    fp=next(x for x in inputs if json.loads(x.read_bytes())['xpoint_base']['meta']['maxpts']==20000000.)
    plan=QuaLiKizPlan.from_json(str(fp))
    q=plan['xpoint_base']['meta']
    assert len(plan['scan_dict']['rho'])==17 and q['maxpts']==20000000
    assert q['simple_mpi_only']==False and int(q['maxruns'])==1
    budget=80000000
    target=r/'unaccepted_integral_checks'/str(i)/str(budget)
    target.mkdir(parents=True,exist_ok=False)
    q['maxpts']=float(budget)
    with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
        run=rg.qrun.QuaLiKizRun(parent_dir=tmp,binaryrelpath=str(QLK),name='check',qualikiz_plan=plan,verbose=False)
        run.prepare()
        run.generate_input()
        cwd=Path(tmp)/'check'
        after=json.loads((cwd/'parameters.json').read_bytes())
        after['xpoint_base']['meta']['maxpts']=20000000.
        assert after==json.loads(fp.read_bytes())
        shutil.copy2(cwd/'parameters.json',target/'parameters.json')
        tic=time.monotonic()
        cp=subprocess.run(['mpirun','--bind-to','none','--mca','mpi_yield_when_idle','1','-np','14',str(QLK)],cwd=cwd,capture_output=True,timeout=390)
        sec=time.monotonic()-tic
        buf=cp.stdout+cp.stderr
        (target/'standalone.log').write_bytes(buf)
        marks=[v for v in ['exceeds maxeval','integral is still not converged','hcubature ifail_cub','error stop','warning!','error','timeout','maxm'] if v.encode() in buf.lower()]
        files_ok=cp.returncode==0
        for k in files:
            out=cwd/'output'/(k+'.dat')
            if not out.exists():
                files_ok=False
                continue
            shutil.copy2(out,target/out.name)
            a=np.loadtxt(out)
            if not np.isfinite(a).all() or len(a)!=17:files_ok=False
        result=dict(power=p,failed_id=i,diagnostic_only=True,not_used_for_production=True,source_sha=sha(fp),standalone_sha=sha(QLK),same_physical_input=True,maximum_evaluations=budget,code=cp.returncode,elapsed_s=sec,flags=marks,all_finite=files_ok)
        save(target/'observation.json',result)
        print('DIAGNOSTIC_ONLY',p,i,budget,cp.returncode,files_ok,marks,round(sec,1),flush=True)
print('DONE_OBSERVATION')
