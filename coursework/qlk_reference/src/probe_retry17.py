"""Fresh CLI invocations for checking sensitivity of the 17 MW retries."""
from worker import *
from export_checked import sha,save
import os,json,sys,subprocess,tempfile,shutil
from pathlib import Path
from partner17 import sig
from extended21 import checklog
assert not sys.flags.optimize
d=D/'results/full17'
i=10324
p=next((d/'quadrature_retry').glob(f'{i}_*'))
stock=next((d/'integration_checks').glob(f'{i}*'))
before=json.loads((p/'input_retry.json').read_text())
assert before==json.loads((stock/'parameters.json').read_text())
folder=d/'independent_sensitivity'/str(i)
folder.mkdir(exist_ok=False,parents=True)
prev={k:np.loadtxt(stock/f'{k}.dat')for k in files}
with np.load(p/'accepted_flux.npz') as s:old={k:s[k]for k in files}
def compare(v,z):return [float(np.max(abs(v[k]-z[k])))for k in files]
runs=[]
for j,b in enumerate((20000000,20000000,80000000)):
    plan=QuaLiKizPlan.from_json(str(p/'input_retry.json'))
    plan['xpoint_base']['meta']['maxpts']=b*1.
    with tempfile.TemporaryDirectory(dir='/dev/shm') as wd:
        q=rg.qrun.QuaLiKizRun(parent_dir=wd,binaryrelpath=str(QLK),name='direct',qualikiz_plan=plan,verbose=False)
        q.prepare()
        q.generate_input()
        work=Path(wd)/'direct'
        x=json.loads((work/'parameters.json').read_text())
        assert x['xpoint_base']['meta']['maxpts']==b
        x['xpoint_base']['meta']['maxpts']=20000000.
        assert x==before
        out=subprocess.run(['mpirun','--bind-to','none','--mca','mpi_yield_when_idle','1','-np','14',str(QLK)],cwd=work,capture_output=True,timeout=500)
        log=out.stdout+out.stderr
        (folder/f'repeat{j}.log').write_bytes(log)
        assert out.returncode==0 and not checklog(log)
        u={k:np.loadtxt(work/'output'/(k+'.dat'))for k in files}
        assert all(np.isfinite(u[k]).all()and u[k].shape==old[k].shape for k in files)
        np.savez(folder/f'run{j}.npz',**u)
        runs.append(dict(budget=b,repeat=j,same_as_check=compare(u,prev),same_as_trajectory=compare(u,old),digest=sig(u)))
        print('DIRECT',b,j,compare(u,prev),compare(u,old),flush=True)
save(folder/'proof.json',dict(id=i,input_sha256=sha(p/'input_retry.json'),runs=runs,
                             binary=sha(QLK),script=sha(Path(__file__))))
print('DIRECT_COMPLETE',i,len(runs),flush=True)
