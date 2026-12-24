"""Unmodified standalone 17-face replication with a specified integration budget.
Read-only with respect to all existing trajectory and QA products."""
from worker import *
from export_checked import sha,save
from extended21 import checklog
from partner17 import build,files,sig
from pathlib import Path
import sys,os,json,tempfile,shutil,time,subprocess
assert not sys.flags.optimize
D0=D/'results'/'independent_replay'
for arg in sys.argv[1:]:
    p,i,b=map(int,arg.split(':'))
    assert 17<=p<=23 and b in (5,20,80,160)
    src=D/'results'/f'full{p}'/f'call{i:05d}.npz'
    dst=D0/'same_geometry_repeats'/f'{p}_{i}_{b}M'
    dst.mkdir(exist_ok=False,parents=True)
    with np.load(src,allow_pickle=False) as z:
        v={k:z[k]for k in z.files if k not in [*files,'mode','elapsed']}
        expected={k:z[k][7:24]for k in files}
    v={k:t[7:24]for k,t in v.items()}
    plan=build(v,17)
    plan['xpoint_base']['meta']['maxpts']=float(b)*1.e6
    with tempfile.TemporaryDirectory(dir='/dev/shm')as td:
        q=rg.qrun.QuaLiKizRun(parent_dir=td,binaryrelpath=str(QLK),name='direct',qualikiz_plan=plan,verbose=False)
        q.prepare()
        q.generate_input()
        work=Path(td)/'direct'
        shutil.copy2(work/'parameters.json',dst/'parameters.json')
        params=json.loads((dst/'parameters.json').read_text())
        assert params['xpoint_base']['meta']['maxpts']==b*1000000.
        assert sig(params['scan_dict'])==sig(v)
        x=subprocess.run(['mpirun','--bind-to','none','--mca','mpi_yield_when_idle','1','-np','14',str(QLK)],cwd=work,capture_output=True,timeout=540)
        log=x.stdout+x.stderr
        (dst/'run.log').write_bytes(log)
        flags=checklog(log)
        assert x.returncode==0 and not flags
        out={k:np.loadtxt(work/'output'/(k+'.dat'))[7:24]for k in files}
        assert all(np.isfinite(out[k]).all()and out[k].shape==expected[k].shape for k in files)
        diff={k:float(np.max(abs(out[k]-expected[k])))for k in files}
        np.savez(dst/'fluxes.npz',**out)
        save(dst/'evidence.json',dict(case=p,source=i,maxpts=b*1000000,flags=flags,diff=diff,source_sha=sha(src),binary=sha(QLK),code=sha(Path(__file__)),file_hashes={t.name:sha(t)for t in dst.iterdir()if t.is_file()}))
        print('REPEAT',p,i,b,[round(z,10)for z in diff.values()],flush=True)
print('REPLICATION_DONE',len(sys.argv)-1,flush=True)
