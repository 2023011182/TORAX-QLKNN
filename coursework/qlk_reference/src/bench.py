from base import *
import tempfile
from qualikiz_tools.qualikiz_io.inputfiles import QuaLiKizPlan
for flag in [True,False]:
 with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
    for j,i in enumerate([0,0,2,3,3]):
        plan=QuaLiKizPlan.from_json(str(D/'config'/f'probe{i}'/'parameters.json'))
        plan['xpoint_base']['meta'].update(simple_mpi_only=flag,maxruns=4,verbose=False)
        run=rg.qrun.QuaLiKizRun(parent_dir=tmp,binaryrelpath=str(QLK),name='test',qualikiz_plan=plan,verbose=False)
        root=Path(tmp)/'test'
        if not root.exists(): run.prepare()
        run.generate_input()
        t0=time.monotonic()
        p=subprocess.run(['mpirun','--bind-to','none','-np','14',str(QLK)],cwd=root,
                     capture_output=True,timeout=180,check=False)
        log=p.stdout+p.stderr
        if p.returncode:
            print(log[-1200:]); break
        data=np.load(D/'config'/f'probe{i}'/'results.npz')
        err={}
        for key in ['efe_GB','efi_GB','pfe_GB']:
            out=np.loadtxt(root/'output'/(key+'.dat'))
            expected=data[key][7:24]
            err[key]=np.round(np.linalg.norm(out-expected)/np.linalg.norm(expected),7).item()
        print(flag,j,i,round(time.monotonic()-t0,3),(root/'runcounter.dat').read_text().strip(),err,log.count(b'maxM'),flush=True)

