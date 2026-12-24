"""Official one-scan-per-process execution. All independent calls solve 17 active faces, N=14.
The 20M limit only raises the allowed number of integration evaluations. No tolerance change."""
from worker import *
from partner17 import sig,files
from export_checked import save,sha
from extended21 import checklog
from pathlib import Path
import os,json,time,tempfile,shutil,subprocess,sys
assert not sys.flags.optimize
class FreshFlux:
    def __init__(self,cores):
        self.case=os.environ['CASE']
        assert cores==14 and self.case in ('full17','probe17_cli')
        self.r=D/'results'/self.case
        self.log=self.r/'radial_work.jsonl'
        self.binary=sha(QLK)
        self.version=sha(Path(__file__))
        self.count=0
        self.busy=0.
        self.elapsed=0.
        self.output=b''
        self.mode=1
        assert not (D/'config/performance/use_peer_for_17.json').exists()
    def close(self):pass
    def scan(self,plan,budget,original,i):
        with tempfile.TemporaryDirectory(dir='/dev/shm') as wd:
            work=Path(wd)/'stock'
            q=rg.qrun.QuaLiKizRun(parent_dir=wd,binaryrelpath=str(QLK),name='stock',qualikiz_plan=plan,verbose=False)
            q.prepare()
            q.generate_input()
            params=json.loads((work/'parameters.json').read_text())
            assert params['xpoint_base']['meta']['maxpts']==budget
            params['xpoint_base']['meta']['maxpts']=5000000.
            assert sig(params)==original
            z=subprocess.run(['mpirun','--bind-to','none','--mca','mpi_yield_when_idle','1',
                              '-np','14',str(QLK)],cwd=work,capture_output=True,timeout=450)
            self.output=z.stdout+z.stderr
            hit=checklog(self.output)
            if hit or z.returncode:
                dest=self.r/'direct_integration_review'/f'{i}_{budget}_{time.time_ns()}'
                dest.mkdir(parents=True)
                shutil.copyfile(work/'parameters.json',dest/'parameters.json')
                (dest/'failure.log').write_bytes(self.output)
                if not any(h in hit for h in ('exceeds maxeval','integral is still not converged')):
                    raise RuntimeError(('stock executable error',i,z.returncode,hit))
                print('DIRECT_BUDGET_INSUFFICIENT',i,budget,flush=True)
                return None
            v={k:np.loadtxt(work/'output'/(k+'.dat'))for k in files}
            for k in files:
                assert v[k].shape==((17,2) if k=='efi_GB' else (17,)) and np.all(np.isfinite(v[k]))
            return v
    def evaluate(self,plan,maxruns=1):
        assert maxruns==1
        tic=time.monotonic()
        i=self.count+1
        plan['xpoint_base']['meta'].update(maxruns=1,simple_mpi_only=False,verbose=False)
        m=plan['xpoint_base']['meta']
        assert m['maxpts']==5000000.
        assert np.allclose(plan['scan_dict']['rho'],np.arange(7,24)/25,rtol=0,atol=1.e-10)
        original=sig(plan)
        try:
            budget=20000000
            m['maxpts']=float(budget)
            x=self.scan(plan,budget,original,i)
            independent=None
            if x is None:
                budget=160000000
                m['maxpts']=float(budget)
                x=self.scan(plan,budget,original,i)
                if x is None:raise ArithmeticError(('160M still unresolved',i))
                m['maxpts']=320000000.0
                v=self.scan(plan,320000000,original,i)
                if v is None or sig(v)!=sig(x):raise ArithmeticError(('160M vs 320M mismatch',i))
                independent=sig(v)
                print('DIRECT_EXTENDED_MATCH',i,flush=True)
        finally:m['maxpts']=5000000.
        assert sig(plan)==original
        self.count=i
        self.elapsed=time.monotonic()-tic
        self.busy+=self.elapsed
        row=dict(event='complete_local',reason='fresh_official_cli',i=i,utc=time.time(),seconds=self.elapsed,
                 input_all=sig(plan['scan_dict']),base_parameter_hash=original,executable=self.binary,
                 mode=1,budget=budget,source=self.version,independent320M=independent,outputs=sig(x))
        with self.log.open('a')as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        return x
if __name__=='__main__':
    assert os.environ['CASE']=='probe17_cli'
    w=FreshFlux(14)
    w.r.mkdir(exist_ok=False)
    r=D/'results/full17'
    for i in (10324,10333):
        f=next((r/'quadrature_retry').glob(f'{i}_*/input_before.json'))
        ref=next((r/'integration_checks').glob(f'{i}*'))
        a=w.evaluate(QuaLiKizPlan.from_json(str(f)))
        b={k:np.loadtxt(ref/f'{k}.dat')for k in files}
        assert sig(a)==sig(b)
        print('FRESH_VERIFIED',i,flush=True)
    print('FRESH_VALIDATED',w.count,flush=True)
