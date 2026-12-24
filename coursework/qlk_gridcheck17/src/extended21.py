"""Allow higher quadrature work only after the unchanged 5M and 20M calls both explicitly fail.
Every replacement must agree with a separate, cold, unmodified 160M standalone run.
No change to physical inputs, the requested tolerance, the spectrum, or the time integrator."""
from retry_cubature import RetryChecked
from guard_cubature import CubatureChecked
from worker import *
from export_checked import sha,save
import sys,os
assert not sys.flags.optimize
def load(f):return json.loads(f.read_text())
def checklog(raw):
    return [m for m in ('exceeds maxeval','integral is still not converged','hcubature ifail_cub','error stop','warning!','maxm','timeout') if m.encode() in raw.lower()]
def independent(z,ref,plan,base):
    plan['xpoint_base']['meta']['maxpts']=160000000.
    with tempfile.TemporaryDirectory(dir='/dev/shm') as wd:
        q=rg.qrun.QuaLiKizRun(parent_dir=wd,binaryrelpath=str(QLK),name='direct',qualikiz_plan=plan,verbose=False)
        q.prepare()
        q.generate_input()
        work=Path(wd)/'direct'
        shutil.copy2(work/'parameters.json',z/'input_independent.json')
        x=load(z/'input_independent.json')
        assert x['xpoint_base']['meta']['maxpts']==160000000.
        x['xpoint_base']['meta']['maxpts']=5000000.
        assert x==base
        out=subprocess.run(['mpirun','--bind-to','none','--mca','mpi_yield_when_idle','1','-np','14',str(QLK)],cwd=work,capture_output=True,timeout=420)
        log=out.stdout+out.stderr
        (z/'independent.log').write_bytes(log)
        assert out.returncode==0 and not checklog(log)
        diff={}
        for k in files:
            f=work/'output'/(k+'.dat')
            shutil.copy2(f,z/f.name)
            v=np.loadtxt(f)
            assert np.isfinite(v).all() and v.shape==ref[k].shape
            diff[k]=float(abs(v-ref[k]).max())
            if diff[k]:raise ArithmeticError(('standalone disagreement',diff))
    return diff
class RetryHigh(RetryChecked):
    def evaluate(self,plan,maxruns=1):
        try:return super().evaluate(plan,maxruns)
        except (ArithmeticError,RuntimeError):
            if not any(x in self.failed_text for x in (b'exceeds maxeval',b'integral is still not converged')):raise
            assert os.environ['CASE'] in ('full21','standalone_high21') and maxruns==1 and self.cores==14
            i=self.count
            root=D/'results'/os.environ['CASE']
            q=plan['xpoint_base']['meta']
            assert i>=1 and int(q['maxpts'])==5000000
            evidence=sorted((root/'failed_calls').glob(f'{i}_*'))[-2:]
            assert len(evidence)==2
            before=load(evidence[0]/'parameters.json')
            after=load(evidence[1]/'parameters.json')
            assert before['xpoint_base']['meta']['maxpts']==5000000. and after['xpoint_base']['meta']['maxpts']==20000000.
            after['xpoint_base']['meta']['maxpts']=5000000.
            assert before==after
            assert all(checklog((x/'failure.log').read_bytes()) for x in evidence)
            z=root/'quadrature_extended'/f'{i}_{time.time_ns()}'
            z.mkdir(parents=True)
            shutil.copy2(evidence[0]/'parameters.json',z/'input_before.json')
            shutil.copy2(evidence[1]/'parameters.json',z/'input_intermediate.json')
            prev=self.busy
            self.close()
            Worker.__init__(self,14)
            self.count=i-1
            self.busy=prev
            q['maxpts']=80000000.
            try:
                ans=CubatureChecked.evaluate(self,plan,1)
                assert self.count==i and self.mode==1
                (z/'retry.log').write_bytes(self.output)
                assert not checklog(self.output)
                assert all(np.isfinite(v).all() for v in ans.values())
                shutil.copy2(self.root/'parameters.json',z/'input_retry.json')
                check=load(z/'input_retry.json')
                assert check['xpoint_base']['meta']['maxpts']==80000000.
                check['xpoint_base']['meta']['maxpts']=5000000.
                assert check==before
                np.savez(z/'accepted_flux.npz',**ans)
                diff=independent(z,ans,plan,before)
                save(z/'audit.json',dict(index=i,source_attempts=[x.name for x in evidence],maxpts=80000000,verification_maxpts=160000000,mode=1,
                    retained_tolerance=True,same_physical_input=True,successful_retry=True,standalone_sha=sha(QLK),max_abs_GB=diff,
                    file_sha={k.name:sha(k) for k in z.iterdir() if k.is_file()}))
                print('EXTENDED_VALIDATED',i,'80M, independent 160M',diff,flush=True)
                return ans
            finally:q['maxpts']=5000000.
if __name__=='__main__':
    assert sys.argv[1:]==['--replay'] and os.environ['CASE']=='standalone_high21'
    assert not (D/'results/standalone_high21').exists()
    os.environ['DRIVER']=str(D/'config/performance/qlk_yield')
    r=D/'results/full21'
    a=next(x for x in (r/'failed_calls').glob('12391_*/parameters.json') if load(x)['xpoint_base']['meta']['maxpts']==5000000.)
    plan=QuaLiKizPlan.from_json(str(a))
    w=RetryHigh(14)
    try:
        v=w.evaluate(plan)
        assert w.count==w.mode==1 and plan['xpoint_base']['meta']['maxpts']==5000000.
        for k in files:
            assert np.array_equal(v[k],np.loadtxt(r/'unaccepted_integral_checks/12391/80000000'/(k+'.dat')))
        v=w.evaluate(QuaLiKizPlan.from_json(str(D/'config/probe0/parameters.json')))
        with np.load(D/'config/probe0/results.npz') as ref:
            assert all(np.array_equal(v[k],ref[k][7:24]) for k in files)
        assert w.count==2 and w.mode==1
        print('RECOVERY_AND_NEXT_INPUT_OK',flush=True)
    finally:w.close()
