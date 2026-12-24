"""Cold retry a failed quadrature on the exact same state with a larger budget.
Only the evaluation count changes. A second failure always stops the evaluation.
"""
from guard_cubature import CubatureChecked
from worker import Worker,QuaLiKizPlan
from export_checked import D,save,sha
from pathlib import Path
import numpy as np
import json,os,shutil,time,sys
class RetryChecked(CubatureChecked):
    def evidence(self,reason,txt):
        self.failed_text=txt.lower()
        super().evidence(reason,txt)
    def evaluate(self,plan,maxruns=1):
        self.failed_text=b''
        try:
            return super().evaluate(plan,maxruns)
        except (ArithmeticError,RuntimeError):
            if b'exceeds maxeval' not in self.failed_text and b'integral is still not converged' not in self.failed_text:
                raise
            current=self.count
            base=int(plan['xpoint_base']['meta']['maxpts'])
            if base!=5_000_000 or maxruns!=1 or current<1:raise
            dest=D/'results'/os.environ['CASE']/'quadrature_retry'/f'{current}_{time.time_ns()}'
            dest.mkdir(parents=True)
            shutil.copy2(self.root/'parameters.json',dest/'input_before.json')
            before=json.loads((dest/'input_before.json').read_text())
            (dest/'first_call.log').write_bytes(self.failed_text)
            budget=4*base
            prev_busy=self.busy
            self.close()
            Worker.__init__(self,self.cores)
            self.count=current-1
            self.busy=prev_busy
            plan['xpoint_base']['meta']['maxpts']=float(budget)
            try:
                ans=super().evaluate(plan,maxruns)
                assert self.count==current and self.mode==1
                shutil.copy2(self.root/'parameters.json',dest/'input_retry.json')
                repeat=json.loads((dest/'input_retry.json').read_text())
                assert int(repeat['xpoint_base']['meta']['maxpts'])==budget
                repeat['xpoint_base']['meta']['maxpts']=float(base)
                assert before==repeat
                assert all(np.isfinite(v).all() for v in ans.values())
                (dest/'retry.log').write_bytes(self.output)
                np.savez(dest/'accepted_flux.npz',**ans)
                save(dest/'audit.json',dict(index=current,original_maxpts=base,maxpts=budget,mode=self.mode,
                     original_sha256=sha(dest/'input_before.json'),accepted_sha256=sha(dest/'input_retry.json'),
                     same_physical_input=True,successful_retry=True))
                print('CUBATURE_RECOMPUTED',current,'same input, maxpts',budget,flush=True)
                return ans
            finally:
                plan['xpoint_base']['meta']['maxpts']=float(base)
if __name__=='__main__':
    assert sys.argv[1:]==['--cross-check']
    assert os.environ['CASE'].startswith('diagnostic_cubature_')
    root=D/'results'/'full19'/'failed_calls'
    inp=next(root.glob('2929_*/parameters.json'))
    plan=QuaLiKizPlan.from_json(str(inp))
    w=RetryChecked(14)
    try:
        output=w.evaluate(plan)
        for key,a in output.items():
            b=np.loadtxt(inp.parent/'replay/maxpts_20000000'/(key+'.dat'))
            assert np.array_equal(a,b)
        assert w.count==1 and plan['xpoint_base']['meta']['maxpts']==5e6
        retry=next((D/'results'/os.environ['CASE']/'quadrature_retry').glob('*/audit.json'))
        assert json.loads(retry.read_text())['successful_retry']
        # Original budget and mode must be restored on the next normal call.
        plan=QuaLiKizPlan.from_json(str(D/'config/probe0/parameters.json'))
        ans=w.evaluate(plan)
        with np.load(D/'config/probe0/results.npz') as ref:
            for key,v in ans.items():assert np.array_equal(v,ref[key][7:24])
        assert w.count==2 and w.mode==1
        print('CUBATURE_RETRY_TEST_OK',flush=True)
    finally:
        w.close()
