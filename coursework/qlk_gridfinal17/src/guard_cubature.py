"""Reject explicit cubature nonconvergence and retain the failed input.
No change to the numerical model, MPI binary, plan or successful flux outputs.
"""
from worker import Worker
from pathlib import Path
import os,time,shutil,json
class CubatureChecked(Worker):
    def evidence(self,reason,txt):
        where=Path(os.environ['D'])/'results'/os.environ['CASE']/'failed_calls'/f'{self.count}_{time.time_ns()}'
        where.mkdir(parents=True)
        fp=self.root/'parameters.json'
        if fp.exists():shutil.copy2(fp,where/'parameters.json')
        (where/'failure.log').write_bytes(txt)
        print('INVALID_SPECTRUM',self.count,reason,where,flush=True)
    def evaluate(self,plan,maxruns=1):
        try:
            value=super().evaluate(plan,maxruns)
        except Exception as e:
            self.evidence(type(e).__name__,str(e).encode())
            raise
        raw=self.output.lower()
        if any(term in raw for term in (b'exceeds maxeval',b'integral is still not converged',b'hcubature ifail_cub',b'error stop')):
            self.evidence('integration error',self.output)
            raise ArithmeticError('QuaLiKiz reported an internal integration failure')
        return value
