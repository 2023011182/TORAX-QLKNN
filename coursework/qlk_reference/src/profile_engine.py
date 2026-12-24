"""Measure unmodified full-contour executable for a committed state."""
from worker import *
import sys
out=D/'config/cpu_profile'
out.mkdir(exist_ok=True)
cmd=['mpifort','-O3','-fopenmp','-pg','-flto','-fdefault-real-8','-fdefault-double-8','-ffree-line-length-none','-cpp',
     '-I'+str(QLK.parent/'src'),'-I'+str(QLK.parent/'include/gcc-release-default-mpi'),str(D/'src/qlk_repeat.f90'),
     str(QLK.parent/'lib/libQLK-gcc-release-default-mpi.a'),'-o',str(out/'profile_engine')]
subprocess.run(cmd,cwd=out,check=True)
os.environ.update(DRIVER=str(out/'profile_engine'),GMON_OUT_PREFIX=str(out/'gmon'))
q=QuaLiKizPlan.from_json(str(D/'config/probe0/parameters.json'))
raw=np.load(D/'results/full20/call07273.npz')
for k in q['scan_dict']:q['scan_dict'][k]=raw[k][7:24].copy()
w=Worker(4)
try:
    v=w.evaluate(q,1)
    print('seconds',w.elapsed,'max delta',[np.max(abs(v[k]-raw[k][7:24])) for k in files],flush=True)
finally:w.close()
entries=list(out.glob('gmon.*'))
print('entries',len(entries))
if entries:
    with open(out/'profile.txt','w') as f:subprocess.run(['gprof','-p',str(out/'profile_engine'),*map(str,entries)],stdout=f,cwd=out,check=True)

