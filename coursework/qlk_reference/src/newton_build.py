"""Tighten only the numerical stopping tolerance, retaining official physics and contour search."""
import os,subprocess,hashlib,re
from pathlib import Path
q=Path(os.environ['Q'])
d=Path(os.environ['D'])
trial=d/'config'/'tight_root'
trial.mkdir(exist_ok=True)
src=q/'src/calcroutines.f90'
s=src.read_text()
changes={'maxnerrint = maxnerr*Nex(p)/ne5':'maxnerrint = 5.d-6*Nex(p)/ne5',
         'maxnerrint = maxnerr2*Nex(p)/ne5':'maxnerrint = 5.d-6*Nex(p)/ne5'}
for a,b in changes.items():
    assert s.count(a)==2
    s=s.replace(a,b)
(trial/'calcroutines.f90').write_text(s)
lib=q/'lib/libQLK-gcc-release-default-mpi.a'
outfile=d/'src/qlk_tight'
subprocess.run(['mpifort','-O3','-fopenmp','-fno-strict-aliasing','-fdefault-real-8','-fdefault-double-8',
 '-ffree-line-length-none','-cpp','-I'+str(q/'src'),'-I'+str(q/'include/gcc-release-default-mpi'),
 str(trial/'calcroutines.f90'),str(d/'src/qlk_repeat.f90'),str(lib),'-o',str(outfile)],check=True,cwd=trial)
for f in [src,trial/'calcroutines.f90',outfile]:
    print(f,hashlib.sha256(f.read_bytes()).hexdigest())

