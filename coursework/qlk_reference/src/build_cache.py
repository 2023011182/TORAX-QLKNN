"""Build separate exact-cache driver with identical upstream compilation flags."""
import os,subprocess,hashlib
from pathlib import Path
D=Path(os.environ['D'])
q=Path(os.environ['Q'])
b=D/'config/exact_memo'
flags=['mpifort','-march=native','-O2','-Wall','-fPIC','-fopenmp','-flto','-fdefault-real-8','-fdefault-double-8','-ffree-line-length-256','-cpp','-I'+str(q/'src'),'-I'+str(q/'include/gcc-release-default-mpi')]
for name in ('dispfuncs','trapints'):
    subprocess.run(flags+['-c',str(b/(name+'.f90')),'-o',name+'.o'],cwd=b,check=True)
out=D/'src/qlk_cache'
subprocess.run(['mpifort','-O3','-fopenmp','-fdefault-real-8','-fdefault-double-8',
 '-ffree-line-length-none','-cpp','-I'+str(q/'src'),'-I'+str(q/'include/gcc-release-default-mpi'),
 str(D/'src/qlk_repeat.f90'),'dispfuncs.o','trapints.o',str(q/'lib/libQLK-gcc-release-default-mpi.a'),'-o',str(out)],cwd=b,check=True)
print('BUILT',hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
exec(compile((D/'src/verify_speed.py').read_text(),str(D/'src/verify_speed.py'),'exec'))
