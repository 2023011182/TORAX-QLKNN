"""Add a repeat loop to the unmodified QuaLiKiz disk front end only."""
import os,subprocess,hashlib
from pathlib import Path
q=Path(os.environ['Q'])
d=Path(os.environ['D'])
s=(q/'src/qlk_standalone.f90').read_text()
def patch(old,new):
    global s
    assert s.count(old)==1,old
    s=s.replace(old,new)
patch('  INTEGER :: ierror, nproc, myrank, provided','  INTEGER :: ierror, nproc, myrank, provided, ticket, rc_job')
patch('  ! Begin time measurement',"""  do
    ticket=0
    if (myrank==0) then
       read(*,*,iostat=rc_job) ticket
       if (rc_job/=0) ticket=0
    endif
    call MPI_Bcast(ticket,1,MPI_INTEGER,0,mpi_comm_world,ierror)
    if (ticket<=0) exit
  ! Begin time measurement""")
patch('  ! MPI finalization',"""  if (myrank==0) then
      write(stdout,'(A,I0)') 'QLK_FINISHED_',ticket
      flush(stdout)
  endif
  enddo
  ! MPI finalization""")
out=d/'src/qlk_repeat.f90'
out.write_text(s)
lib=q/'lib/libQLK-gcc-release-default-mpi.a'
subprocess.run(['mpifort','-O3','-fopenmp','-fdefault-real-8','-fdefault-double-8',
 '-ffree-line-length-none','-cpp','-I'+str(q/'src'),'-I'+str(q/'include/gcc-release-default-mpi'),
 str(out),str(lib),'-o',str(d/'src/qlk_repeat')],check=True)
for f in [lib,out,d/'src/qlk_repeat']:
    print(f,hashlib.sha256(f.read_bytes()).hexdigest())

