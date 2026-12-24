"""Only use the standard PMPI interface to yield the dispatcher's CPU while idle.
All Fortran spectra, physics, tolerances, grids and sequential calls remain unchanged.
"""
from pathlib import Path
import os,subprocess,hashlib,json
d=Path(os.environ['D'])
q=Path(os.environ['Q'])
b=d/'config/performance'
f=b/'yield_idle.f90'
f.write_text("""subroutine mpi_test(request, flag, status, ierr)
  use mpi, only: pmpi_test, mpi_status_size, MPI_SUCCESS
  use iso_c_binding, only: c_int
  implicit none
  integer :: request, status(MPI_STATUS_SIZE), ierr
  logical :: flag
  integer,save :: no_work=0
!$omp threadprivate(no_work)
  integer(c_int) :: rc
  interface
    integer(c_int) function usleep(us) bind(c,name="usleep")
      use iso_c_binding, only: c_int
      integer(c_int),value :: us
    end function
  end interface
  call PMPI_Test(request, flag, status, ierr)
  if (ierr /= MPI_SUCCESS .or. flag) then
     no_work = 0
  else
     no_work = no_work + 1
     if(no_work>=14)then
       rc=usleep(65_c_int)
       no_work=0
     endif
  endif
end subroutine
""")
lib=q/'lib/libQLK-gcc-release-default-mpi.a'
driver=d/'src/qlk_repeat.f90'
exe=b/'qlk_yield'
assert not exe.exists()
cmd=['mpifort','-O2','-fopenmp','-fno-lto','-c',str(f),'-o',str(b/'yield_idle.o')]
subprocess.run(cmd,cwd=b,check=True)
link=['mpifort','-O3','-fopenmp','-fdefault-real-8','-fdefault-double-8',
 '-ffree-line-length-none','-cpp','-I'+str(q/'src'),'-I'+str(q/'include/gcc-release-default-mpi'),
 str(driver),str(lib),str(b/'yield_idle.o'),'-o',str(exe)]
subprocess.run(link,check=True,cwd=b)
meta=dict(compile=cmd,link=link,sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [lib,driver,d/'src/qlk_repeat',f,b/'yield_idle.o',exe]})
(b/'build.json').write_text(json.dumps(meta,indent=1))
print('BUILD_DONE',meta['sha256'][str(exe)],flush=True)
