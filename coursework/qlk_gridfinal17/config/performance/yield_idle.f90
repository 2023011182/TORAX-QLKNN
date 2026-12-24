subroutine mpi_test(request, flag, status, ierr)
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
