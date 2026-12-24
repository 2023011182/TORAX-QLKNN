"""Separate benchmark build. Reuse only bit-identical elementary function inputs.
No approximation to fluxes, any state, any wave number or any root search.
"""
from pathlib import Path
import os,subprocess,hashlib
d=Path(os.environ['D'])
q=Path(os.environ['Q'])
b=d/'config/exact_memo'
b.mkdir(exist_ok=True,parents=True)
s=(q/'src/dispfuncs.f90').read_text()
s=s.replace('    !COEFFICIENTS TO USE FOR N=16',"""    integer(kind=8), save :: k1(2)=0,k2(2)=0
    integer(kind=8) :: now(2)
    complex(kind=DBL), save :: v1=0,v2=0
    logical, save :: have1=.false.,have2=.false.
!$omp threadprivate(k1,k2,v1,v2,have1,have2)
    now=transfer(Z,now)
    if (have2 .and. all(now==k2)) then
      wofzweid=v2
      weidcount=weidcount+1
      return
    endif
    if (have1 .and. all(now==k1)) then
      wofzweid=v1
      weidcount=weidcount+1
      return
    endif
    !COEFFICIENTS TO USE FOR N=16""").replace('    wofzweid=Zout','''    wofzweid=Zout
    k2=k1
    v2=v1
    have2=have1
    k1=now
    v1=Zout
    have1=.true.''')
assert 'have1=.true.' in s and 'now=transfer' in s
(b/'dispfuncs.f90').write_text(s)
s=(q/'src/trapints.f90').read_text()
assert s.count('      Kg = ceik(ya)')==2
s=s.replace('      Kg = ceik(ya)','').replace('      Eg = ceie(ya)','')
pos=s.index('    k2 = kk * kk')
s=s[:pos]+"""    integer(kind=8),save :: keys(0:1023)=0
    real(kind=DBL),save :: store_kg(0:1023),store_eg(0:1023)
    logical,save :: valid(0:1023)=.false.
    integer :: hh
    integer(kind=8) :: exact
!$omp threadprivate(keys,store_kg,store_eg,valid)
"""+s[pos:]
pos=s.index('    IF (nion > 0) THEN')
s=s[:pos]+"""    exact=transfer(ya,exact)
    hh=int(iand(ieor(ishft(exact,-42),ishft(exact,-27)),1023_8))
    if(valid(hh).and.keys(hh)==exact)then
       Kg=store_kg(hh)
       Eg=store_eg(hh)
    else
       Kg=ceik(ya)
       Eg=ceie(ya)
       keys(hh)=exact
       store_kg(hh)=Kg
       store_eg(hh)=Eg
       valid(hh)=.true.
    endif
"""+s[pos:]
assert s.count('ceie(ya)')==1 and s.count('ceik(ya)')==1
(b/'trapints.f90').write_text(s)
flags=['mpifort','-march=native','-O3','-flto=2','-fopenmp','-fno-strict-aliasing','-fdefault-real-8','-fdefault-double-8','-ffree-line-length-none','-cpp','-I'+str(q/'src'),'-I'+str(q/'include/gcc-release-default-mpi')]
out=d/'src/qlk_memo'
subprocess.run(flags+[str(b/'dispfuncs.f90'),str(b/'trapints.f90'),str(d/'src/qlk_repeat.f90'),str(q/'lib/libQLK-gcc-release-default-mpi.a'),'-o',str(out)],cwd=b,check=True)
print('BUILT',hashlib.sha256(out.read_bytes()).hexdigest())
