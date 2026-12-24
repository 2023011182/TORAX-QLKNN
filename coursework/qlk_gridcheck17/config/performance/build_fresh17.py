"""Select a fresh physical flux implementation without changing the discretization."""
from pathlib import Path
import os,ast,hashlib
from export_checked import D,sha
s=D/'src'
names=('advance','power_sweep','single')
for k in names:
    src=s/(k+'_plateau17.py')
    dst=s/(k+'_fresh17.py')
    old=src.read_text()
    a=old.replace('advance_plateau17.py','advance_fresh17.py').replace('power_sweep_plateau17','power_sweep_fresh17').replace('single_plateau17.py','single_fresh17.py')
    if k=='advance':
        assert a.count('from shared17 import SharedFlux')==1
        a=a.replace('from shared17 import SharedFlux','from fresh17 import FreshFlux')
        # Update only the provenance emitted by this new version, after setup.
        addition="""
_initialize=setup
def setup():
    assert root.name=='full17' and not (ec.D/'config/performance/use_peer_for_17.json').exists()
    assert p.outdir==root and not sys.flags.optimize
    known={z.name: z.stat().st_mtime_ns for z in root.glob('protocol_*.json')}
    result=_initialize()
    new=[z for z in root.glob('protocol_*.json') if z.name not in known or known[z.name]!=z.stat().st_mtime_ns]
    assert len(new)==1
    z=new[0]
    obj=json.loads(z.read_text())
    obj.update(driver='QuaLiKiz',actual_executable=p.w.binary,
               mpi_dispatch='14 MPI ranks, unmodified executable in a new process per call',
               radial_parallelism='One 17 face scan, all 16 wavenumbers. No interleaving or distribution.',
               quadrature_limit='20M, if exhausted recompute at 80M and compare with independent 160M at identical precision.')
    obj['code']['fresh17.py']=p.w.version
    obj['code']['../config/performance/build_fresh17.py']=ec.sha(ec.D/'config/performance/build_fresh17.py')
    ec.save(z,obj)
    print('OFFICIAL_FRESH_PROTOCOL',z.name,p.w.binary[:16],flush=True)
    return result
"""
        index=next(x.lineno-1 for x in ast.parse(a).body if isinstance(x,ast.FunctionDef) and x.name=='run')
        lines=a.splitlines(keepends=True)
        lines.insert(index,addition)
        a=''.join(lines)
        assert 'from fresh17 import FreshFlux as CubatureChecked' in a
    assert a!=old
    compile(a,str(dst),'exec')
    if dst.exists():assert dst.read_text()==a
    else:
        with dst.open('x')as f:f.write(a)
    print('FRESH_COMPONENT',k,sha(dst)[:12],flush=True)
