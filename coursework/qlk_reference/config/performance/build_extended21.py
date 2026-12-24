"""Derive the 21 MW guarded integrator after checking an actual input."""
from pathlib import Path
import sys,os,json,hashlib,ast
assert not sys.flags.optimize
S=Path(os.environ['D'])/'src'
D=S.parent
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
def src(n,h):
    p=S/(n+'.py')
    assert sha(p)==h
    return p.read_text()
def put(n,s):
    p=S/(n+'.py')
    compile(s,str(p),'exec')
    if p.exists():assert p.read_text()==s
    else:
        with p.open('x') as f:f.write(s)
    print('PIN',n,sha(p))
def replace(txt,k,v):
    assert txt.count(k)==1
    return txt.replace(k,v)
def stat(a,k):return ast.dump(next(n for n in ast.parse(a).body if isinstance(n,ast.FunctionDef) and n.name==k))
assert 'RECOVERY_AND_NEXT_INPUT_OK' in (D/'logs/high21_verify.log').read_text()
src('extended21','68234fd0d29a30ea5b24f361615affc700dab73dc1b5217895c7a01dc46f4e35')
a=src('advance_plateau_sd','1729d6f282e15e685a257ace50fc493725b051bd868f2c37bab2584112ecba5f')
b=src('power_sweep_plateau_sd','1b675eec401402a7969aecdeff6413678e3c40369e0daf1e9250eb5f7b75557c')
c=src('single_plateau_sd','d1b8d39118eb6b78a984f96162ab9506ac97c99701b0b21ba9532722c3a3dab9')
v=replace(a,'from retry_cubature import RetryChecked as CubatureChecked','from extended21 import RetryHigh as CubatureChecked')
v=replace(v,"driver='qlk_yield',all_spectra_from_scratch=True,","driver='qlk_yield',all_spectra_from_scratch=True,quadrature_work='On 5M and 20M failures only, use 80M and require agreement with the 160M standalone check on the same input. Fixed tolerances.',")
v=replace(v,"'../config/performance/restore_growth.py'","'../config/performance/restore_growth.py','extended21.py','advance_extended21.py','power_sweep_extended21.py','single_extended21.py','../config/performance/build_extended21.py'")
for k in ('one','run','record','evolve'):assert stat(v,k)==stat(a,k)
put('advance_extended21',v)
put('power_sweep_extended21',replace(b,'advance_plateau_sd.py','advance_extended21.py'))
c=replace(c,'import power_sweep_plateau_sd as b','import power_sweep_extended21 as b')
c=replace(c,'assert p in (21,23) and not sys.flags.optimize','assert p==21 and not sys.flags.optimize')
put('single_extended21',c)
print('TIME_INTEGRATOR_UNCHANGED')
