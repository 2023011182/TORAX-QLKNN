"""Build an optional 23 MW solver using the verified two-node dispatch.
No modification to the timestepper, convergence criterion, physics or previous calculations."""
import os,sys,hashlib,ast,json,shutil
from pathlib import Path
assert not sys.flags.optimize
D=Path(os.environ['D'])
S=D/'src'
P=D/'config/performance'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def load(name,dig):
    t=S/(name+'.py')
    assert sha(t)==dig
    return t.read_text()
def save(name,txt):
    t=S/(name+'.py')
    compile(txt,str(t),'exec')
    if t.exists():assert t.read_text()==txt
    else:
        with t.open('x') as f:f.write(txt)
    print('VALIDATED_MODULE',name,sha(t))
def func(txt,n):
    return ast.dump(next(v for v in ast.parse(txt).body if isinstance(v,ast.FunctionDef) and v.name==n))
def rep(txt,x,y):
    assert txt.count(x)==1
    return txt.replace(x,y)
entry=D/'results/full23/node_pairs/afd5b3c0a43696f6f1b8eab9'
ver=json.loads((entry/'verification.json').read_text())
assert json.loads((entry/'closed').read_text())['n']==4
assert len(ver['tests'])==4 and all(not any(x['comparison']) and not any(x['flags']) for x in ver['tests'])
assert ver['pair']==sha(S/'sd_pair.py') and ver['audit']==sha(S/'validate_peers23.py')
assert ver['version']['script']==sha(S/'partner17.py')
assert ver['version']['spectrum_driver']==sha(P/'qlk_yield')
assert ver['version']['qlk']==sha(D.parent/'vendor/QuaLiKiz/QuaLiKiz')
assert ver['version']['library']==sha(D.parent/'vendor/QuaLiKiz/lib/libQLK-gcc-release-default-mpi.a')
assert ver['version']['parameters']==sha(D/'config/probe0/parameters.json')
load('sd_pair','8a6e7c9fd6392899aae002fca95192805f11b331f473698b2042785d8b830618')
load('partner17','24489cc55272f2600e17bad77fb2117b29d29815b332ea8dac4cba20d948ec38')
load('validate_peers23','93d4397885fb58c8d9bd05b590ebe272d7bedd5c40cb134fd6ee165e8fc32a3d')
m=load('shared17','3b656ae38db4929a3c6cd433b9e0c0ce2ce22be7c6edc9acac009c95613aaebf')
for k,v in [('17 MW optional','23 MW optional'),('from links17 import','from sd_pair import'),('use_peer_for_17','use_peer_for_23'),("start['power']==17 and len(start['peers']) in (1,2)","start['power']==23 and len(start['peers'])==1")]:
    m=rep(m,k,v)
assert m.count('full17')==2
save('shared23',m.replace('full17','full23'))
a=load('advance_plateau_sd','1729d6f282e15e685a257ace50fc493725b051bd868f2c37bab2584112ecba5f')
b=load('power_sweep_plateau_sd','1b675eec401402a7969aecdeff6413678e3c40369e0daf1e9250eb5f7b75557c')
c=load('single_plateau_sd','d1b8d39118eb6b78a984f96162ab9506ac97c99701b0b21ba9532722c3a3dab9')
v=rep(a,'from retry_cubature import RetryChecked as CubatureChecked','from shared23 import SharedFlux as CubatureChecked')
v=rep(v,"driver='qlk_yield',all_spectra_from_scratch=True,","driver='qlk_yield',all_spectra_from_scratch=True,radial_parallelism='23 MW: optional alternating 9+8 faces with the idle 21 MW host. Unpartitioned controls and recomputation on warning. See radial_work.jsonl.',")
v=rep(v,"'../config/performance/restore_growth.py'", "'../config/performance/restore_growth.py','partner17.py','shared17.py','sd_pair.py','validate_peers23.py','shared23.py','advance_dual23.py','power_sweep_dual23.py','single_dual23.py','../config/performance/build_dual23.py'")
for k in ['one','evolve','record','run']:assert func(a,k)==func(v,k)
save('advance_dual23',v)
save('power_sweep_dual23',rep(b,'advance_plateau_sd.py','advance_dual23.py'))
c=rep(c,'import power_sweep_plateau_sd as b','import power_sweep_dual23 as b')
c=rep(c,'assert p in (21,23) and not sys.flags.optimize','assert p==23 and not sys.flags.optimize')
save('single_dual23',c)
print('SAME_SOLVER_AND_QA_VERIFIED')
