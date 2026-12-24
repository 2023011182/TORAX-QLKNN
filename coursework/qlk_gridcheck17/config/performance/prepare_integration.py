"""Freeze a new, separately named batch driver. No existing scripts or results are overwritten.
The QLK Fortran physics library, solver, h/h/2 comparison and thresholds are unchanged.
"""
from pathlib import Path
import hashlib,json,os,ast,math,sys,subprocess
D=Path(os.environ['D'])
src=D/'src'
perf=D/'config/performance'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def original(name,sig):
    path=src/name
    assert sha(path)==sig, (name,sha(path))
    return path.read_text()
def replace(s,a,b):
    if s.count(a)!=1:raise ValueError((a,s.count(a)))
    return s.replace(a,b)
def write_new(name,s):
    compile(s,name,'exec')
    p=src/name
    if p.exists():assert p.read_text()==s,name
    else:
        with p.open('x') as f:f.write(s)
    print('Checked',p.name,sha(p),flush=True)
def code(s,f):
    return ast.dump(next(q for q in ast.parse(s).body if isinstance(q,ast.FunctionDef) and q.name==f))
orig=original('advance_retry.py','5064c8e60e500da99b251033991fe1f7dbef120d9df9650daad035706d33f49c')
batch=original('power_sweep_retry.py','3a033b0d7ee8da90eee88d621ef97e249e77cfa21e3030aa033d8f8353f7ce3b')
for p,h in json.loads((perf/'build.json').read_text())['sha256'].items():assert sha(Path(p))==h
test=json.loads((perf/'timing_qlk_yield.json').read_text())
assert len(test['measurements'])==4 and all(x['all_fluxes_exact'] for x in test['measurements'])
assert test['cpu_ratio']<.98 and test['wall_ratio']<1
s=orig
st=next(q for q in s.splitlines() if q.startswith('S0='))
startup=[(.002,5),(.0032,2),(.006,4),(.014,8),(.02,4),(.03,5),(.062,14),(.076,5),(.126,12),(.25,20),(.32,8),(.5,18),(1.,40),(1.5,32),(2.,28)]
s=replace(s,st,'S0='+repr(startup))
s=replace(s,"    p.w=CubatureChecked(cores)", """    perf=D/'config/performance'
    dep=json.loads((perf/'build.json').read_text())
    for fn,digest in dep['sha256'].items():assert ec.sha(Path(fn))==digest
    assert cores==14 and not sys.flags.optimize
    assert 'DRIVER' not in os.environ
    os.environ['DRIVER']=str(perf/'qlk_yield')
    p.w=CubatureChecked(cores)""")
s=replace(s,"driver='qlk_repeat',all_spectra_from_scratch=True","""driver='qlk_yield',all_spectra_from_scratch=True,
              mpi_dispatch='Fortran PMPI_Test releases the dispatcher CPU after 14 unsuccessful polls. Original 14-rank physics library and input parameters.',
              step_planning='Shorter adaptive verification intervals. Ratio up to 1.5, same strict 1% comparison and 1e-8 residual.',
              actual_executable=ec.sha(perf/'qlk_yield'),""".rstrip(','))
s=replace(s,"'advance_retry.py','retry_cubature.py'","""'advance_retry.py','advance_paced.py','power_sweep_paced.py','cross_power_paced.py',
              '../config/performance/qlk_yield','../config/performance/yield_idle.f90',
              '../config/performance/build_yield.py','../config/performance/build.json',
              '../config/performance/timing_qlk_yield.json','retry_cubature.py'""")
s=replace(s,"if os.environ.get('DRIVER','qlk_repeat')!='qlk_repeat':raise ValueError('unexpected engine')","assert os.environ['DRIVER']==str(perf/'qlk_yield')")
s=replace(s,"width=.25 if proposal<.021 else (.5 if proposal<.05 else (1. if proposal<.11 else 2.))","""# Short, dyadically aligned verification intervals bound lost work on rejection.
            width=next((w for w in (.0625,.125,.25,.5,1.) if w/proposal<=13.5),2.)""")
for name in ('one','record','evolve','jaxify'):assert code(s,name)==code(orig,name)
# Every statement involving physics, residual checks, paired advances, reject, save and restart is identical.
anchor="            target=min(limit,round("
assert s[s.index(anchor):]==orig[orig.index(anchor):]
assert s[s.index('    cfg=config(power)'):s.index('    meta=dict(')]==orig[orig.index('    cfg=config(power)'):orig.index('    meta=dict(')]
def trace(plan):
    t,h,n=0.,None,0
    for end,count in plan:
        if h:count=max(count,math.ceil((end-t)/(1.5*h)-1.e-8))
        hh=(end-t)/count
        assert hh>0 and (not h or hh/h<=1.5+1.e-9)
        n+=count
        h,t=hh,end
    assert t==2
    return n
print('startup steps proposed',trace(ast.literal_eval(st[3:])),trace(startup))
assert set([.25,1.5,2.])<=set(t for t,n in startup)
for t in [j/16 for j in range(32,1280)]:
    for h in [.00075,.0025,.006,.01,.016,.025,.03,.05,.06,.078,.1,.15,.19,.2]:
        w=next((w for w in (.0625,.125,.25,.5,1.) if w/h<=13.5),2.)
        u=min(80.,round((math.floor((t+1.e-8)/w)+1)*w,8))
        assert t<u and float('%g'%u)==u and u<=(math.floor(t/2)+1)*2
write_new('advance_paced.py',s)

