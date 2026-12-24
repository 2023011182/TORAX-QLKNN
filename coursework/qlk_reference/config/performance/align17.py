"""Before the first 17 MW state only, allow growth of the adaptive time step.
Short aligned verification intervals limit rejected work. No change to any
physics kernel, formula, time-error tolerance, accepted result or power split.
"""
from pathlib import Path
import os,hashlib,math,ast,json
D=Path(os.environ['D'])
src=D/'src/advance17.py'
cfg=D/'config/performance'
orig=cfg/'advance17_planner_original.txt'
assert not (D/'results/full17').exists() and not (D/'logs/full17.log').exists()
def sha(data):return hashlib.sha256(data.encode()).hexdigest()
key='9440554e61af52c42bf7ccd30b13d9b670c92fc8f303cc670b524917336216f5'
a=(orig if orig.exists() else src).read_text()
assert sha(a)==key
old='width=next((w for w in (.0625,.125,.25,.5,1.) if w/proposal<=13.5),2.)'
new='width=next((w for w in (2.,1.,.5,.25,.125,.0625,.03125,.015625,.0078125) if w/proposal<=13.5),.00390625)'
assert a.count(old)==1 and a.count("'../config/performance/freeze17.py'")==1
b=a.replace(old,new)
b=b.replace('Shorter adaptive verification intervals.', 'Dyadic verification windows. Use the widest window with width divided by the proposed time step at most 13.5 (floor 1/256 s).')
b=b.replace("'../config/performance/freeze17.py'", "'../config/performance/freeze17.py','../config/performance/align17.py','../config/performance/advance17_planner_original.txt'")
def astfun(code,func):
    return ast.dump(next(x for x in ast.parse(code).body if isinstance(x,ast.FunctionDef) and x.name==func))
assert astfun(a,'run')==astfun(b.replace(new,old),'run')
for f in ('one','evolve','record'):assert astfun(a,f)==astfun(b,f)
compile(b,str(src),'exec')
def path(expr,proposal,last,h):
    ns={'proposal':proposal}
    exec(expr,ns)
    width=ns['width']
    target=min(80.,round((math.floor((last+1.e-8)/width)+1)*width,8))
    count=max(1,round((target-last)/proposal),math.ceil((target-last)/(h*1.5)-1e-8))
    return target,count,(target-last)/count
# Decide from synthetic controller inputs only. No observed physical data enter a state.
print('Proposed growth from h=1/32',path(old,1.33/32,8,1/32),path(new,1.33/32,8,1/32))
assert path(old,1.33/32,8,1/32)[2]==1/32<path(new,1.33/32,8,1/32)[2]
for l in [2.,2.0078125,2.125,4.75,12.,18.5,33.25,40.5,51.0625,75.5,79.9375]:
    for j in range(200):
        h=.00075*(.2/.00075)**(j/199.)
        for f in [.75,.88,1.,1.23,1.33]:
            t,n,dt=path(new,min(.2,f*h),l,h)
            assert l<t<=math.floor(l/2)*2+2 and n>0 and dt>0 and dt<=h*1.500000001
            assert n<=14,(l,h,f,n)
print('11000 time-window checks passed')
assert src.read_text() in [a,b]
if src.read_text()==a and '--apply' in __import__('sys').argv:
    if not orig.exists():
        with orig.open('x') as f:f.write(a)
    temp=src.with_suffix('.staged')
    with temp.open('x') as f:f.write(b)
    assert not (D/'results/full17').exists() and not (D/'logs/full17.log').exists() and sha(src.read_text())==key
    temp.replace(src)
    assert sha(src.read_text())==sha(b)
    print('SELECTOR_VERIFIED',sha(b))
