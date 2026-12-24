"""Select dyadic endpoints compatible with six significant digits and bound very small-step batches.
Applies only before initial launch of 17 MW or a separately named refined-case driver. All accepted data are immutable.
"""
from pathlib import Path
import ast,math,json,os,hashlib,sys
assert not sys.flags.optimize
D=Path(os.environ['D'])
src=D/'src'
cfg=D/'config/performance'
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def job(name,key):
    text=(src/name).read_text()
    assert sha(text)==key,name
    return text
def functions(s,f):return ast.dump(next(v for v in ast.parse(s).body if isinstance(v,ast.FunctionDef) and v.name==f))
def persist(name,source):
    p=src/name
    compile(source,name,'exec')
    if p.exists():assert p.read_text()==source
    else:
        with p.open('x') as out:out.write(source)
    print('CHECKED',name,sha(source))
width='width=next((w for w in (2.,1.,.5,.25,.125) if w/proposal<=13.5),.0625)'
note='Dyadic check intervals from 1/16 s up to 2 s. The minimum aligns every checkpoint with a six-significant-digit filename.'
for k in range(32,1280):
    last=k/16
    for proposal in (.0008,.0015,.0045,.005,.009,.012,.022,.035,.05,.087,.13,.2):
        bag={'proposal':proposal}
        exec(width,bag)
        w=bag['width']
        t=round((math.floor((last+1.e-8)/w)+1)*w,8)
        assert last<t<=min(80.,math.floor(last/2)*2+2)
        assert t==float(f'{t:g}') and t*16==int(t*16)
        assert w==.0625 or w/proposal<=13.5
print('DYADIC_CHECKPOINTS',1248*12)
if sys.argv[1:] == ['--refine-sd']:
    original=job('advance_paced.py','23b2be3ff802ddb512b9ebf563c163eff02e8eded4453b72821513abcc1a1b7e')
    old=next(line.strip() for line in original.splitlines() if line.strip().startswith('width='))
    b=original.replace(old,width).replace('Shorter adaptive verification intervals.',note)
    b=b.replace("'advance_paced.py','power_sweep_paced.py'", "'advance_paced.py','power_sweep_paced.py','advance_paced_sd2.py','power_sweep_paced_sd2.py','single_paced_sd2.py','../config/performance/sd_dyadic_bounds.py'")
    assert functions(b.replace(width,old),'run')==functions(original,'run')
    assert note in b and 'sd_dyadic_bounds.py' in b
    a=job('power_sweep_paced.py','b4aa768cd4ee750e5fbf5c6578b74265dac18ffe746bb175b74e228f523ece7e')
    c=a[:a.index('def main():')].replace('advance_paced.py','advance_paced_sd2.py')
    v=job('single_case.py','fa0e8120e38a80f914aad99af225f5059cbadfeac21fea715682b05e9ae1257a')
    w=v.replace('import power_sweep_paced as b','import power_sweep_paced_sd2 as b').replace('p in (17,19,21,23)','p in (21,23)')
    assert functions(w,'complete')==functions(v,'complete')
    assert functions(c.replace('advance_paced_sd2.py','advance_paced.py'),'run_case')==functions(a,'run_case')
    persist('advance_paced_sd2.py',b)
    persist('power_sweep_paced_sd2.py',c)
    persist('single_paced_sd2.py',w)
else:raise ValueError('Specify target')
