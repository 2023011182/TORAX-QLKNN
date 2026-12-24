import sys,os,inspect,numpy as np,json,time
from pathlib import Path
assert os.environ['CASE'].startswith('sensitivity_') and not sys.flags.optimize
power=int(os.environ['MW'])
assert 17<=power<=23
from export_checked import D,read,sha
src=D/f'results/full{power}'
test=D/'results'/os.environ['CASE']
assert not test.exists() and test.parent.resolve()==src.parent.resolve()
import pilot
def protect(event,args):
    if event=='open':
        f,m,g=args
        if isinstance(f,(str,bytes)) and (g & (os.O_RDWR|os.O_WRONLY|os.O_APPEND|os.O_CREAT|os.O_TRUNC)):
            r=Path(os.fsdecode(f)).resolve()
            if src.resolve() in r.parents:raise PermissionError('Production records read only')
sys.addaudithook(protect)
test.mkdir(exist_ok=False)
pilot.outdir=test/src.name
import advance_plateau_sd as a
from partner17 import files,build,sig
from absl import flags
if not flags.FLAGS.is_parsed():flags.FLAGS([sys.argv[0]])
assert a.p.outdir.resolve()==(test/src.name).resolve() and a.root.resolve()==(test/src.name).resolve()
print('ISOLATED',power,test.name,flush=True)
setup=a.setup()
w=a.p.w
print('INITIALIZED',type(w).__name__,type(setup).__name__,w.count,flush=True)
try:
    print('SETUP_SHAPE',list(setup.keys()) if isinstance(setup,dict) else type(setup).__name__,flush=True)
    data=read(src/'interval_6.pkl')['half']
    base=data[-2]
    print('PROFILES',[(type(v).__name__,v.shape) for v in a.p.profiles(data[-1][0])])
    print('NT',len(setup),len(a.jaxify(base[:3])),flush=True)
    x=a.one(a.jaxify(base[:3]),6.,'half','sensitivity')
    print('ONE_SHAPE',type(x).__name__,len(x),w.count)
    print('RUN_OK',type(x[0]).__name__,len(x), [type(a).__name__ for a in x])
finally:w.close()
