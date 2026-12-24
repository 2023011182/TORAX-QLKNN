import sys,os,inspect,numpy as np,json,time
from pathlib import Path
assert os.environ['CASE'].startswith('sensitivity_') and not sys.flags.optimize
power=int(os.environ['MW'])
assert 17<=power<=23
from export_checked import D,read,sha
src=D/f'results/full{power}'
test=D/'results'/os.environ['CASE']
assert not test.exists() and test.parent.resolve()==src.parent.resolve()
import advance_plateau_sd as a
from partner17 import files,build,sig
from absl import flags
if not flags.FLAGS.is_parsed():flags.FLAGS([sys.argv[0]])
assert a.p.outdir.resolve()==test.resolve()
print('ISOLATED',power,test.name,flush=True)
setup=a.setup()
w=a.p.w
print('INITIALIZED',type(w).__name__,type(setup).__name__,w.count,flush=True)
try:
    print('SETUP_SHAPE',list(setup.keys()) if isinstance(setup,dict) else type(setup).__name__,flush=True)
    data=read(src/'interval_6.pkl')['half']
    base=data[-2]
    print('PROFILES',[(type(v).__name__,v.shape) for v in a.p.profiles(data[-1][0])])
    print('NT',len(a.jaxify(base)),flush=True)
    x=a.one(a.jaxify(base),6.,'half','sensitivity')
    print('ONE_SHAPE',type(x).__name__,len(x),w.count)
    print('RUN_OK',float(x[0].t))
finally:w.close()
