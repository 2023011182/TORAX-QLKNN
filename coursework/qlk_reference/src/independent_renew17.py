import sys,os,inspect,numpy as np,json,time
from pathlib import Path
assert os.environ['CASE'].startswith('sensitivity_') and not sys.flags.optimize
power=int(os.environ['MW'])
assert 17<=power<=23
from export_checked import D,read,sha
import subprocess
src=D/'results'/'independent_replay'/f'thirdgrid{power}'
assert sha(src/'SHA256SUMS')==sys.argv[1]
subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=src,check=True)
test=D/'results'/os.environ['CASE']
assert not test.exists() and test.parent.resolve()==(D/'results').resolve()
import pilot
def protect(event,args):
    if event=='open':
        f,m,g=args
        if isinstance(f,(str,bytes)) and (g & (os.O_RDWR|os.O_WRONLY|os.O_APPEND|os.O_CREAT|os.O_TRUNC)):
            r=Path(os.fsdecode(f)).resolve()
            if src.resolve() in r.parents:raise PermissionError('Production records read only')
sys.addaudithook(protect)
test.mkdir(exist_ok=False)
pilot.outdir=test/f'full{power}'
import advance_plateau_sd as a
from partner17 import files,build,sig
from absl import flags
if not flags.FLAGS.is_parsed():flags.FLAGS([sys.argv[0]])
assert a.p.outdir.resolve()==(test/f'full{power}').resolve() and a.root.resolve()==(test/f'full{power}').resolve()
print('ISOLATED',power,test.name,flush=True)
setup=a.setup()
w=a.p.w
print('INITIALIZED',type(w).__name__,type(setup).__name__,w.count,flush=True)
assert json.loads((src/'cfg.json').read_text())==json.loads((a.root/'cfg.json').read_text())
def loadstate(sec):
    f=src/('interval_%g.pkl'%sec)
    assert f.is_file()
    return read(f)['half']
def measure(x,y):
    wgt=np.diff(np.asarray(y[0].geometry.volume_face))
    assert np.min(wgt)>0 and wgt.shape==(25,)
    aa,bb=np.array(a.p.profiles(x[0])),np.array(a.p.profiles(y[0]))
    assert aa.shape==bb.shape==(3,25) and np.isfinite(aa).all() and np.min(aa)>0
    return [float(v) for v in 100.*np.sqrt(np.sum((aa-bb)**2*wgt,axis=1)/np.sum(bb**2*wgt,axis=1))]
def relative(x,y):
    return max(float(np.max(abs(x[k]-y[k]) / np.maximum(1.,np.abs(y[k])))) for k in y)
from worker import QLK,rg
from extended21 import checklog
import tempfile
w.close()
def evaluate_cold(plan,maxruns=1):
    assert maxruns==1
    tic=time.monotonic()
    m=plan['xpoint_base']['meta']
    m.update(simple_mpi_only=False,maxruns=1,verbose=False)
    assert m['maxpts']==5000000.
    m['maxpts']=20000000.
    try:
        with tempfile.TemporaryDirectory(dir='/dev/shm')as temp:
            q=rg.qrun.QuaLiKizRun(parent_dir=temp,binaryrelpath=str(QLK),name='grid',qualikiz_plan=plan,verbose=False)
            q.prepare()
            q.generate_input()
            work=Path(temp)/'grid'
            p=subprocess.run(['mpirun','--bind-to','none','--mca','mpi_yield_when_idle','1','-np','14',str(QLK)],cwd=work,capture_output=True,timeout=450)
            w.output=p.stdout+p.stderr
            flag=checklog(w.output)
            if p.returncode!=0 or flag:
                (test/'warning.log').write_bytes(w.output)
                raise ArithmeticError((w.count,flag,p.returncode))
            out={k:np.loadtxt(work/'output'/(k+'.dat')) for k in files}
            assert all(np.isfinite(y).all()for y in out.values())
            w.elapsed=time.monotonic()-tic
            w.mode=1
            w.count+=1
            return out
    finally:m['maxpts']=5000000.
a.alg.cache.clear()
w.evaluate=evaluate_cold
initial=loadstate(69)[-1]
# Advance from the identical physical history independently, no time interpolation.
assert float(initial[0].t)==69 and power==17
past=a.jaxify(initial[:3])
states=[]
res=[]
t=np.arange(1,513,dtype=np.float64)/256.+69.
vol=np.diff(np.asarray(initial[0].geometry.volume_face))
assert np.min(vol)>0
count=0
for tt in t:
    ans=a.one(past,float(tt),'half','refined_validation_69')
    norm=float(np.max(abs(np.asarray(ans[-1]['res']))))
    assert ans[-1]['positive'] and np.isfinite(norm)and norm<=1.e-8 and float(ans[0].t)==tt
    past=ans[:3]
    y=np.array(a.p.profiles(ans[0]))
    assert y.shape==(3,25)and np.min(y)>0 and np.isfinite(y).all()
    res.append(norm)
    states.append(y)
    count+=1
    if count%32==0 or count==1:
        print('FINE_STEP',count,float(tt),max(res),flush=True)
        if count%64==0:
            np.savez(test/f'profiles_{count}.npz',profiles=np.stack(states),t=t[:count],h=1./256,vol=vol,res=np.array(res))
            import pickle,jax
            with (test/f'backup_{count}.pkl').open('xb')as f:pickle.dump(jax.device_get(past),f)
details=dict(power=power,start=69,end=71,n=count,dt_s=1./256,max_res=max(res),method_sha256=sha(Path(__file__)),direct_sha=sha(QLK),
             start_history=sha(src/'interval_69.pkl'),data_sha=sha(test/'profiles_512.npz'))
with (test/'independent_fine.json').open('x')as f:json.dump(details,f,allow_nan=False,indent=2)
print('FINE_RUN_DONE',count,max(res),flush=True)
