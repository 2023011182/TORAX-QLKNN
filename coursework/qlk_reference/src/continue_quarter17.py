import sys,os,inspect,numpy as np,json,time
from pathlib import Path
assert os.environ['CASE'].startswith('sensitivity_') and not sys.flags.optimize
power=int(os.environ['MW'])
assert 17<=power<=23
from export_checked import D,read,sha
import subprocess
src=D/'results'/'independent_replay'/f'finalquarter{power}'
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
from partner17 import files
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
prefix=D/'results/sensitivity_fine1701'
prev=prefix/'backup_448.pkl'
data=prefix/'profiles_448.npz'
assert sha(prev)==sys.argv[2] and sha(data)==sys.argv[3]
initial=read(prev)
assert isinstance(initial,tuple) and len(initial)==3 and initial[0].t==70.75
with np.load(data,allow_pickle=False) as pf:
    assert pf['t'][-1]==70.75 and len(pf['profiles'])==448
    assert np.array_equal(pf['profiles'][-1],np.array(a.p.profiles(initial[0])))
checks=sorted([json.loads(f.read_text()) for f in src.glob("check_*.json")if 70.75<float(f.stem[6:])<=71],key=lambda x:x['t'])
assert checks[0]['t0']==70.75 and checks[-1]['t']==71 and all(c['passed'] for c in checks)
expected=[s for c in checks for s in loadstate(c["t"])]
assert len(expected)==sum(c['half'] for c in checks) and initial[0].t==70.75 and expected[-1][0].t==71
past=a.jaxify(initial[:3])
steps=[]
trajectory=[]
k=0
for ref in expected:
    t0=float(past[0].t)
    t1=float(ref[0].t)
    assert t0<t1
    for target in ((t0+t1)/2,t1):
        z=a.one(past,target,'half','independent_quarter')
        res=float(np.max(abs(np.asarray(z[-1]['res']))))
        assert float(z[0].t)==target and z[-1]['positive'] and np.isfinite(res) and res<=1.e-8
        past=z[:3]
        steps.append(dict(t=target,h=target-float(t0),res=res))
        t0=target
        trajectory.append(np.asarray(a.p.profiles(z[0])))
        k+=1
    delta=measure(ref,z)
    steps[-1]['compared_pct']=delta
    if k%10==0 or k in (2,2*len(expected)):print('HALVED_AGAIN',k,t1,np.round(delta,6),flush=True)
v=np.stack([a['compared_pct']for a in steps if 'compared_pct'in a])
assert v.shape==(len(expected),3) and len(steps)==2*len(expected)
np.savez(test/'refined_states.npz',profiles=np.array(trajectory),time=np.array([d['t'] for d in steps]))
report=dict(power=17,start=70.75,end=71,check='conditional on the fine state and BDF history at 69 s. Continue the independent solution from 70.75 s on the bisected actual fine mesh to 71 s',
            initial_state_sha=sha(prev),prior_profiles_sha=sha(data),manifest=sha(src/'SHA256SUMS'),binary_sha256=sha(QLK),
            method_sha256=sha(Path(__file__)),data=sha(test/'refined_states.npz'),steps=steps,max_pct=v.max(axis=0).tolist(),final_pct=v[-1].tolist())
with (test/'third_grid.json').open('x')as f:json.dump(report,f,allow_nan=False,indent=2)
print('THIRD_GRID_DONE',len(steps),np.round(v.max(axis=0),6),np.round(v[-1],6),flush=True)
