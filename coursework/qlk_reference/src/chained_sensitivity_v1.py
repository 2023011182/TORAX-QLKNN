import sys,os,inspect,numpy as np,json,time
from pathlib import Path
assert os.environ['CASE'].startswith('sensitivity_') and not sys.flags.optimize
power=int(os.environ['MW'])
assert 17<=power<=23
from export_checked import D,read,sha
import subprocess
src=D/'results'/'independent_replay'/f'case{power}windows'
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

def examine(t):
    start=loadstate(t)[-1]
    idx=start[-1]['qlk_end']
    end=t+2
    seq=sorted([float(f.stem[6:]) for f in src.glob('check_*.json') if t<float(f.stem[6:])<=end])
    assert seq and seq[-1]==end
    ref=[x for u in seq for x in loadstate(u)]
    times=[float(x[0].t) for x in ref]
    assert all(a<b for a,b in zip([t]+times,times)) and times[-1]==end
    with np.load(src/f'call{idx:05d}.npz',allow_pickle=False)as z:
        v={k:z[k][7:24]for k in z.files if k not in [*files,'mode','elapsed']}
        old={k:z[k][7:24]for k in files}
    print('HORIZON',t,len(times),times[0],end,flush=True)
    outputs=[]
    jsonrows=[]
    for choice in ['recorded','recomputed']:
        a.alg.cache.clear()
        event=[]
        def evaluate_cold(plan,*args,**kwargs):
            if not event:
                val={k:np.asarray(r,dtype='float64')for k,r in plan['scan_dict'].items()}
                gap=relative(val,v)
                assert gap<1.e-8
                plan=build(v,17)
            fresh=type(w)(14)
            try:
                fresh.count=w.count
                x=fresh.evaluate(plan,*args,**kwargs)
                assert fresh.mode==1 and fresh.count==w.count+1
                w.count=fresh.count
                w.mode=1
                w.elapsed=fresh.elapsed
                w.output=fresh.output
            finally:fresh.close()
            event.append(dict(i=w.count,actual_input=sig(plan['scan_dict']),computed=sig(x)))
            if len(event)==1:
                event[0].update(source=sig(v),saved=sig(old),gap=gap)
                assert sig(x)!=sig(old)
                if choice=='recorded':return old
            return x
        w.evaluate=evaluate_cold
        past=a.jaxify(start[:3])
        states=[]
        residuals=[]
        drifts=[]
        for n,tt in enumerate(times):
            ans=a.one(past,tt,'half',f'{choice}_{t}')
            assert float(ans[0].t)==tt and bool(ans[-1]['positive'])
            res=float(np.max(abs(np.asarray(ans[-1]['res']))))
            assert np.isfinite(res)and res<=1.e-8
            residuals.append(res)
            drifts.append(measure(ans,ref[n]))
            states.append(ans)
            past=ans[:3]
            if n==0 and choice=='recorded':assert max(drifts[-1])<1.e-5
            if n%10==0 or n+1==len(times):
                print('PROPAGATED',t,choice,n+1,round(tt,6),np.round(drifts[-1],7),flush=True)
        outputs.append(states)
        jsonrows.append(dict(mode=choice,difference_to_original_pct=drifts,residuals=residuals,calls=event))
    assert jsonrows[0]['calls'][0]['computed']==jsonrows[1]['calls'][0]['computed']
    delta=np.array([measure(l,r) for l,r in zip(outputs[1],outputs[0])])
    assert np.isfinite(delta).all()and delta.shape==(len(times),3)
    dest=test/f'local_2s_{t}.json'
    trace=dict(power=power,index=idx,start=t,end=end,time=times,
               difference_pct=delta.tolist(),maximum_pct=delta.max(axis=0).tolist(),final_pct=delta[-1].tolist(),
               results=jsonrows,inputs_sha256=sha(src/'SHA256SUMS'),tool=sha(Path(__file__)))
    with dest.open('x')as f:json.dump(trace,f,indent=2,allow_nan=False)
    print('PROPAGATION_RESULT',t,delta.max(axis=0),delta[-1],flush=True)
    print('WINDOW_DIGEST',t,sha(dest),flush=True)
w.close()
for val in sys.argv[2:]:
    examine(int(val))
print('HORIZON_COMPLETE',power,len(sys.argv[2:]),flush=True)
