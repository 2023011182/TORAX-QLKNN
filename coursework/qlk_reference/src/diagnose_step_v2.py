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
def probe(t):
    root=loadstate(t)[-1]
    idx=root[-1]['qlk_end']
    z=next(v for v in (json.loads(q.read_text()) for q in src.glob('check_*.json')) if v['t0']==t)
    following=loadstate(z['t'])
    out=following[0]
    future=float(out[0].t)
    print('TESTING',t,idx,'next time',future,flush=True)
    with np.load(src/f'call{idx:05d}.npz',allow_pickle=False) as source:
        v={k:source[k][7:24] for k in source.files if k not in [*files,'mode','elapsed']}
        old={k:source[k][7:24] for k in files}
    before=a.jaxify(root[:3])
    raw=w.evaluate
    rows=[]
    final=[]
    for choice in ['recorded','recomputed']:
        first=[]
        def selected(plan,*args,**kwargs):
            if first:return raw(plan,*args,**kwargs)
            val={k:np.asarray(r,dtype='float64') for k,r in plan['scan_dict'].items()}
            gap=relative(val,v)
            print('INPUT_CHECK',t,choice,gap,flush=True)
            assert gap<1.e-8
            saved=build(v,17)
            cold=raw(saved,*args,**kwargs)
            delta={k:float(np.max(abs(cold[k]-old[k]))) for k in files}
            first.append(dict(input_diff=gap,archived_input=sig(v),actual_input=sig(val),
                   saved=sig(old),cold=sig(cold),delta=delta))
            return old if choice=='recorded' else cold
        print('CACHE',type(a.alg.cache).__name__,len(a.alg.cache),flush=True)
        a.alg.cache.clear()
        w.evaluate=selected
        try:
            ans=a.one(before,future,'half','sensitivity_'+choice+'_'+str(t))
            assert len(first)==1 and float(ans[0].t)==future
        finally:w.evaluate=raw
        row=dict(choice=choice,step_result=measure(ans,out),last_call=w.count,
                 meta=first[0],residual=np.asarray(ans[-1]['res']).tolist())
        print('LOCAL_RESULT',t,choice,row['step_result'],first[0]['delta'],flush=True)
        rows.append(row)
        final.append(ans)
    obs=measure(final[1],final[0])
    assert rows[0]['meta']==rows[1]['meta']
    assert max(rows[0]['step_result'])<1.e-5
    print('OBSERVABLE_DIFFERENCE_PCT',t,obs,flush=True)
    return dict(power=power,t=t,idx=idx,future=future,observed_pct=obs,results=rows,
                source_sha=sha(src/f'call{idx:05d}.npz'),script_sha=sha(Path(__file__)))
try:
    for arg in sys.argv[1:]:
        data=probe(int(arg))
        with (test/f'effect_{arg}.json').open('x')as f:json.dump(data,f,indent=2,allow_nan=False)
    print('STEP_CHECKED',sys.argv[1:],flush=True)
finally:w.close()
