"""Generate actual paired TORAX+QuaLiKiz solutions, no surrogate. Resume at last common anchor."""
import pilot as p
import implicit as eq
from pilot import *
import math
start=time.monotonic()
P=os.environ
ROOT=outdir
POWER=float(P.get('MW','20'))
TOL=float(P.get('TOL','0.0001'))
assert 0<TOL<=1e-4
DTCAP=float(P.get('HMAX','.025'))
HMIN=float(P.get('HMIN','.00002'))
CAP=int(P.get('CAP','26'))
factor=int(P.get('SPLIT','1'))
target_stop=float(P.get('STOP','2'))
schedule=[(.002,.0005),(.006,.001),(.014,.002),(.03,.002),(.062,.004),(.126,.008),(.25,.008),(.5,.0125),(1.,.025),(1.5,.025)]
schedule+=[(float(t),DTCAP) for t in range(2,81,2)]
def dump(path,obj):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(obj,indent=1,allow_nan=False,default=float))
    tmp.replace(path)
def log(record):
    with open(ROOT/'audit.jsonl','a') as f:f.write(json.dumps(record,allow_nan=False,default=float)+'\n')
def summary(state):
    a=profiles(state)
    return dict(axis=(a[:,0]/[1,1,1e19]).tolist(),mins=(a.min(axis=1)/[1,1,1e19]).tolist(),maxs=(a.max(axis=1)/[1,1,1e19]).tolist())
def compare(a,b):
    wt=np.diff(np.asarray(b.geometry.volume_face))
    x,y=profiles(a),profiles(b)
    assert np.all(wt>0)
    return np.sqrt(((x-y)**2@wt)/(y**2@wt))
def transfer(pair):
    return jax.tree.map(jnp.asarray,pair)
def advance(pair,t,branch,depth):
    prev,post=pair
    prevt=float(prev.t)
    h=t-prevt
    if h<HMIN:raise RuntimeError(('minimum dt',h,prevt,branch))
    tic=time.monotonic()
    eq.trace.clear()
    w=p.w
    c0=w.count
    w.root.joinpath('runcounter.dat').unlink(missing_ok=True)
    new,po=fn(prev,post,jnp.asarray(h,dtype=jnp.float64))
    jax.block_until_ready(new)
    jax.effects_barrier()
    assert len(eq.trace)>2
    score=min(eq.trace[2:],key=lambda rec:rec[1])
    err=score[1]
    physical=True
    reason=''
    try:stepcheck(new,po,step,t)
    except RuntimeError as exc:physical=False;reason=str(exc)[:200]
    accept=physical and np.isfinite(err) and err<TOL
    rec=dict(branch=branch,t0=prevt,t=t,h=h,depth=depth,iteration=len(eq.trace),best=score,err=err,accepted=bool(accept),physical=physical,reason=reason,fulltrace=eq.trace,
             calls=[c0+1,w.count],wall=time.monotonic()-tic,**summary(new))
    log(rec)
    print('ACCEPT' if accept else 'RETRY',branch,'%.8g'%t,'dt %.6g'%h,'n',len(eq.trace),'res %.5g'%err,'wall %.1f/%.1f'%(rec['wall'],time.monotonic()-start),'axis',np.round(rec['axis'],4),flush=True)
    if not accept:
        mid=round((prevt+t)/2.,12)
        if h/2<HMIN:raise RuntimeError(('rejected minimum dt',prevt,t,h,err))
        h1=advance(pair,mid,branch,depth+1)
        h2=advance(h1[-1],t,branch,depth+1)
        return [*h1,*h2]
    return [(new,po)]
def run(argv):
    global fn,step
    ROOT.mkdir(exist_ok=True)
    statefile=ROOT/'resume.pkl'
    if statefile.exists():
        pack=pickle.load(open(statefile,'rb'))
        last=pack['t']
    else:last=0.
    existing=sorted(ROOT.glob('call*.npz'))
    nc=int(existing[-1].stem[4:]) if existing else 0
    p.w=Worker()
    p.w.count=nc
    cfg=config(POWER)
    cfg['transport']['core_transport_models']['qlknn'].update(n_processes=14,n_max_runs=runs)
    cfg['solver'].update(chi_pereverzev=float(P.get('CHI','30')),D_pereverzev=float(P.get('DE','15')))
    if (ROOT/'cfg.json').exists():assert cfg==json.loads((ROOT/'cfg.json').read_text())
    dump(ROOT/'cfg.json',cfg)
    dump(ROOT/'policy.json',dict(residual_tolerance=TOL,max_iterations=CAP,iterations='Anderson-accelerated fully implicit physical theta matrix with Pereverzev preconditioning only',power_MW=POWER,split=factor,hmin=HMIN,hmax=DTCAP,targets=schedule,entire_spectrum_at_start_of_each_step=True,reference_source='Fortran QuaLiKiz 2.8.7 in TORAX 2.0.0',env={k:P[k] for k in ('TAPER','CAP','DEPTH','REG','DAMP','TOL','CHI','DE','RUNS') if k in P}))
    rg.qtm.QualikizTransportModel._run_qualikiz=real
    jax.config.update('jax_disable_jit',False)
    init,p0,step=rg.prepare_simulation(rg.torax.ToraxConfig.from_dict(cfg))
    print('READY',last,p.w.count,round(time.monotonic()-start,2),flush=True)
    fn=jax.jit(lambda x,y,h:step(x,y,max_dt=h))
    if last:
        coarse,fine=transfer(pack['coarse']),transfer(pack['fine'])
    else:
        coarse=fine=(init,p0)
        rg.atomic_pickle(ROOT/'init.pkl',jax.device_get(coarse))
    for target,h in schedule:
        if target<=last+1e-10:continue
        if target>target_stop+1e-9:break
        n=math.ceil((target-last)/min(h/factor,DTCAP)-1e-8)
        times=np.linspace(last,target,n+1)[1:]
        cpairs=[]
        fpairs=[]
        a=coarse
        for t in times:
            seq=advance(a,round(t,11),'base',0)
            cpairs.extend(seq)
            a=seq[-1]
            rg.atomic_pickle(ROOT/'active_base.pkl',jax.device_get(cpairs))
        b=fine
        rr=[]
        for end in cpairs:
            t=float(end[0].t)
            for tt in [(t+float(b[0].t))*.5,t]:
                seq=advance(b,tt,'half',0)
                fpairs.extend(seq)
                b=seq[-1]
            rr.append(compare(end[0],b[0]))
            rg.atomic_pickle(ROOT/'active_half.pkl',jax.device_get(fpairs))
        delta=compare(a[0],b[0])
        stats=dict(t0=last,t=target,base=len(cpairs),half=len(fpairs),endpoint=delta.tolist(),maxdiff=np.max(rr,axis=0).tolist(),temporal_check_passed=bool(np.all(np.array(rr)<.01)))
        print('REFINEMENT',stats,flush=True)
        dump(ROOT/f'audit_{target:g}.json',stats)
        rg.atomic_pickle(ROOT/f'trajectory_{target:g}.pkl',jax.device_get(dict(base=cpairs,half=fpairs)))
        coarse,fine=a,b
        last=target
        rg.atomic_pickle(statefile,jax.device_get(dict(t=last,coarse=coarse,fine=fine)))
        if not stats['temporal_check_passed'] and P.get('STRICT_ANCHOR','1')=='1':
            print('STOP_FOR_REFINEMENT',flush=True)
            break
    p.w.close()
if __name__=='__main__':app.run(run)

