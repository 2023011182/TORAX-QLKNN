"""Independent, fully physical variable-step time-discretization comparison."""
import pilot as p
import sbdf as b
from pilot import *
import math
from collections import OrderedDict
cache=OrderedDict()
phase='init'
nf=0
P=os.environ
def realflux(self,qualikiz_plan,n_processes,verbose=False):
    global nf
    data=qualikiz_plan['scan_dict']
    mask=(data['rho']>.25)&(data['rho']<=.95)
    raw={k:v.copy() for k,v in data.items()}
    inside=np.array([raw[k][mask] for k in sorted(data)])
    for k,v in raw.items():data[k]=v[mask]
    nf+=1
    hit=False
    for key,(inp,out) in reversed(cache.items()):
        # Reuse only a new evaluation of the same physical state appearing both as
        # previous step's output and next step's RHS. Three independent profiles
        # must match bit for bit. Round-off in derived impurity gradients is logged.
        checks=[sorted(data).index(k) for k in ('Te','Ti0','q')]
        if np.array_equal(inp[checks],inside[checks]) and np.allclose(inp,inside,rtol=1.e-13,atol=2.e-12):
            with open(outdir/'reuse.jsonl','a') as fid:
                fid.write(json.dumps({'source':key,'max_abs_roundoff':float(np.max(abs(inp-inside))),'temperatures_and_q_exact':True})+'\n')
            hit=True
            break
    if not hit:
        out=p.w.evaluate(qualikiz_plan,runs)
        cache[p.w.count]=(inside,out)
        if len(cache)>256:cache.popitem(last=False)
        if b'ERROR' in p.w.output or b'Warning!' in p.w.output or b'maxM' in p.w.output:
            (outdir/f'warn_{p.w.count}.txt').write_bytes(p.w.output)
    outpath=Path(self._runpath)/'output'
    outpath.mkdir(exist_ok=True,parents=True)
    for key,val in out.items():
        full=np.zeros((len(mask),*val.shape[1:]))
        full[mask]=val
        raw[key]=full
        np.savetxt(outpath/(key+'.dat'),full)
    if not hit:
        np.savez(outdir/f'call{p.w.count:05}.npz',**raw,mode=p.w.mode,elapsed=p.w.elapsed)
def diff(state,ref):
    weights=np.diff(np.asarray(ref.geometry.volume_face))
    a,aa=profiles(state),profiles(ref)
    return np.sqrt(((a-aa)**2@weights)/(aa**2@weights))
def run(argv):
    outdir.mkdir(exist_ok=False)
    t0=time.monotonic()
    cfg=config(float(P.get('MW','20')))
    cores=int(P.get('CORES','14'))
    p.w=Worker(cores)
    cfg['transport']['core_transport_models']['qlknn'].update(n_processes=cores,n_max_runs=runs)
    # theta<1 makes TORAX supply all old coefficients to our custom step.
    cfg['solver'].update(use_fixed_point=False,n_fixed_point_iterations=1,theta_implicit=.5,
           chi_pereverzev=float(P.get('CHI','30')),D_pereverzev=float(P.get('DE','15')))
    (outdir/'cfg.json').write_text(json.dumps(cfg,indent=2))
    rg.qtm.QualikizTransportModel._run_qualikiz=realflux
    jax.config.update('jax_disable_jit',False)
    init,p0,step=rg.prepare_simulation(rg.torax.ToraxConfig.from_dict(cfg))
    print('ready',p.w.count,round(time.monotonic()-t0,2),flush=True)
    fn=jax.jit(lambda x,y,h:step(x,y,max_dt=h))
    state,post=init,p0
    rg.atomic_pickle(outdir/'initial.pkl',jax.device_get((init,p0)))
    tgts=[(.002,.0005),(.006,.001),(.014,.002),(.03,.002),(.062,.004),(.126,.008),(.25,.008),(.5,.0125),(1,.02),(1.5,.025),(2,.025)]
    tgts+=[(t,float(P.get('MAXH','.05'))) for t in range(4,81,2)]
    for target,h in tgts:
        t0s=float(state.t)
        count=int(np.ceil((target-t0s)/h*int(P.get('FINE','1'))-1e-9))
        data=[]
        maxchange=0.
        for t in np.linspace(t0s,target,count+1)[1:]:
            b.metrics.clear()
            new,po=fn(state,post,jnp.asarray(t-float(state.t)))
            jax.block_until_ready(new)
            jax.effects_barrier()
            stepcheck(new,po,step,t)
            assert len(b.metrics)==1
            r,delta,ratio=b.metrics[0]
            if max(r)>1.e-8 or not np.isfinite(r).all(): raise ArithmeticError((t,'SBDF residual',r))
            b.H=b.new_history
            chg=np.max(np.abs(profiles(new)/profiles(state)-1))
            maxchange=max(chg,maxchange)
            state,post=new,po
            data.append(jax.device_get((state,post,b.H,b.metrics[0])))
            print('step %.6g %.2g %.4g %.4g'%(t,max(r),max(delta),chg),'axis',np.round(profiles(state)[:,0]/[1,1,1.e19],4),'calls',p.w.count,nf,round(time.monotonic()-t0,1),flush=True)
        rg.atomic_pickle(outdir/f'interval_{target:g}.pkl',data)
        old=D/'results'/P.get('ALT','direct01')/f'trajectory_{target:g}.pkl'
        if old.exists():
            ref=pickle.load(open(old,'rb'))['half'][-1][0]
            print('CROSS',target,diff(state,ref),'max_change',maxchange,flush=True)
        if target>=float(P.get('STOP','2')):break
    p.w.close()
if __name__=='__main__':app.run(run)

