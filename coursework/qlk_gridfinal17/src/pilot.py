from worker import *
import pickle,sys
import jax, jax.numpy as jnp
from absl import app
P=os.environ
w=None
runs=int(P.get('RUNS','10'))
outdir=D/'results'/P.get('CASE','pilot1')
def real(self,qualikiz_plan,n_processes,verbose=False):
    global w
    if w is None:w=Worker()
    data=qualikiz_plan['scan_dict']
    mask=(data['rho']>=.25)&(data['rho']<=.95)
    raw={k:v.copy() for k,v in data.items()}
    assert np.all(np.flatnonzero(mask)==np.arange(7,24))
    for k,v in raw.items():data[k]=v[mask]
    out=w.evaluate(qualikiz_plan,runs)
    outpath=Path(self._runpath)/'output'
    outpath.mkdir(exist_ok=True,parents=True)
    for key,val in out.items():
        full=np.zeros((len(mask),*val.shape[1:]))
        full[mask]=val
        raw[key]=full
        np.savetxt(outpath/(key+'.dat'),full)
    if b'ERROR' in w.output or b'Warning!' in w.output or b'maxM' in w.output:
        (outdir/f'warn_{w.count}.txt').write_bytes(w.output)
    np.savez(outdir/f'call{w.count:05}.npz',**raw,mode=w.mode,elapsed=w.elapsed)
def profiles(state):
    return np.asarray([getattr(state.core_profiles.kinetic,n).value for n in ['T_i','T_e','n_e']])
def stepcheck(new,post,step,target):
    a=profiles(new)
    if abs(float(new.t)-target)>1e-9 or not np.isfinite(a).all() or np.min(a)<=0 or step.check_for_errors(new,post)!=rg.SimError.NO_ERROR:
        raise RuntimeError((new.t,target,a,step.check_for_errors(new,post)))
def main(argv):
    global w
    outdir.mkdir(exist_ok=False)
    if P.get('JIT','1')=='1':
        jax.config.update('jax_enable_x64',True)
        jax.config.update('jax_disable_jit',False)
    else:configure()
    t0=time.monotonic()
    cfg=config()
    cfg['transport']['core_transport_models']['qlknn'].update(n_processes=14,n_max_runs=runs)
    nit=int(P.get('NIT','1'))
    cfg['solver'].update(chi_pereverzev=float(P.get('CHI','30')),D_pereverzev=float(P.get('DE','15')),
                          use_fixed_point=nit>0,n_fixed_point_iterations=max(nit,1))
    (outdir/'cfg.json').write_text(json.dumps(cfg,indent=2))
    rg.qtm.QualikizTransportModel._run_qualikiz=real
    init,p0,step=rg.prepare_simulation(rg.torax.ToraxConfig.from_dict(cfg))
    print('ready',w.count,round(time.monotonic()-t0,2),flush=True)
    stepfn=jax.jit(lambda state,post,h:step(state,post,max_dt=h)) if P.get('JIT','1')=='1' else step
    prev={}
    for r in (1,2):
        state,post=init,p0
        w.root.joinpath('runcounter.dat').unlink(missing_ok=True)
        t=0.
        tgts=[(.002,.0005),(.006,.001),(.014,.002),(.03,.004),(.062,.008),(.126,.016),(.25,.031),(.5,.0625),(1,.125),(2,.125)]
        for target,h in tgts:
            for i in range(round((target-t)*r/h)):
                dt=jnp.array(h/r,dtype=jnp.float64)
                t=round(t+h/r,9)
                new,post=stepfn(state,post,dt)
                a=profiles(new)
                stepcheck(new,post,step,t)
                change=np.max(np.abs(a/profiles(state)-1),axis=1)
                state=new
                print('step',r,t,w.count,w.mode,round(time.monotonic()-t0,2),'rel',np.round(change,4),'center',np.round(a[:,0]/[1,1,1e19],4),flush=True)
            assert abs(t-target)<1e-9
            rg.atomic_pickle(outdir/f'pair{r}_{target}.pkl',jax.device_get((state,post)))
            if r==1:prev[t]=a
            else:
                weights=np.diff(np.asarray(state.geometry.volume_face))
                print('DELTA',target,np.sqrt(((a-prev[t])**2@weights)/(a**2@weights)),flush=True)
            if t>=float(P.get('STOP','2')):break
    w.close()
if __name__=='__main__':app.run(main)

