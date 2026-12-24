import pilot as p
import implicit as eq
from pilot import *
def run(argv):
    outdir.mkdir(exist_ok=False)
    t0=time.monotonic()
    cfg=config()
    cfg['transport']['core_transport_models']['qlknn'].update(n_processes=14,n_max_runs=runs)
    cfg['solver'].update(chi_pereverzev=float(P.get('CHI','30')),D_pereverzev=float(P.get('DE','15')))
    (outdir/'cfg.json').write_text(json.dumps(cfg,indent=2))
    rg.qtm.QualikizTransportModel._run_qualikiz=real
    jax.config.update('jax_disable_jit',False)
    init,p0,step=rg.prepare_simulation(rg.torax.ToraxConfig.from_dict(cfg))
    print('ready',p.w.count,round(time.monotonic()-t0,2),flush=True)
    fn=jax.jit(lambda x,y,h:step(x,y,max_dt=h))
    state,post=init,p0
    for t,h in [(0,.0005),(0,.001),(0,.002),(.014,.002),(.062,.008),(.126,.02),(.126,.05)]:
        if t==0:state,post=init,p0
        else:state,post=jax.tree.map(jnp.asarray,pickle.load(open(D/f'results/pilot1/pair2_{t}.pkl','rb')))
        p.w.root.joinpath('runcounter.dat').unlink(missing_ok=True)
        eq.trace.clear()
        new,po=fn(state,post,jnp.asarray(h))
        stepcheck(new,po,step,t+h)
        jax.effects_barrier()
        print('PROBE',t,h,'iters',len(eq.trace),'min',min(v[1] for v in eq.trace),'calls',p.w.count,'time',round(time.monotonic()-t0,2),flush=True)
    p.w.close()
if __name__=='__main__':app.run(run)

