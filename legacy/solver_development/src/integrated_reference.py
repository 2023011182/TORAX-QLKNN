"""Matched accepted-step refinement for external QuaLiKiz, 20 MW."""
import os
os.environ.update(REFERENCE_PRECONDITIONER='physical',REFERENCE_SOLVER='surrogate_newton',REFERENCE_JFNK_FALLBACK='0',REFERENCE_NEWTON_MAXCALLS='64')
import json,pickle,subprocess,sys
from pathlib import Path
import reference_generate as rg
import numpy as np
from absl import app
from integrated_transport_step import solve
from torax._src.solver import fixed_point_method
from reference_solver import DIAGNOSTICS,ReferenceConvergenceError
ROOT=rg.ROOT/'integrated20'

def run(label,end,fixed=None,initial=None):
    cfg=rg.make_config(20,2,39,80)
    source=ROOT/(label+'.pkl')
    state,post,step=rg.prepare_simulation(rg.torax.ToraxConfig.from_dict(cfg))
    data={'states':[rg.jax.device_get(state)],'posts':[rg.jax.device_get(post)],'power_MW':20,'metadata':{'reference_model':'real_QuaLiKiz_2.8.7'},'complete':False,'verified':False,'step_records':[]}
    if initial or source.exists():
        with (source if source.exists() else initial).open('rb') as stream:data=pickle.load(stream)
        state,post=rg.jax.tree.map(rg.jnp.asarray,(data['states'][-1],data['posts'][-1]))
    dt=min(0.25,2*float(state.dt)) if float(state.t)>0 else 0.0001
    anchors=[0.25,0.5,1,1.5]+list(range(2,81,2))
    while float(state.t)<end-1e-10:
        t=float(state.t)
        tn=next(x for x in (fixed if fixed is not None else anchors) if x>t+1e-10)
        h=tn-t if fixed is not None else min(dt,tn-t,end-t)
        rg.ACTIVE.update(power_MW=20,target_t=t+h)
        try: new,outputs=step(state,post,max_dt=h)
        except ReferenceConvergenceError:
            print('REJECTED',label,t,h,DIAGNOSTICS[-1]['max_scaled_residual'],flush=True)
            if fixed is not None or h<2e-6:raise
            dt=h/2;continue
        state,post=rg.jax.device_get((new,outputs));rec=DIAGNOSTICS[-1]
        if abs(float(state.t)-t-h)>1e-9 or step.check_for_errors(state,post)!=rg.SimError.NO_ERROR or not rec['converged']:raise RuntimeError('step rejected')
        data['states'].append(state);data['posts'].append(post);data['step_records'].append({'t':float(state.t),'dt':h,'max_scaled_residual':rec['max_scaled_residual']});data['complete']=float(state.t)>=end-1e-10
        rg.atomic_pickle(source,data);print('ACCEPTED',label,float(state.t),h,flush=True)
        dt=min(0.25,h*(2 if rec['iterations']<=8 else 1))
    return data

def main(argv):
    rg.jax.config.update('jax_enable_x64',True);rg.jax.config.update('jax_disable_jit',True)
    rg.qtm.QualikizTransportModel._run_qualikiz=rg.checked_run
    fixed_point_method.fixed_point_method=solve
    for end,name,previous in [(2,'startup',None),(80,'full','startup')]:
        def path(group):return ROOT/(previous+'_'+group+'.pkl') if previous else None
        initial_coarse=path('coarse') if previous else rg.ROOT/'validation20/startup_coarse.pkl'
        coarse=run(name+'_coarse',end,initial=initial_coarse)
        times=[float(s.t) for s in coarse['states']];half=[v for a,b in zip(times,times[1:]) for v in [(a+b)/2,b]]
        run(name+'_fine',end,fixed=half,initial=path('fine'))
        anchors=[.25,.5,1,1.5]+list(range(2,end+1,2));out=ROOT/(name+'_comparison.json')
        subprocess.run([sys.executable,'src/reference_refinement_audit.py','--coarse',str(ROOT/(name+'_coarse.pkl')),'--fine',str(ROOT/(name+'_fine.pkl')),'--t-end',str(end),'--anchors',','.join(map(str,anchors)),'--output',str(out)],check=True)
        audit=json.loads(out.read_text());assert audit['common_coverage']['requested_end_covered_by_both'];metrics=audit['metrics'];assert all(metrics[k]['rmse_over_fine_rms']<=.01 and metrics[k]['nonfinite_pair_count']==0 for k in ('T_i','T_e','n_e')),'paired grid discrepancy above 1 percent'
        (ROOT/(name+'_passed.json')).write_text(json.dumps({'power_MW':20,'end_s':end,'reference':name+'_fine.pkl','audit':out.name,'relative_rmse_limit':.01}))
if __name__=='__main__':app.run(main)
