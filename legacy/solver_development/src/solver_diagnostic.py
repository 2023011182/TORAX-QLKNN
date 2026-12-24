# Copyright 2026. Licensed under Apache License 2.0.
"""CPU-only numerical calibration with the official QLKNN, not reference data."""
import os
os.environ['JAX_PLATFORMS']='cpu'
os.environ['JAX_DISABLE_JIT']='true'
os.environ['JAX_ENABLE_X64']='true'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import dataclasses,json,pickle,time
from pathlib import Path
import numpy as np
import jax.numpy as jnp
from scipy import optimize
import torax
from torax import experimental
from torax._src.core_profiles import convertors
from torax._src.fvm import residual_and_loss as rl, fvm_conversions as fv, implicit_solve_block
from torax._src.solver import fixed_point_method
ROOT=Path(__file__).resolve().parents[1]
class DiagnosticDone(Exception):pass


def diagnose(**kw):
    names=kw['coeffs_callback'].evolving_names
    scaling=np.asarray(convertors.compute_residual_scaling_vector(names,kw['x_old']))
    shape=(len(names),kw['x_old'][0].value.size)
    params=kw['runtime_params_t_plus_dt'].solver
    callback=kw['coeffs_callback']
    original=np.asarray(fv.cell_variable_tuple_to_vec(kw['x_new_guess']))
    def unpack(vec):
        return fv.vec_to_cell_variable_tuple(jnp.asarray(vec),kw['solver_state_t_plus_dt'],names)
    def coefficients(vec,per):
        return callback(kw['runtime_params_t_plus_dt'],kw['geo_t_plus_dt'],kw['solver_state_t_plus_dt'],
                        x=unpack(vec),explicit_model_outputs=kw['explicit_model_outputs'],model_state=kw['model_state'],allow_pereverzev=per)
    def matrix(vec,c):
        lhs,lv,rhs,rv=rl.theta_method_matrix_equation(kw['dt'],kw['x_old'],unpack(vec),kw['coeffs_exp'],c,params.theta_implicit)
        if c.has_internal_boundary_conditions:
            lhs,lv,rhs,rv=rl.apply_internal_boundary_conditions(lhs,lv,rhs,rv,c.internal_boundary_condition_mask,c.internal_boundary_condition_target_vec)
        return lhs,lv,rhs,rv
    oldarray=fv.cell_variable_tuple_to_array(kw['x_old'],axis=1)
    def residual(vec,per=False):
        c=coefficients(vec,per);lhs,lv,rhs,rv=matrix(vec,c)
        result=(lhs.matvec(jnp.asarray(vec).reshape(shape).T)+lv-rhs.matvec(oldarray)-rv).T.reshape(-1)
        return np.asarray(result)
    def measure(vec):
        r=residual(vec)/scaling
        return {'max':float(np.max(abs(r))),'channels':dict(zip(names,np.max(abs(r).reshape(shape),axis=1).tolist()))}
    report={'dt':float(kw['dt']),'names':list(names),'algorithms':{}}
    with (ROOT/'results/A/20MW.pkl').open('rb') as f:baseline=pickle.load(f)
    known=next(s for s in baseline['states'] if abs(float(s.t)-2.)<1e-8)
    knownvec=np.concatenate([np.asarray((known.core_profiles.poloidal_flux.psi if n=='psi' else getattr(known.core_profiles.kinetic,n)).value)/convertors.STATE_SCALING_FACTORS[n] for n in names])
    report['stored_strict_newton']=measure(knownvec)
    print('KNOWN_NEWTON',json.dumps(report['stored_strict_newton']),flush=True)
    if os.environ.get('DIAGNOSTIC_JAC_ONLY')=='1':
        from reference_surrogate_jacobian import get_jacobian,get_surrogate_residual
        arguments=dict(x_new_guess_vec=knownvec,dt=kw['dt'],runtime_params_t_plus_dt=kw['runtime_params_t_plus_dt'],
                       geo_t_plus_dt=kw['geo_t_plus_dt'],x_old=kw['x_old'],solver_state_t_plus_dt=kw['solver_state_t_plus_dt'],
                       explicit_model_outputs=kw['explicit_model_outputs'],coeffs_old=kw['coeffs_exp'],
                       evolving_names=names,model_state=kw['model_state'])
        print('JACOBIAN_COMPILING',flush=True)
        start=time.perf_counter();jac=get_jacobian(**arguments)
        print('JACOBIAN_READY',time.perf_counter()-start,flush=True)
        r=get_surrogate_residual(**arguments)
        direction=np.random.default_rng(7).normal(size=knownvec.size)*scaling
        automatic=jac@direction
        records=[]
        for h in (1e-4,1e-5,1e-6):
            plus=get_surrogate_residual(**{**arguments,'x_new_guess_vec':knownvec+h*direction})
            minus=get_surrogate_residual(**{**arguments,'x_new_guess_vec':knownvec-h*direction})
            fd=(plus-minus)/(2*h)
            records.append({'h':h,'relative_error':float(np.linalg.norm((fd-automatic)/scaling)/np.linalg.norm(automatic/scaling))})
        report={'shape':list(jac.shape),'finite':bool(np.isfinite(jac).all()),
                'surrogate_residual_at_known_root':float(np.max(abs(r/scaling))),
                'direct_residual_at_known_root':report['stored_strict_newton'],'directions':records,
                'passed':min(item['relative_error'] for item in records)<1e-3}
        (ROOT/'results/reference_surrogate_jacobian_check.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(report,indent=2),flush=True)
        raise DiagnosticDone()
    x=original.copy();records=[]
    for iteration in range(1,61):
        c=coefficients(x,True)
        nxt=implicit_solve_block.implicit_solve_block(dt=kw['dt'],x_old=kw['x_old'],x_new_guess=unpack(x),coeffs_old=kw['coeffs_exp'],coeffs_new=c,theta_implicit=params.theta_implicit,implicit_solver_type=params.implicit_solver_type)
        y=np.asarray(fv.cell_variable_tuple_to_vec(nxt))
        relative=float(np.max(abs((y-x)/scaling)))
        x=y
        if iteration in (1,5,10,20,40,60):
            r=measure(x);r.update(iteration=iteration,update=relative,stabilized_max=float(np.max(abs(residual(x,True)/scaling))))
            records.append(r);print('PICARD',json.dumps(r),flush=True)
        if iteration==20:warm=x.copy()
    report['algorithms']['picard']=records
    calls=0;anderson_records=[]
    def preconditioned(z):
        nonlocal calls
        vec=z*scaling
        arr=vec.reshape(shape)
        if any(np.min(arr[i])<=0 for i,n in enumerate(names) if n in ('T_i','T_e','n_e')):
            return np.clip(z,.001,None)-z
        cper=coefficients(vec,True)
        lhs,_,_,_=matrix(vec,cper)
        actual=residual(vec,False)
        correction=np.asarray(jnp.linalg.solve(lhs.to_dense(),jnp.asarray(-actual).reshape(shape).T.reshape(-1))).reshape(shape[1],shape[0]).T.reshape(-1)
        calls+=1
        maximum=float(np.max(abs(actual/scaling)))
        anderson_records.append({'call':calls,'max':maximum})
        print('PRECONDITIONED',json.dumps(anderson_records[-1]),flush=True)
        return correction/scaling
    try:
        result=optimize.root(preconditioned,warm/scaling,method='anderson',options={'maxiter':60,'fatol':1e-11,'jac_options':{'M':6,'alpha':1.,'w0':.01},'line_search':'armijo'})
        report['algorithms']['anderson']={'success':bool(result.success),'message':str(result.message),'measure':measure(result.x*scaling),'records':anderson_records}
    except Exception as e:
        report['algorithms']['anderson']={'error':repr(e),'records':anderson_records}
    (ROOT/'results/solver_diagnostic.json').write_text(json.dumps(report,indent=2))
    raise DiagnosticDone()


def main():
    cfg=json.loads((ROOT/'configs/baseline.json').read_text())
    cfg['solver']['solver_type']='linear'
    for key in ('residual_tol','residual_coarse_tol','n_max_iterations','vmap_linesearch','initial_guess_mode'):cfg['solver'].pop(key,None)
    fixed_point_method.fixed_point_method=diagnose
    step=experimental.make_step_fn(torax.ToraxConfig.from_dict(cfg))
    state,post=experimental.get_initial_state_and_post_processed_outputs(step)
    try:step(state,post)
    except DiagnosticDone:print('DIAGNOSTIC_DONE',flush=True)
if __name__=='__main__':main()
