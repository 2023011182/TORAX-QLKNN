# Copyright 2026. Licensed under Apache License 2.0.
"""True TORAX PDE residual solve with Pereverzev preconditioning + Anderson."""
import dataclasses
import json
import os
import numpy as np
import jax.numpy as jnp
from torax._src.core_profiles import convertors
from torax._src.fvm import residual_and_loss, fvm_conversions
from torax._src.solver import fixed_point_method
DIAGNOSTICS=[]
class ReferenceConvergenceError(RuntimeError):
    """Actual nonlinear PDE residual did not reach tolerance."""

def adaptive_fixed_point(*,dt,runtime_params_t_plus_dt,geo_t_plus_dt,
                         x_old,x_new_guess,solver_state_t_plus_dt,coeffs_exp,
                         coeffs_callback,explicit_model_outputs,model_state):
    params=runtime_params_t_plus_dt.solver
    names=coeffs_callback.evolving_names
    scale=np.asarray(convertors.compute_residual_scaling_vector(names,x_old))
    nchan=len(names)
    olda=fvm_conversions.cell_variable_tuple_to_array(x_old,axis=1)
    def unpack(z):
        a=(z*scale).reshape(nchan,-1)
        return tuple(dataclasses.replace(cv,value=jnp.asarray(a[k])) for k,cv in enumerate(x_new_guess))
    def matrices(x,pere):
        co=coeffs_callback(runtime_params_t_plus_dt,geo_t_plus_dt,solver_state_t_plus_dt,
            x=x,explicit_model_outputs=explicit_model_outputs,model_state=model_state,
            allow_pereverzev=pere)
        m,lv,r,rv=residual_and_loss.theta_method_matrix_equation(dt=dt,x_old=x_old,
            x_new_guess=x,coeffs_old=coeffs_exp,coeffs_new=co,theta_implicit=params.theta_implicit)
        if co.has_internal_boundary_conditions:
            m,lv,r,rv=residual_and_loss.apply_internal_boundary_conditions(m,lv,r,rv,
                co.internal_boundary_condition_mask,co.internal_boundary_condition_target_vec)
        return m,lv,r,rv
    z=np.asarray(fvm_conversions.cell_variable_tuple_to_vec(x_new_guess))/scale
    history=[]; residuals=[]; updates=[]
    maxiter=int(os.environ.get('REFERENCE_MAXITER','65'))
    memory=int(os.environ.get('REFERENCE_ANDERSON_MEMORY','5'))
    beta=float(os.environ.get('REFERENCE_ANDERSON_BETA','0.7'))
    previous=None
    for i in range(maxiter):
        x=unpack(z)
        m,lv,r,rv=matrices(x,False)
        xa=fvm_conversions.cell_variable_tuple_to_array(x,axis=1)
        residual=(m.matvec(xa)+lv)-(r.matvec(olda)+rv)
        scaled=np.asarray(residual.T).reshape(-1)/scale
        value=float(np.max(np.abs(scaled)))
        by={name:float(np.max(np.abs(row))) for name,row in zip(names,scaled.reshape(nchan,-1))}
        residuals.append(dict(iteration=i+1,max_scaled_residual=value,by_channel=by))
        print('AA_RESIDUAL '+json.dumps(residuals[-1]),flush=True)
        if np.isfinite(value) and value<1e-4:
            DIAGNOSTICS.append(dict(converged=True,method='true_residual_preconditioned_anderson',
                iterations=i+1,max_scaled_residual=value,all_updates=updates,residual_checks=residuals))
            return x
        if not np.isfinite(value):
            break
        if previous is not None and value>max(previous['norm']*3,1e-3):
            z=previous['z']+0.25*previous['f']
            history=[]; previous=None
            print('AA_REJECT_EXPANSION',flush=True)
            continue
        pre,_,_,_=matrices(x,True)
        delta=pre.solve(-residual,solver_type=params.implicit_solver_type)
        f=np.asarray(delta.T).reshape(-1)/scale
        history.append((z.copy(),f.copy()))
        history=history[-memory-1:]
        candidate=z+beta*f
        if len(history)>=2:
            sx=np.stack([history[k+1][0]-history[k][0] for k in range(len(history)-1)],axis=1)
            sf=np.stack([history[k+1][1]-history[k][1] for k in range(len(history)-1)],axis=1)
            # Regularization protects nearly collinear consecutive residuals.
            reg=1e-10*max(float(np.linalg.norm(sf)**2),1e-20)
            gamma=np.linalg.solve(sf.T@sf+reg*np.eye(sf.shape[1]),sf.T@f)
            candidate=z+beta*f-(sx+beta*sf)@gamma
        step=candidate-z
        # Large extrapolations lose physical validity and warm-start efficiency.
        maxstep=float(np.max(np.abs(step)))
        if maxstep>0.35:
            step*=0.35/maxstep
        # Positivity safeguard changes the numerical step, never the PDE itself.
        a=z.reshape(nchan,-1); d=step.reshape(nchan,-1)
        alpha=1.0
        for k,name in enumerate(names):
            if name in ('T_i','T_e','n_e'):
                mask=d[k]<0
                if np.any(mask):alpha=min(alpha,float(np.min(-0.8*a[k,mask]/d[k,mask])))
        step*=max(min(alpha,1.0),0.0)
        updates.append(dict(iteration=i+1,max_scaled_step=float(np.max(np.abs(step)))))
        previous={'z':z.copy(),'f':f.copy(),'norm':value}
        z=z+step
    DIAGNOSTICS.append(dict(converged=False,method='true_residual_preconditioned_anderson',
        iterations=len(residuals),max_scaled_residual=value,all_updates=updates,residual_checks=residuals))
    raise ReferenceConvergenceError(json.dumps(DIAGNOSTICS[-1]))

def install():
    if os.environ.get('REFERENCE_SOLVER')=='surrogate_newton':
        from reference_solver_newton import solve
        fixed_point_method.fixed_point_method=solve
    else:
        fixed_point_method.fixed_point_method=adaptive_fixed_point
