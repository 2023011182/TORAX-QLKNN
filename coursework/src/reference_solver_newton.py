# Copyright 2026. Licensed under Apache License 2.0.
"""QuaLiKiz PDE root finding with an explicitly approximate surrogate Jacobian."""
import dataclasses
import json
import os
import pickle
from pathlib import Path
import numpy as np
import jax.numpy as jnp
from torax._src.core_profiles import convertors
from torax._src.fvm import residual_and_loss,fvm_conversions
from reference_solver import DIAGNOSTICS,ReferenceConvergenceError
WARM_USED=False

def solve(*,dt,runtime_params_t_plus_dt,geo_t_plus_dt,x_old,x_new_guess,
          solver_state_t_plus_dt,coeffs_exp,coeffs_callback,explicit_model_outputs,model_state):
    global WARM_USED
    from reference_surrogate_jacobian import get_jacobian
    names=coeffs_callback.evolving_names
    scale=np.asarray(convertors.compute_residual_scaling_vector(names,x_old))
    nchan=len(names)
    olda=fvm_conversions.cell_variable_tuple_to_array(x_old,axis=1)
    z=np.asarray(fvm_conversions.cell_variable_tuple_to_vec(x_new_guess))/scale
    warm=os.environ.get('REFERENCE_INITIAL_GUESS_FILE')
    if warm and not WARM_USED:
        d=pickle.load(open(warm,'rb'))
        wx=d['x'] if 'x' in d else convertors.solver_state_to_solver_x_tuple(d['states'][-1].core_profiles.to_solver_state(),names)
        z=np.asarray(fvm_conversions.cell_variable_tuple_to_vec(wx))/scale
        WARM_USED=True
        print('QN_INITIAL_GUESS '+warm,flush=True)
    def unpack(v):
        a=(v*scale).reshape(nchan,-1)
        return tuple(dataclasses.replace(cv,value=jnp.asarray(a[k])) for k,cv in enumerate(x_new_guess))
    calls=0
    fixed_mask=None
    fixed_target=None
    records=[]
    def evaluate(v):
        nonlocal calls,fixed_mask,fixed_target
        x=unpack(v)
        co=coeffs_callback(runtime_params_t_plus_dt,geo_t_plus_dt,solver_state_t_plus_dt,
            x=x,explicit_model_outputs=explicit_model_outputs,model_state=model_state,allow_pereverzev=False)
        m,lv,r,rv=residual_and_loss.theta_method_matrix_equation(dt=dt,x_old=x_old,x_new_guess=x,
            coeffs_old=coeffs_exp,coeffs_new=co,theta_implicit=runtime_params_t_plus_dt.solver.theta_implicit)
        if co.has_internal_boundary_conditions:
            fixed_mask=np.asarray(co.internal_boundary_condition_mask.T).reshape(-1)
            fixed_target=np.asarray(co.internal_boundary_condition_target_vec.T).reshape(-1)/scale
            m,lv,r,rv=residual_and_loss.apply_internal_boundary_conditions(m,lv,r,rv,
                co.internal_boundary_condition_mask,co.internal_boundary_condition_target_vec)
        xa=fvm_conversions.cell_variable_tuple_to_array(x,axis=1)
        f=np.asarray(((m.matvec(xa)+lv)-(r.matvec(olda)+rv)).T).reshape(-1)/scale
        calls+=1
        return f
    def positive(v):
        a=v.reshape(nchan,-1)
        if not np.isfinite(v).all() or not all(np.min(a[k])>0 for k,n in enumerate(names) if n in ('T_i','T_e','n_e')):return False
        if 'T_i' in names and 'T_e' in names:
            physical=(v*scale).reshape(nchan,-1)
            if np.max(physical[names.index('T_i')]/physical[names.index('T_e')])>=4.95:return False
        return True
    jac_kwargs=dict(dt=dt,runtime_params_t_plus_dt=runtime_params_t_plus_dt,geo_t_plus_dt=geo_t_plus_dt,
        x_old=x_old,solver_state_t_plus_dt=solver_state_t_plus_dt,explicit_model_outputs=explicit_model_outputs,
        coeffs_old=coeffs_exp,evolving_names=names,model_state=model_state,models=coeffs_callback.models)
    def physical_matrix(v):
        x=unpack(v)
        co=coeffs_callback(runtime_params_t_plus_dt,geo_t_plus_dt,solver_state_t_plus_dt,
            x=x,explicit_model_outputs=explicit_model_outputs,model_state=model_state,allow_pereverzev=True)
        m,lv,r,rv=residual_and_loss.theta_method_matrix_equation(dt=dt,x_old=x_old,x_new_guess=x,
            coeffs_old=coeffs_exp,coeffs_new=co,theta_implicit=runtime_params_t_plus_dt.solver.theta_implicit)
        if co.has_internal_boundary_conditions:
            m,lv,r,rv=residual_and_loss.apply_internal_boundary_conditions(m,lv,r,rv,
                co.internal_boundary_condition_mask,co.internal_boundary_condition_target_vec)
        perm=np.arange(z.size).reshape(-1,nchan).T.reshape(-1)
        raw=np.asarray(m.to_dense())[np.ix_(perm,perm)]
        B=raw*scale[None,:]/scale[:,None]
        check=np.linspace(0.1,1.0,z.size)
        direct=np.asarray(m.matvec(jnp.asarray((check*scale).reshape(nchan,-1).T))).T.reshape(-1)/scale
        if not np.allclose(B@check,direct,rtol=1e-10,atol=1e-9):
            raise ValueError('Frozen matrix packing disagrees with TORAX matvec')
        return B
    maxiter=int(os.environ.get('REFERENCE_NEWTON_MAXITER','40'))
    maxcalls=int(os.environ.get('REFERENCE_NEWTON_MAXCALLS','110'))
    f=evaluate(z)
    if fixed_mask is not None:
        projected=np.where(fixed_mask,fixed_target,z)
        if np.any(projected!=z):
            print('QN_PROJECT_INTERNAL_BOUNDARY '+json.dumps(dict(indices=np.flatnonzero(fixed_mask).tolist(),targets=fixed_target[fixed_mask].tolist(),max_adjustment=float(np.max(np.abs(projected-z))))),flush=True)
            z=projected
            f=evaluate(z)
    B=None
    repairs=0
    forced_delta=None
    jfnk_uses=0
    for i in range(maxiter):
        norm=float(np.max(np.abs(f))); norm2=float(np.linalg.norm(f))
        rec=dict(iteration=i+1,dt=float(dt),max_scaled_residual=norm,residual_l2=norm2,calls=calls,
            by_channel={n:float(np.max(np.abs(r))) for n,r in zip(names,f.reshape(nchan,-1))})
        records.append(rec)
        print('QN_RESIDUAL '+json.dumps(rec),flush=True)
        snapshot={'x':unpack(z),'residual':f,'dt':float(dt),'target_t':float(runtime_params_t_plus_dt.t),'iteration':i+1,'records':records,'B':B}
        for suffix in ('',f'_t{float(runtime_params_t_plus_dt.t):g}_dt{float(dt):g}'):
            with open(f'/root/shared-nvme/coursework/results/reference_nonlinear_{os.getpid()}{suffix}.pkl','wb') as fh:pickle.dump(snapshot,fh)
        if np.isfinite(norm) and norm<1e-4:
            DIAGNOSTICS.append(dict(converged=True,method='real_QLK_'+os.environ.get('REFERENCE_PRECONDITIONER','surrogate')+'_Broyden',
                iterations=i+1,max_scaled_residual=norm,residual_checks=records,external_evaluations=calls))
            return unpack(z)
        if not np.isfinite(norm) or calls>=maxcalls:break
        if B is None:
            if os.environ.get('REFERENCE_PRECONDITIONER')=='physical':
                B=physical_matrix(z)
            else:
                jac=np.asarray(get_jacobian(x_new_guess_vec=jnp.asarray(z*scale),**jac_kwargs))
                B=jac*scale[None,:]/scale[:,None]
            print('QN_REFRESH_JACOBIAN '+str(i+1),flush=True)
        if os.environ.get('REFERENCE_FORCE_JFNK')=='1':
            from reference_jfnk import direction
            forced_delta,kdiag=direction(evaluate,z,f,B)
            print('QN_JFNK '+json.dumps(kdiag),flush=True)
            if forced_delta is None:break
        if forced_delta is not None:
            delta=forced_delta
            forced_delta=None
        else:
            try:delta=np.linalg.solve(B,-f)
            except np.linalg.LinAlgError:delta=np.linalg.lstsq(B,-f,rcond=1e-10)[0]
        if fixed_mask is not None:delta=np.where(fixed_mask,0.0,delta)
        maxstep=float(np.max(np.abs(delta)))
        if maxstep>1.0:delta/=maxstep
        alpha=1.0
        accepted=None
        best=None
        last_probe=None
        for alpha in (1.0,0.5,0.25,0.125,0.001):
            zn=z+alpha*delta
            if fixed_mask is not None:zn=np.where(fixed_mask,fixed_target,zn)
            if not positive(zn):alpha*=0.5;continue
            try:
                fn=evaluate(zn)
            except Exception as exc:
                if 'QuaLiKiz failed' in str(exc) and 'ERROR STOP' in str(exc):
                    print('QN_REJECT_FORTRAN_NUMERICAL_CANDIDATE '+str(alpha),flush=True)
                    alpha*=0.5
                    continue
                raise
            merit=float(np.linalg.norm(fn))
            if np.isfinite(merit):last_probe=(zn,fn,alpha)
            print('QN_LINESEARCH '+json.dumps(dict(iteration=i+1,alpha=alpha,l2=merit,max_abs=float(np.max(np.abs(fn))))),flush=True)
            if best is None or merit<best[0]:best=(merit,zn,fn,alpha)
            if np.isfinite(merit) and merit<=(1-1e-4*alpha)*norm2:
                accepted=(zn,fn,alpha);break
            alpha*=0.5
        if accepted is None:
            print('QN_LINESEARCH_FAILED',flush=True)
            if last_probe is not None and repairs<3:
                zp,fp,ap=last_probe
                sp=zp-z;yp=fp-f
                if np.dot(sp,sp)>1e-24:
                    B=B+np.outer(yp-B@sp,sp)/np.dot(sp,sp)
                    repairs+=1
                    print('QN_PROBE_SECANT_REPAIR '+json.dumps(dict(repairs=repairs,alpha=ap,directional_merit_derivative=float(np.dot(f,yp)/ap))),flush=True)
                    continue
            if jfnk_uses<1 and os.environ.get('REFERENCE_JFNK_FALLBACK','1')=='1':
                from reference_jfnk import direction
                forced_delta,kdiag=direction(evaluate,z,f,B)
                print('QN_JFNK '+json.dumps(kdiag),flush=True)
                jfnk_uses+=1
                if forced_delta is not None:continue
            break
        zn,fn,alpha=accepted
        s=zn-z;y=fn-f
        # Good Broyden secant update improves the surrogate-only approximation.
        if np.dot(s,s)>1e-24:B=B+np.outer(y-B@s,s)/np.dot(s,s)
        z,f=zn,fn
        repairs=0
    DIAGNOSTICS.append(dict(converged=False,method='real_QLK_'+os.environ.get('REFERENCE_PRECONDITIONER','surrogate')+'_Broyden',
        iterations=len(records),max_scaled_residual=float(np.max(np.abs(f))),residual_checks=records,
        external_evaluations=calls))
    raise ReferenceConvergenceError(json.dumps(DIAGNOSTICS[-1]))
