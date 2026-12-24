"""Direct TORAX theta residual with Pereverzev-preconditioned Anderson updates."""
import os,dataclasses
import numpy as np
from base import rg
import jax
import jax.numpy as j
from torax._src.fvm import residual_and_loss as eq, fvm_conversions as cv
from torax._src.core_profiles import convertors
from torax._src.transport_model import pereverzev
from torax._src.solver import fixed_point_method
env=os.environ
orig=pereverzev.calculate_pereverzev_transport
def taper(runtime_params,geo,core_profiles):
    pv=orig(runtime_params,geo,core_profiles)
    mu=j.clip((geo.rho_face_norm-.14)/.14,0.,1.)
    return jax.tree.map(lambda x:x*mu,pv)
if int(env.get("TAPER","1")):
    pereverzev.calculate_pereverzev_transport=taper
trace=[]
def record(i,jac,delta,audit):
    trace.append((int(i),float(jac),float(delta),np.asarray(audit).tolist()))
    if env.get('DEBUGITER','0')=='1':
        print('iter %d res %.5g correction %.5g'%(i,jac,delta),np.round(audit,6),flush=True)
def solve(*,dt,runtime_params_t_plus_dt,geo_t_plus_dt,x_old,x_new_guess,solver_state_t_plus_dt,coeffs_exp,coeffs_callback,explicit_model_outputs,model_state):
    names=coeffs_callback.evolving_names
    scale=convertors.compute_residual_scaling_vector(names,x_old)
    old=cv.cell_variable_tuple_to_array(x_old,axis=1)
    n=len(names)
    def box(z):
        return tuple(dataclasses.replace(v,value=a) for v,a in zip(x_new_guess,(z*scale).reshape(n,-1)))
    def flat(x):
        return x.T.reshape(-1)/scale
    z0=flat(cv.cell_variable_tuple_to_array(x_new_guess,axis=1))
    def make(co,x):
        m,lv,r,rv=eq.theta_method_matrix_equation(dt=dt,x_old=x_old,x_new_guess=x,coeffs_old=coeffs_exp,coeffs_new=co,theta_implicit=runtime_params_t_plus_dt.solver.theta_implicit)
        if co.has_internal_boundary_conditions:
            m,lv,r,rv=eq.apply_internal_boundary_conditions(m,lv,r,rv,co.internal_boundary_condition_mask,co.internal_boundary_condition_target_vec)
        return m,r.matvec(old)+rv-lv
    def eval_f(z):
        x=box(z)
        co=coeffs_callback(runtime_params_t_plus_dt,geo_t_plus_dt,solver_state_t_plus_dt,
           x=x,explicit_model_outputs=explicit_model_outputs,model_state=model_state,allow_pereverzev=True)
        m,rhs=make(co,x)
        true,b=make(dataclasses.replace(co,d_pereverzev_face=None,v_pereverzev_face=None),x)
        xa=cv.cell_variable_tuple_to_array(x,axis=1)
        res=true.matvec(xa)-b
        dz=-m.solve(res,solver_type=runtime_params_t_plus_dt.solver.implicit_solver_type)
        return flat(res),flat(dz),co.internal_boundary_condition_mask.T.reshape(-1),flat(co.internal_boundary_condition_target_vec)
    depth=int(env.get('DEPTH','9'))
    cap=int(env.get('CAP','26'))
    tol=float(env.get('TOL','0.0001'))
    damp=float(env.get('DAMP','1'))
    reg=float(env.get('REG','1e-7'))
    posmask=j.repeat(j.array([nm!='psi' for nm in names]),z0.size//n)
    hist=j.zeros((depth,z0.size),dtype=z0.dtype)
    def cond(carry):
        k,z,prev,prevdz,hx,hf,best,bestz,last=carry
        return (k<cap)&(best>=tol)&j.isfinite(last)
    def body(carry):
        k,z,prev,prevdz,hx,hf,best,bestz,last=carry
        res,dz,mask,target=eval_f(z)
        a=j.max(j.abs(res))
        score=j.where(k>=2,a,j.inf)
        newbest=j.minimum(best,score)
        newbestz=j.where(score<best,z,bestz)
        d=j.linalg.norm(dz)
        jax.debug.callback(record,k,a,j.max(j.abs(dz)),j.max(j.abs(res.reshape(n,-1)),axis=1),ordered=True)
        sx=j.where(k>0,z-prev,0.)
        sf=j.where(k>0,dz-prevdz,0.)
        hx=j.concatenate([hx[1:],sx[None,:]])
        hf=j.concatenate([hf[1:],sf[None,:]])
        weights=1./j.maximum(j.linalg.norm(hf,axis=1),1e-13)
        f=hf*weights[:,None]
        alpha=j.linalg.solve(f@f.T+reg*j.eye(depth),f@dz)*weights
        update=damp*dz-alpha@(hx+damp*hf)
        update=j.where((j.linalg.norm(update)>8.*d)|(k<1),damp*dz,update)
        frac=j.max(j.where(posmask,j.abs(update)/j.maximum(z,1e-12),0.))
        new=j.where(mask,target,z+update*j.minimum(1.,.28/j.maximum(1e-13,frac)))
        return (k+1,new,z,dz,hx,hf,newbest,newbestz,d)
    res=jax.lax.while_loop(cond,body,(j.array(0),z0,z0,z0,hist,hist,j.array(j.inf),z0,j.array(0.)))
    return box(res[7])
fixed_point_method.fixed_point_method=solve

