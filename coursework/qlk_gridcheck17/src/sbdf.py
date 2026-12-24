"""Second order, linearly stabilized variable-step IMEX-BDF in TORAX conserved variables.
F is the unaltered TORAX physical FV right-hand side including true QuaLiKiz.
We use the stabilizer L only on the second difference. It vanishes at first order
in the profile increment, leaving the physical second-order BDF truncation error.
"""
import os,dataclasses
from base import rg
import jax
import numpy as np
import jax.numpy as j
from torax._src.fvm import residual_and_loss as eq, fvm_conversions as cv, calc_coeffs, discrete_system
from torax._src.core_profiles import convertors
from torax._src.transport_model import pereverzev
from torax._src.solver import fixed_point_method
from torax._src import tridiagonal
env=os.environ
orig=pereverzev.calculate_pereverzev_transport
def taper(runtime_params,geo,core_profiles):
    pv=orig(runtime_params,geo,core_profiles)
    mu=j.clip((geo.rho_face_norm-.14)/.14,0.,1.)
    return jax.tree.map(lambda x:x*mu,pv)
if int(env.get('TAPER','1')):
    pereverzev.calculate_pereverzev_transport=taper
H=None
new_history=None
metrics=[]
def push_history(x,y,f,h):
    global new_history
    new_history=tuple(np.asarray(v).copy() for v in [x,y,f,h])
    if H is None:
        return (*new_history[:-1],np.array(0.,dtype=np.float64))
    return H
def check(*vals):
    metrics.append([np.asarray(v).tolist() for v in vals])

def solve(*,dt,runtime_params_t_plus_dt,geo_t_plus_dt,x_old,x_new_guess,solver_state_t_plus_dt,coeffs_exp,coeffs_callback,explicit_model_outputs,model_state):
    names=coeffs_callback.evolving_names
    scale=convertors.compute_residual_scaling_vector(names,x_old).reshape(len(names),-1).T
    rt=runtime_params_t_plus_dt
    geo=geo_t_plus_dt
    old=cv.cell_variable_tuple_to_array(x_old,axis=1)
    C=coeffs_exp
    def box(z):
        return tuple(dataclasses.replace(v,value=a) for v,a in zip(x_new_guess,z.T))
    tic=j.stack(C.transient_in_cell,axis=-1)
    toc=j.stack(C.transient_out_cell,axis=-1)
    y=tic*old
    phys=dataclasses.replace(C,d_pereverzev_face=None,v_pereverzev_face=None)
    A,b=discrete_system.calc_c(x_old,phys)
    F=(A.matvec(old)+b)/toc
    spec=jax.tree.map(lambda v:jax.ShapeDtypeStruct(v.shape,v.dtype),(old,y,F,dt))
    prior,prior_y,prior_F,old_dt=jax.experimental.io_callback(push_history,spec,old,y,F,dt,ordered=True)
    r=dt/j.where(old_dt>0.,old_dt,j.inf)
    a0=(1+2*r)/(1+r)
    beta=r*r/(1+r)
    xstar=old+r*(old-prior)
    rhsY=((1+r)*y-beta*prior_y+dt*((1+r)*F-r*prior_F))/a0
    # Linear part of the TORAX discrete flux divergence. No added physical source.
    L,_=discrete_system.calc_c(x_old,C)
    mask=C.internal_boundary_condition_mask
    top=rt.pedestal.structure
    nGW=rt.profile_conditions.I_p/1e6/(j.pi*geo.a_minor**2)
    bc={'T_e':top.T_e_top,'T_i':top.T_i_top,'psi':j.array(0.),
        'n_e':j.where(top.n_e_top_is_f_GW,top.n_e_top*nGW,top.n_e_top/1e20)}
    target=j.stack([bc[n] for n in names])[None,:]
    def mass(z):
        ss=convertors.solver_x_tuple_to_solver_state(box(z),names,solver_state_t_plus_dt)
        reduced=calc_coeffs._calc_coeffs_reduced(rt,geo,ss,names)
        return j.stack(reduced.transient_in_cell,axis=-1)
    eye=j.eye(len(names))
    def it(i,z):
        tc=mass(z)
        w=dt/(a0*tc*toc)
        M=tridiagonal.BlockTriDiagonal(
            lower=j.where(mask[1:,:,None],0.,-w[1:,:,None]*L.lower),
            diagonal=j.where(mask[:,:,None],eye[None,:,:],eye[None,:,:]-w[:,:,None]*L.diagonal),
            upper=j.where(mask[:-1,:,None],0.,-w[:-1,:,None]*L.upper))
        rhs=j.where(mask,target,rhsY/tc-w*L.matvec(xstar))
        return M.solve(rhs,solver_type=rt.solver.implicit_solver_type)
    new=jax.lax.fori_loop(0,7,it,old)
    tc=mass(new)
    stab=dt/a0*L.matvec(new-xstar)/toc
    res=j.where(mask,new-target,(tc*new-rhsY-stab)/tc)
    defect=j.where(mask,0.,stab/tc)
    jax.debug.callback(check,j.max(j.abs(res)/scale,axis=0),j.max(j.abs(defect)/scale,axis=0),r,ordered=True)
    return box(new)
fixed_point_method.fixed_point_method=solve

