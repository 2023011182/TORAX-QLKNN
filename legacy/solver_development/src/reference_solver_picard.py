# Copyright 2026. Licensed under Apache License 2.0.
"""Residual-certified Picard integration for external QuaLiKiz references."""
import json
import numpy as np
from torax._src.core_profiles import convertors
from torax._src.fvm import implicit_solve_block, residual_and_loss, fvm_conversions
from torax._src.solver import fixed_point_method
DIAGNOSTICS = []

class ReferenceConvergenceError(RuntimeError):
    """A reference step has failed its actual PDE residual test."""


def adaptive_fixed_point(*, dt, runtime_params_t_plus_dt, geo_t_plus_dt,
                         x_old, x_new_guess, solver_state_t_plus_dt,
                         coeffs_exp, coeffs_callback, explicit_model_outputs,
                         model_state):
    """Use TORAX's original Picard map, stopping on the actual PDE residual."""
    params=runtime_params_t_plus_dt.solver
    names=coeffs_callback.evolving_names
    models=coeffs_callback.models
    scaling=convertors.compute_residual_scaling_vector(names,x_old)
    updates=[]
    residuals=[]
    consecutive=0
    x=x_new_guess
    maxiter=int(params.n_fixed_point_iterations)+1
    for i in range(maxiter):
        coeffs=coeffs_callback(runtime_params_t_plus_dt,geo_t_plus_dt,
                              solver_state_t_plus_dt,x=x,
                              explicit_model_outputs=explicit_model_outputs,
                              model_state=model_state,allow_pereverzev=True)
        y=implicit_solve_block.implicit_solve_block(
            dt=dt,x_old=x_old,x_new_guess=x,coeffs_old=coeffs_exp,
            coeffs_new=coeffs,theta_implicit=params.theta_implicit,
            implicit_solver_type=params.implicit_solver_type)
        rel=[float(np.linalg.norm(np.asarray(b.value)-np.asarray(a.value))/
                   max(np.linalg.norm(np.asarray(b.value)),1e-30)) for a,b in zip(x,y)]
        updates.append(rel)
        x=y
        consecutive=consecutive+1 if max(rel)<1e-3 else 0
        print('FP_UPDATE '+json.dumps(dict(iteration=i+1,dt=float(dt),relative=rel)),flush=True)
        if consecutive>=2 or i==maxiter-1:
            residual=residual_and_loss.theta_method_block_residual(
                x_new_guess_vec=fvm_conversions.cell_variable_tuple_to_vec(x),
                dt=dt,runtime_params_t_plus_dt=runtime_params_t_plus_dt,
                geo_t_plus_dt=geo_t_plus_dt,x_old=x_old,
                solver_state_t_plus_dt=solver_state_t_plus_dt,
                explicit_model_outputs=explicit_model_outputs,
                models=models,coeffs_old=coeffs_exp,evolving_names=names,
                model_state=model_state)
            scaled=np.asarray(residual)/np.asarray(scaling)
            value=float(np.max(np.abs(scaled)))
            residuals.append(dict(iteration=i+1,max_scaled_residual=value,by_channel={name:float(np.max(np.abs(row))) for name,row in zip(names,scaled.reshape(len(names),-1))}))
            print('FP_RESIDUAL '+json.dumps(residuals[-1]),flush=True)
            if np.isfinite(value) and value<1e-4 and consecutive>=2:
                DIAGNOSTICS.append(dict(converged=True,iterations=i+1,
                                        max_scaled_residual=value,all_updates=updates,
                                        residual_checks=residuals))
                return x
    DIAGNOSTICS.append(dict(converged=False,iterations=maxiter,
                            max_scaled_residual=value,all_updates=updates,
                            residual_checks=residuals))
    raise ReferenceConvergenceError(json.dumps(DIAGNOSTICS[-1]))


def install():
    """Install only in the separate non-differentiated reference process."""
    fixed_point_method.fixed_point_method=adaptive_fixed_point
