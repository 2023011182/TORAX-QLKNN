# Copyright 2026. Licensed under Apache License 2.0.
"""QLKNN Jacobian as a numerical preconditioner for exact QuaLiKiz roots.

This module does not evaluate or replace the target QuaLiKiz residual.
Returned rows and columns use TORAX's official packed solver coordinates.
"""
import dataclasses
import functools
import json
from pathlib import Path
import jax
import numpy as np
import torax
from torax import experimental
from torax._src.fvm import residual_and_loss
ROOT=Path(__file__).resolve().parents[1]


@functools.lru_cache(maxsize=1)
def _models_and_provider():
    cfg=json.loads((ROOT/'configs/baseline.json').read_text())
    step=experimental.make_step_fn(torax.ToraxConfig.from_dict(cfg))
    return step.solver.models,step.runtime_params_provider


def _residual(x_new_guess_vec,dt,runtime_params_t_plus_dt,geo_t_plus_dt,x_old,
              solver_state_t_plus_dt,explicit_model_outputs,coeffs_old,
              model_state,models,evolving_names):
    return residual_and_loss.theta_method_block_residual(
        x_new_guess_vec=x_new_guess_vec,dt=dt,
        runtime_params_t_plus_dt=runtime_params_t_plus_dt,geo_t_plus_dt=geo_t_plus_dt,
        x_old=x_old,solver_state_t_plus_dt=solver_state_t_plus_dt,
        explicit_model_outputs=explicit_model_outputs,models=models,
        coeffs_old=coeffs_old,evolving_names=evolving_names,model_state=model_state)


_compiled_jacobian=jax.jit(jax.jacfwd(_residual,argnums=0),static_argnames=('models','evolving_names'))
_compiled_residual=jax.jit(_residual,static_argnames=('models','evolving_names'))


def _arguments(x_new_guess_vec,dt,runtime_params_t_plus_dt,geo_t_plus_dt,x_old,
               solver_state_t_plus_dt,explicit_model_outputs,coeffs_old,
               evolving_names,model_state,models=None):
    surrogate_models,provider=_models_and_provider()
    if models is not None:
        surrogate_models=dataclasses.replace(models,transport_model=surrogate_models.transport_model)
    nn_transport=provider(runtime_params_t_plus_dt.t).transport
    runtime=dataclasses.replace(runtime_params_t_plus_dt,transport=nn_transport)
    return dict(x_new_guess_vec=x_new_guess_vec,dt=dt,runtime_params_t_plus_dt=runtime,
                geo_t_plus_dt=geo_t_plus_dt,x_old=x_old,
                solver_state_t_plus_dt=solver_state_t_plus_dt,
                explicit_model_outputs=explicit_model_outputs,coeffs_old=coeffs_old,
                model_state=model_state,models=surrogate_models,evolving_names=evolving_names)


def get_jacobian(x_new_guess_vec,dt,runtime_params_t_plus_dt,geo_t_plus_dt,x_old,
                 solver_state_t_plus_dt,explicit_model_outputs,coeffs_old,
                 evolving_names,model_state,models=None):
    """Return dF_NN/dx in solver coordinates, without any extra row scaling.

    For z=x/scale and r=F/scale, use Jz=J*scale[None,:]/scale[:,None].
    Callers must verify convergence with the original QuaLiKiz residual.
    """
    arguments=_arguments(x_new_guess_vec,dt,runtime_params_t_plus_dt,geo_t_plus_dt,
                         x_old,solver_state_t_plus_dt,explicit_model_outputs,
                         coeffs_old,evolving_names,model_state,models)
    # The reference process disables JIT globally for external Fortran calls.
    # This isolated pure-JAX NN residual can be compiled safely on its own.
    with jax.disable_jit(False):
        vector=arguments.pop('x_new_guess_vec')
        result=_compiled_jacobian(vector,**arguments)
        result.block_until_ready()
    result=np.asarray(result)
    if result.shape!=(x_new_guess_vec.size,x_new_guess_vec.size) or not np.isfinite(result).all():
        raise ValueError('Nonfinite or malformed surrogate Jacobian.')
    return result


def get_surrogate_residual(**kwargs):
    """Return NN residual solely for validation of the surrogate derivative."""
    arguments=_arguments(**kwargs)
    with jax.disable_jit(False):
        result=_compiled_residual(**arguments)
        result.block_until_ready()
    return np.asarray(result)
