# Copyright 2026. Licensed under Apache License 2.0.
"""Compare stabilized and physical residuals at an already computed state."""
import reference_generate as rg
from absl import app
import dataclasses
import json
import pickle
import numpy as np
import jax
import jax.numpy as jnp
from torax._src.orchestration.run_simulation import make_step_fn
from torax._src.orchestration import step_function_processing
from torax._src.config import build_runtime_params
from torax._src.core_profiles import updaters,convertors
from torax._src.fvm import calc_coeffs,residual_and_loss,fvm_conversions

def main(argv):
    del argv
    jax.config.update('jax_enable_x64',True)
    jax.config.update('jax_disable_jit',True)
    rg.qtm.QualikizTransportModel._run_qualikiz=rg.checked_run
    path=rg.ROOT/'data/reference/ref_train_20_dt2_fp15_t2.pkl'
    ref=pickle.load(path.open('rb'))
    s0,s1=ref['states'][0:2]
    config=json.loads((rg.ROOT/'configs/reference/ref_train_20_dt2_fp15_t2.json').read_text())
    config['transport']['core_transport_models']['qlknn']['n_max_runs']=1
    cfg=rg.torax.ToraxConfig.from_dict(config)
    step=make_step_fn(cfg)
    provider=step.runtime_params_provider
    models=step.solver.models
    rp0,g0,explicit,edge,modelst=step_function_processing.pre_step(input_state=s0,runtime_params_provider=provider,models=models)
    dt=jnp.asarray(float(s1.t)-float(s0.t))
    rp1,g1,geost=build_runtime_params.step_consistent_runtime_params_and_geometry(t=s1.t,dt=dt,geometry_state=modelst.geometry,runtime_params_provider=provider,geometry_model=models.geometry_model,edge_outputs=edge,core_profiles=s0.core_profiles)
    modelst=dataclasses.replace(modelst,geometry=geost)
    ss0,ss1=updaters.provide_solver_states(dt=dt,runtime_params_t=rp0,runtime_params_t_plus_dt=rp1,geo_t_plus_dt=g1,core_profiles_t=s0.core_profiles)
    names=rp0.numerics.evolving_names
    xo=convertors.solver_state_to_solver_x_tuple(ss0,names)
    xn=convertors.solver_state_to_solver_x_tuple(s1.core_profiles.to_solver_state(),names)
    scale=np.asarray(convertors.compute_residual_scaling_vector(names,xo))
    cb=calc_coeffs.CoeffsCallback(models=models,evolving_names=names)
    co=cb(rp0,g0,ss0,x=xo,explicit_model_outputs=explicit,model_state=modelst,allow_pereverzev=False,explicit_call=True)
    results=[]
    for pere in (False,False,False):
        cn=cb(rp1,g1,ss1,x=xn,explicit_model_outputs=explicit,model_state=modelst,allow_pereverzev=pere)
        lhs,lv,rhs,rv=residual_and_loss.theta_method_matrix_equation(dt=dt,x_old=xo,x_new_guess=xn,coeffs_old=co,coeffs_new=cn,theta_implicit=rp1.solver.theta_implicit)
        if cn.has_internal_boundary_conditions:
            lhs,lv,rhs,rv=residual_and_loss.apply_internal_boundary_conditions(lhs,lv,rhs,rv,cn.internal_boundary_condition_mask,cn.internal_boundary_condition_target_vec)
        xa=fvm_conversions.cell_variable_tuple_to_array(xn,axis=1)
        oa=fvm_conversions.cell_variable_tuple_to_array(xo,axis=1)
        residual=np.asarray(((lhs.matvec(xa)+lv)-(rhs.matvec(oa)+rv)).T).reshape(-1)
        scaled=(residual/scale).reshape(len(names),-1)
        results.append(dict(pereverzev=pere,channels={n:dict(max_abs=float(np.max(np.abs(r))),argmax=int(np.argmax(np.abs(r))),values=r.tolist()) for n,r in zip(names,scaled)}))
    print(json.dumps(results),flush=True)
    (rg.ROOT/'results/reference_full_contour_repeatability.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':app.run(main)
