"""Official two-sweep Picard/Pereverzev teacher with explicit time-grid audit."""
import reference_generate as rg
import dataclasses,json,os,time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from absl import app
from torax._src.core_profiles import convertors
from torax._src.fvm import fvm_conversions,implicit_solve_block,residual_and_loss
from torax._src.solver import fixed_point_method
RECORDS=[]

def two_sweep_pc(*,dt,runtime_params_t_plus_dt,geo_t_plus_dt,x_old,x_new_guess,
                 solver_state_t_plus_dt,coeffs_exp,coeffs_callback,explicit_model_outputs,model_state):
    x=x_new_guess
    changes=[]
    for _ in range(int(runtime_params_t_plus_dt.solver.n_fixed_point_iterations)+1):
        co=coeffs_callback(runtime_params_t_plus_dt,geo_t_plus_dt,solver_state_t_plus_dt,
            x=x,explicit_model_outputs=explicit_model_outputs,model_state=model_state,allow_pereverzev=True)
        y=implicit_solve_block.implicit_solve_block(dt=dt,x_old=x_old,x_new_guess=x,
            coeffs_old=coeffs_exp,coeffs_new=co,theta_implicit=runtime_params_t_plus_dt.solver.theta_implicit,
            implicit_solver_type=runtime_params_t_plus_dt.solver.implicit_solver_type)
        changes.append([float(np.linalg.norm(np.asarray(b.value)-np.asarray(a.value))/max(np.linalg.norm(np.asarray(b.value)),1e-30)) for a,b in zip(x,y)])
        x=y
    f=residual_and_loss.theta_method_block_residual(x_new_guess_vec=fvm_conversions.cell_variable_tuple_to_vec(x),dt=dt,
        runtime_params_t_plus_dt=runtime_params_t_plus_dt,geo_t_plus_dt=geo_t_plus_dt,x_old=x_old,
        solver_state_t_plus_dt=solver_state_t_plus_dt,explicit_model_outputs=explicit_model_outputs,
        models=coeffs_callback.models,coeffs_old=coeffs_exp,evolving_names=coeffs_callback.evolving_names,model_state=model_state)
    scale=np.asarray(convertors.compute_residual_scaling_vector(coeffs_callback.evolving_names,x_old))
    scaled=np.asarray(f)/scale
    rec={'method':'official_fixed_two_sweep_Picard_Pereverzev','sweeps':len(changes),
         'max_scaled_physical_residual':float(np.max(np.abs(scaled))),
         'physical_residual_by_channel':{n:float(np.max(np.abs(row))) for n,row in zip(coeffs_callback.evolving_names,scaled.reshape(len(changes[0]),-1))},
         'relative_sweep_updates':changes,'strict_root_tolerance_passed':bool(np.max(np.abs(scaled))<1e-4)}
    RECORDS.append(rec)
    print('PC_DIAGNOSTIC '+json.dumps(rec),flush=True)
    return x

def run_grid(grid,label,power=20.0):
    cfg_dict=rg.make_config(power,2.0,1,float(grid[-1]))
    path=rg.ROOT/'data/reference'/f'ref_pc_{power:g}_{label}.pkl'
    config_path=rg.ROOT/'configs/reference'/f'ref_pc_{power:g}_{label}.json'
    config_path.write_text(json.dumps({'torax_config':cfg_dict,'time_grid_s':grid},indent=2))
    cfg=rg.torax.ToraxConfig.from_dict(cfg_dict)
    rg.ACTIVE.update(power_MW=power,target_t=0)
    state,post,step=rg.prepare_simulation(cfg)
    result={'states':[jax.device_get(state)],'posts':[jax.device_get(post)],'power_MW':power,
            'complete':False,'verified':False,'step_records':[],'metadata':{
              'reference_model':'real_QuaLiKiz_2.8.7','protocol':'fixed_two_sweep_Picard_Pereverzev',
              'acceptance':'pending_time_refinement_audit_not_a_converged_physical_PDE_root',
              'n_max_runs':1,'sweeps':2,'theta':1,'chi_pereverzev':30,'D_pereverzev':15,
              'time_grid_s':grid,'label':label,'process_id':os.getpid()}}
    rg.atomic_pickle(path,result)
    for target in grid[1:]:
        rg.ACTIVE.update(power_MW=power,target_t=target)
        before=len(rg.CALLS);started=time.monotonic()
        state,post=step(state,post,max_dt=float(target)-float(state.t))
        state,post=jax.device_get((state,post))
        error=step.check_for_errors(state,post)
        rec={'t':float(state.t),'dt':float(state.dt),'wall_s':time.monotonic()-started,
             'qualikiz_calls':len(rg.CALLS)-before,'error':str(error),'diagnostic':RECORDS[-1]}
        result['step_records'].append(rec)
        if error!=rg.SimError.NO_ERROR or abs(float(state.t)-target)>1e-8:
            result['failure']=rec;rg.atomic_pickle(path,result)
            raise RuntimeError('PC trajectory failed '+json.dumps(rec))
        result['states'].append(state);result['posts'].append(post)
        result['complete']=bool(target==grid[-1])
        rg.atomic_pickle(path,result)
        print('PC_STEP '+json.dumps(rec),flush=True)
    print('PC_COMPLETE '+str(path),flush=True)

def main(argv):
    del argv
    jax.config.update('jax_enable_x64',True);jax.config.update('jax_disable_jit',True)
    rg.qtm.QualikizTransportModel._run_qualikiz=rg.checked_run
    fixed_point_method.fixed_point_method=two_sweep_pc
    coarse=[0,.005,.015,.035,.075,.155,.25,.5,.75,1,1.25,1.5,1.75,2]
    fine=[coarse[0]]
    for a,b in zip(coarse[:-1],coarse[1:]):fine.extend([(a+b)/2,b])
    for label,grid in [('coarse',coarse),('fine',fine)]:run_grid(grid,label)
if __name__=='__main__':app.run(main)
