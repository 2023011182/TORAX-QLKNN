import os
os.environ.setdefault('JAX_ENABLE_X64','True')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
os.environ.setdefault('OMP_NUM_THREADS','4')
from pathlib import Path
import json, pickle, dataclasses, time, argparse
import numpy as np
import jax
import torax
from torax import experimental as tx
from torax._src.orchestration import jit_run_loop
from torax._src.output_tools.output import StateHistory
from torax._src.internal_boundary_conditions import builder as ibc_builder
from torax._src.transport_model import qlknn_transport_model as qt
ROOT=Path(__file__).resolve().parents[1]

def config_for(power,solver='newton_raphson',dt=2.):
    cfg=json.loads((ROOT/'configs/baseline.json').read_text())
    cfg['sources']['generic_heat']['P_total']=float(power)*1e6
    cfg['time_step_calculator']['dt']=dt
    cfg['solver']['solver_type']=solver
    cfg['solver']['n_fixed_point_iterations']=int(os.environ.get('COURSEWORK_FP_ITERATIONS',cfg['solver'].get('n_fixed_point_iterations',5)))
    if solver=='linear':
        for k in ('residual_tol','residual_coarse_tol','n_max_iterations','vmap_linesearch','initial_guess_mode'):
            cfg['solver'].pop(k,None)
    return torax.ToraxConfig.from_dict(cfg)

def unstack(tree,n):
    return [jax.tree.map(lambda v: np.asarray(v[i]),tree) for i in range(n)]

def extract_inputs(step,states,power):
    model=qt.get_model(str(ROOT/'weights/A'),'qlknn10d')
    component=qt.QLKNNTransportModel(path=str(ROOT/'weights/A'),name='qlknn10d')
    rows={k:[] for k in ('X','X_raw','t','power','rho','mask','clipped')}
    for state in states:
        state=jax.tree.map(jax.numpy.asarray,state)
        rp=step.runtime_params_provider(state.t)
        tr=rp.transport.core_transport_model_params['qlknn']
        ibc=ibc_builder.build_internal_boundary_conditions(runtime_params=rp,geo=state.geometry,core_profiles=state.core_profiles,pedestal_model_output=state.pedestal_output,internal_boundary_condition_model=step.solver.models.internal_boundary_condition_model,source_profiles=state.core_sources)
        inputs=component._prepare_qualikiz_inputs(transport=tr,geo=state.geometry,core_profiles=state.core_profiles,two_point_mask=ibc.get_two_point_face_mask(state.geometry))
        inputs=dataclasses.replace(inputs,x=inputs.x*inputs.epsilon[-1]/(1/3))
        raw=model.get_model_inputs_from_qualikiz_inputs(inputs)
        actual=qt.clip_inputs(raw,tr.clip_margin,model.inputs_and_ranges) if bool(tr.clip_inputs) else raw
        rho=np.asarray(state.geometry.rho_face_norm)
        valid=(rho>=.25)&(rho<.9)&np.isfinite(np.asarray(actual)).all(axis=1)
        count=len(rho)
        rows['X'].append(np.asarray(actual));rows['X_raw'].append(np.asarray(raw))
        rows['t'].append(np.full(count,float(state.t)));rows['power'].append(np.full(count,power))
        rows['rho'].append(rho);rows['mask'].append(valid);rows['clipped'].append(np.any(np.asarray(raw)!=np.asarray(actual),axis=1))
    return {k:np.concatenate(v) for k,v in rows.items()}

def run_one(power,tag='A',solver='newton_raphson',dt=2.,repeats=0):
    cfg=config_for(power,solver,dt)
    out=ROOT/'results'/tag;out.mkdir(parents=True,exist_ok=True)
    step=tx.make_step_fn(cfg)
    start=time.perf_counter()
    stack,posts,error=jit_run_loop.run_loop(step,max_steps=1000,progress_bar=False,log_timestep_info=True,log_n_steps=10)
    jax.block_until_ready(stack)
    elapsed=time.perf_counter()-start
    n=len(stack.t);states=unstack(stack,n);post_list=unstack(posts,n)
    history=StateHistory(stack,posts,error,cfg)
    tree=history.simulation_output_to_xr()
    dest=out/f'{power:02d}MW.nc';tree.to_netcdf(dest)
    metadata={'power_MW':power,'group':tag,'solver':solver,'nominal_dt':dt,'fixed_point_iterations':int(os.environ.get('COURSEWORK_FP_ITERATIONS',5)),'t_final':float(stack.t[-1]),'accepted_steps':n-1,'wall_with_compile_s':elapsed,'sim_error':str(error),'solver_errors':np.asarray(stack.solver_numeric_outputs.solver_error_state).tolist(),'outer_iterations':np.asarray(stack.solver_numeric_outputs.outer_solver_iterations).tolist(),'dt':np.asarray(stack.dt).tolist(),'jax':jax.__version__,'torax':torax.__version__,'devices':[str(x) for x in jax.devices()]}
    with (out/f'{power:02d}MW.pkl').open('wb') as f:pickle.dump({'states':states,'posts':post_list,'power_MW':power,'metadata':metadata},f)
    (out/f'{power:02d}MW.json').write_text(json.dumps(metadata,indent=2))
    print(json.dumps(metadata),flush=True)
    if str(error)!=str(torax.SimError.NO_ERROR) or not np.isclose(float(stack.t[-1]),80):
        raise RuntimeError(f'incomplete A case {power}: {error}')
    X=extract_inputs(step,states,power)
    np.savez_compressed(out/f'{power:02d}MW_inputs.npz',**X)
    warm=[]
    for i in range(repeats):
        start=time.perf_counter();s,p,e=jit_run_loop.run_loop(step,max_steps=1000,progress_bar=False);jax.block_until_ready(s);warm.append(time.perf_counter()-start)
    metadata['warm_s']=warm
    (out/f'{power:02d}MW.json').write_text(json.dumps(metadata,indent=2))
    return X

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--powers',nargs='+',type=int,default=[18,20,22,19]);parser.add_argument('--tag',default='A');parser.add_argument('--solver',default='newton_raphson');parser.add_argument('--dt',type=float,default=2.);args=parser.parse_args()
    collected={}
    for power in args.powers:
        X=run_one(power,args.tag,args.solver,args.dt)
        split='train' if power in (18,20,22) else 'val' if power==19 else 'test'
        collected.setdefault(split,[]).append(X)
        if args.tag=='A':np.savez_compressed(ROOT/'data'/f'A_inputs_{split}.npz',**{k:np.concatenate([r[k] for r in collected[split]]) for k in X})
    print('BASELINES_DONE',flush=True)
