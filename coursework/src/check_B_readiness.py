"""Free 80-second B runs on training/validation powers only, no reselection."""
import os
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE']='false'
os.environ['JAX_ENABLE_X64']='true'
import pickle,json,time,hashlib
from pathlib import Path
import numpy as np
import jax
from torax import experimental
import trainable_qlknn as tq
from train_joint import build_step,power_provider
R=Path(__file__).resolve().parents[1];out=R/'results/B_readiness';out.mkdir(exist_ok=True)
params=tq.load_params(R/'weights/B.pkl');ckpt_hash=hashlib.sha256((R/'weights/B.pkl').read_bytes()).hexdigest();step=build_step(R/'configs/baseline.json')
for power in (20,19):
 with (R/f'results/A/{power:02d}MW.pkl').open('rb') as f: baseline=pickle.load(f)
 provider=power_provider(step.runtime_params_provider,params,jax.numpy.asarray(float(power)))
 start=time.perf_counter()
 states,posts,idx=experimental.run_loop_jit(step_fn=step,max_steps=1000,runtime_params_overrides=provider,initial_state=baseline['states'][0],initial_post_processed_outputs=baseline['posts'][0])
 jax.block_until_ready(states);elapsed=time.perf_counter()-start;i=int(idx)
 ss=[jax.tree.map(lambda x:np.asarray(x[j]),states) for j in range(i+1)];pp=[jax.tree.map(lambda x:np.asarray(x[j]),posts) for j in range(i+1)]
 error=str(step.check_for_errors(jax.tree.map(jax.numpy.asarray,ss[-1]),jax.tree.map(jax.numpy.asarray,pp[-1])))
 numeric=[s.solver_numeric_outputs for s in ss[1:]]
 checks={name:{'nonfinite_count':int(sum(np.count_nonzero(~np.isfinite(np.asarray(getattr(s.core_profiles.kinetic,name).value))) for s in ss)),'nonpositive_count':int(sum(np.count_nonzero(np.asarray(getattr(s.core_profiles.kinetic,name).value)<=0) for s in ss)),'final_min':float(np.min(np.asarray(getattr(ss[-1].core_profiles.kinetic,name).value))),'final_max':float(np.max(np.asarray(getattr(ss[-1].core_profiles.kinetic,name).value)))} for name in ['T_i','T_e','n_e']}
 result={'group':'B','power_MW':power,'t_final':float(ss[-1].t),'accepted_steps':i,'sim_error':error,'backtracks':sum(max(0,int(s.outer_solver_iterations)-1) for s in numeric),'nonzero_solver_errors':sum(int(s.solver_error_state)!=0 for s in numeric),'wall_s':elapsed,'profiles':checks,'checkpoint_sha256':ckpt_hash,'dt':[float(s.dt) for s in ss],'purpose':'Training/validation free-run readiness only. Does not reselect B and does not use held-out reference labels.'}
 result['complete']=bool(abs(float(ss[-1].t)-80)<1e-8 and error=='SimError.NO_ERROR' and result['nonzero_solver_errors']==0 and all(v['nonfinite_count']==0 and v['nonpositive_count']==0 for v in checks.values()))
 (out/f'{power}.json').write_text(json.dumps(result,indent=2));pickle.dump({'states':ss,'posts':pp,'power_MW':power,'metadata':result},(out/f'{power}.pkl').open('wb'),protocol=5)
 print('B_READINESS',json.dumps(result),flush=True)
