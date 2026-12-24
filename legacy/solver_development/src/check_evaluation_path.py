import os
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE']='false'
os.environ['JAX_ENABLE_X64']='true'
import pickle,json,time
from pathlib import Path
import numpy as np
import jax
from torax import experimental
import trainable_qlknn as tq
from train_joint import build_step,power_provider
R=Path(__file__).resolve().parents[1]
model,params=tq.load_model(R/'weights/A')
with (R/'results/A/20MW.pkl').open('rb') as f: baseline=pickle.load(f)
step=build_step(R/'configs/baseline.json')
provider=power_provider(step.runtime_params_provider,params,jax.numpy.asarray(20.0))
t=time.perf_counter()
states,posts,idx=experimental.run_loop_jit(step_fn=step,max_steps=1000,runtime_params_overrides=provider,initial_state=baseline['states'][0],initial_post_processed_outputs=baseline['posts'][0])
jax.block_until_ready(states)
i=int(idx)
last=jax.tree.map(lambda x:x[i],states)
error=str(step.check_for_errors(last,jax.tree.map(lambda x:x[i],posts)))
checks={}
for name in ('T_i','T_e','n_e'):
    x=np.asarray(getattr(last.core_profiles.kinetic,name).value)
    y=np.asarray(getattr(baseline['states'][-1].core_profiles.kinetic,name).value)
    checks[name]=float(np.max(np.abs(x-y)/np.maximum(np.abs(y),1e-12)))
result={'time_s':float(last.t),'accepted_steps':i,'sim_error':error,'max_relative_final_profile_differences':checks,'wall_s':time.perf_counter()-t,'purpose':'Validate final evaluation runtime on training-power A baseline, no held-out labels used'}
(R/'results/evaluation_path_check.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
assert float(last.t)==80 and error=='SimError.NO_ERROR' and max(checks.values())<1e-8
