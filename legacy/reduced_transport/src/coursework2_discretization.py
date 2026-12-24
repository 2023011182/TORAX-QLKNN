"""Check time discretization with the true closure, independent of training."""
import json
from pathlib import Path
import jax
import numpy as np
import coursework2_sim as sim

root=Path(__file__).resolve().parents[1]/'coursework2'
weights=np.asarray(sim.VOLUMES/sim.VOLUMES.sum())
tests=(17,21,23)
checks={}
for dt in (.025,.005,.0025):
    run=jax.jit(lambda x,p:sim.rollout(None,x,p,lambda _,d:sim.analytic(d),dt,round(2/dt)))
    for power in tests:
        with np.load(root/f'teacher_{power}MW.npz') as data:
            teacher=data['profiles'][::8]
        prediction=np.asarray(run(teacher[0],float(power)))
        error=prediction-teacher[1:]
        rmse=np.sqrt(np.mean(np.einsum('trv,r->tv',error**2,weights),axis=0))
        checks.setdefault(str(power),{})[str(dt)]=rmse.tolist()
        print(dt,power,rmse,flush=True)
for result in checks.values():
    assert max(np.asarray(result['0.0025'])/result['0.005'])<0.6
(root/'validated/student_discretization.json').write_text(json.dumps(checks,indent=2,allow_nan=False))
