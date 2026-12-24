"""Post hoc B-checkpoint diagnostics on the original training windows."""
import json,pickle
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import coursework2_sim as sim
from coursework2_train import read_teacher, TRAIN, OUT, WEIGHTS, PROFILE_SCALE

with (OUT/'B.pkl').open('rb') as fh:
    b=pickle.load(fh)
refs={p:read_teacher(p) for p in TRAIN}
windows=jnp.stack([refs[p][i:i+3] for p in TRAIN for i in range(39)])
times=jnp.tile(2*jnp.arange(39,dtype=float),3)
powers=jnp.repeat(jnp.asarray(TRAIN,dtype=float),39)

def forecasts(params,window,t,power):
    first=sim.interval(params,window[0],t,power)
    free=sim.interval(params,first,t+2,power)
    reset=sim.interval(params,window[1],t+2,power)
    return first,free,reset

run=jax.jit(jax.vmap(forecasts,in_axes=(None,0,0,0)))
first,free,reset=run(b,windows,times,powers)
def summarize(delta):
    local=jnp.sqrt(jnp.sum(WEIGHTS[None,:,None]*delta**2,axis=1))
    return dict(rms=jnp.sqrt(jnp.mean(local**2,axis=0)).tolist(),median=jnp.median(local,axis=0).tolist(),maximum=jnp.max(local,axis=0).tolist())

def pure_loss(params,window,t,power,reset_second):
    first=sim.interval(params,window[0],t,power)
    second=sim.interval(params,window[1] if reset_second else first,t+2,power)
    errors=jnp.stack((first-window[1],second-window[2]))/PROFILE_SCALE
    return jnp.mean(jnp.sum(WEIGHTS[None,:,None]*errors**2,axis=1))

gradient=jax.jit(jax.grad(pure_loss),static_argnums=4)
checks=[]
for p in TRAIN:
    for t in (0,20,60):
        w=refs[p][t//2:t//2+3]
        a=jax.tree.leaves(gradient(b,w,float(t),float(p),False))
        s=jax.tree.leaves(gradient(b,w,float(t),float(p),True))
        av=np.concatenate([np.asarray(x).ravel() for x in a]);sv=np.concatenate([np.asarray(x).ravel() for x in s])
        checks.append(dict(power_MW=p,start_s=t,cosine=float(av@sv/(np.linalg.norm(av)*np.linalg.norm(sv))), relative_delta_over_single=float(np.linalg.norm(av-sv)/np.linalg.norm(sv))))
result=dict(stage='post hoc; no weights changed; training windows only',samples=len(windows),units=['keV','keV','1e19 m^-3'],first_vs_reference=summarize(first-windows[:,1]),second_continuous_vs_reset=summarize(free-reset),second_reset_vs_reference=summarize(reset-windows[:,2]),gradient_checks=checks)
(OUT/'window_diagnostic.json').write_text(json.dumps(result,indent=2,allow_nan=False))
print(json.dumps(result),flush=True)
