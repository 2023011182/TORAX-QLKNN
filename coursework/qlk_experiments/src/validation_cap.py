"""Post-selection validation diagnostic. No access to test labels, optimizer or model selection. Original cap 16 remains the decision rule."""
from paired_support import *
cfg=info();K=X/'checks';D=X/'validation/step_count_diagnostic';D.mkdir(exist_ok=True)
h='9074721757a3b6bd5e355074b5515417b1d525b74f8e0a99c30bd1b4e09bf0ca'
lock=K/'locked_models.json';assert sha(lock)==h
models=obj(lock)['paths']
_,ref,s,w=refs()
power=jp.asarray(19.,dtype=jp.float64)
base,step=model_torax()
target=np.stack([np.asarray(j.get_profiles(u))for u in ref['states']])
assert ref['power_MW']==19 and len(ref['states'])==41
@jax.jit
def advance(p,x,post,t):
    x,post,n,ok,dt=j.advance_to(step,j.power_provider(base,p,power),x,post,t,max_steps=128)
    return (x,post),(x.t,n,ok,dt,x.solver_numeric_outputs.solver_error_state,j.get_profiles(x))
records={}
for k in cfg['paths']:
    val=models[k]
    par=get_params(val['snapshot'])
    if k in ('official','point'):
        f=X/f'runs/{k}/val_single_000.json'
    else:
        src,mode=k.split('_')
        f=X/f'runs/{src}/val_{mode}_{val["update"]:03d}.json'
    original=obj(f)
    assert original['snapshot']['parameters']==val['snapshot']['parameters']
    a=[];y=[];st=ref['states'][0];po=ref['posts'][0];reached=0
    for t in range(2,81,2):
        (st,po),meta=advance(par,st,po,jp.asarray(float(t),dtype=jp.float64))
        stop,n,ok,dt,code,yp=jax.device_get(meta)
        allok=bool(ok)and int(code)==0 and abs(float(stop)-t)<1e-8 and np.isfinite(yp).all()and np.min(yp)>0
        row=dict(goal=t,stop=float(stop),accepted=int(n),converged=bool(allok),code=int(code))
        if len(a)<len(original['steps']):
            prior=original['steps'][len(a)]
            prior_dt=np.asarray(prior['dt'])
            row['matches_earlier_steps']=bool(len(prior_dt)<=int(n)and np.allclose(prior_dt,dt[:len(prior_dt)],atol=1.e-9,rtol=1.e-8))
        a.append(row)
        if not allok:break
        reached=t;y.append(yp)
    score=None
    if reached==80:
        err=(np.array(y)-target[1:])/np.asarray(s)
        score=float(np.mean(np.sum(err**2*np.asarray(w)[None,:,None],axis=1)))
    records[k]=dict(standard_valid_to=original['valid_until_s'],standard_score=original['score'],valid_to=reached,score=score,steps=a,standard=sha(f),
        accepted=sum(x['accepted']for x in a),peak_in_interval=max(x['accepted']for x in a),same_prefix=all(r.get('matches_earlier_steps',True)for r in a))
    say('VALIDATION_DIAGNOSTIC',k,original['valid_until_s'],reached,score,records[k]['peak_in_interval'],records[k]['same_prefix'])
    write(D/f'{k}.json',records[k])
assert sha(lock)==h
write(D/'summary.json',dict(locked=h,script=sha(Path(__file__)),stage='Exploratory validation diagnostic, 19 MW only. Checkpoints, solver tolerances and primary scores unchanged. Only max step count changed from 16 to 128.',results=records))
say('CAP_CHECK_FINISHED',len(records))
