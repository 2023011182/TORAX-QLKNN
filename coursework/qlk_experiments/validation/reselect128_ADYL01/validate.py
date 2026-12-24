# Exploratory reselection at cap 128, 19 MW only
from paired_support import *
cfg=info();K=X/'checks';D=Path(__file__).parent;D.mkdir(exist_ok=True)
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
for f in sorted(X.glob('runs/*/val_*_[0-9][0-9][0-9].json')):
    k=f.parent.name+'_'+f.stem[4:]
    val=obj(f)
    par=get_params(val['snapshot'])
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
assert len(records)==42
selected={}
for path in cfg['paths']:
    if path in ('point','official'):
        selected[path]=models[path]['snapshot']
        continue
    group={k:v for k,v in records.items() if k.startswith(path+'_') and v['valid_to']==80}
    assert group
    best=min(group,key=lambda k:(group[k]['score'],k))
    source,mode,u=best.split('_')
    selected[path]=obj(X/f'runs/{source}/val_{mode}_{u}.json')['snapshot']
    say('SELECT',path,len(group),best,group[best]['score'],models[path]['update'])
write(D/'summary.json',dict(original_lock=h,driver=sha(Path(__file__)),results=records,selected=selected))
say('DONE',len(records))
