"""Secondary comparison at fixed weights after the official held-out test and its independent audit."""
from paired_support import *
import pickle
M=X/'metrics'
K=X/'checks'
lock=K/'locked_models.json'
lockhash='9074721757a3b6bd5e355074b5515417b1d525b74f8e0a99c30bd1b4e09bf0ca'
assert sha(lock)==lockhash
cfg=info()
gate=obj(K/'ready_for_training.json')
seal=M/'selection_seal.json'
assert obj(seal)['locked']==lockhash and obj(seal)['archived']==sha(K/'ready_for_training.json')
audit=K/'recomputed_metrics.json'
assert audit.is_file()
primary=obj(M/'trajectory_metrics.json')
assert primary['hash']==sha(seal) and len(primary['results'])==24
if all(r['completed']for r in primary['results']):
    say('NO_STEP_CAP_FAILURE',24)
    sys.exit(0)
models=obj(lock)['paths']
V=Path(__file__).parent/'summary.json'
chosen=obj(V)['selected']
out=V.parent/'retest'
out.mkdir(exist_ok=True)
_,_,s,w=refs()
base,step=model_torax()
@jax.jit
def advance(p,power,x,post,t):
    x,post,n,ok,dt=j.advance_to(step,j.power_provider(base,p,power),x,post,t,max_steps=128)
    return (x,post),(x.t,n,ok,dt,x.solver_numeric_outputs.solver_error_state,j.get_profiles(x))
rows_diag=[]
for mw in (17,21,23):
    d=R/f'{mw}MW'
    assert sha(d/'SHA256SUMS')==gate['numerics'][str(mw)]['manifest']
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=d,check=True)
    with (d/'torax_states_2s.pkl').open('rb')as f:ref=pickle.load(f)
    assert ref['power_MW']==mw and len(ref['states'])==41
    power=jp.asarray(float(mw),dtype=jp.float64)
    for k in cfg['paths']:
        std=M/f'free_{k}_{mw}.json'
        prof=M/f'profiles_{k}_{mw}.npz'
        doc=obj(std)
        assert sha(prof)==doc['profiles'] and doc['bound']==sha(seal)
        orig=doc['runs'][0]
        with np.load(prof,allow_pickle=False)as z:
            target=z['reference'];prefix=z['prediction']
        par=get_params(chosen[k])
        st=ref['states'][0];po=ref['posts'][0];y=[np.asarray(j.get_profiles(st))]
        history=[];end=0
        for t in range(2,81,2):
            (st,po),meta=advance(par,power,st,po,jp.asarray(float(t),dtype=jp.float64))
            stop,n,ok,dt,code,yp=jax.device_get(meta)
            n=int(n);duration=np.array(dt[:n],float)
            valid=bool(ok)and int(code)==0 and 0<n<=128 and abs(float(stop)-t)<1.e-8 and np.isfinite(yp).all()and np.min(yp)>0
            valid=valid and np.isfinite(duration).all()and (duration>0).all() and abs(duration.sum()-2.)<1.e-8
            rec=dict(goal=t,stop=float(stop)if np.isfinite(stop)else None,accepted=n,converged=bool(valid),code=int(code))
            if len(history)<len(orig['steps']):
                earlier=np.array(orig['steps'][len(history)]['dt'],float)
                rec['same_steps']=bool(len(earlier)<=n and np.allclose(earlier,duration[:len(earlier)],atol=1.e-9,rtol=1.e-8))
            history.append(rec)
            if not valid:break
            y.append(yp);end=t
        y=np.stack(y);score=None;rmse=None
        prefix_ok=len(y)>=len(prefix)and np.allclose(y[:len(prefix)],prefix,rtol=1e-8,atol=1.e-12)
        if end==80:
            err=y[1:]-target[1:]
            mse=np.mean(np.einsum('trv,r->tv',err**2,np.array(w)),axis=0)
            score=float(np.mean(mse/np.array(s)**2));rmse=(np.sqrt(mse)/units).tolist()
        if orig['complete'] and chosen[k]['digest']==models[k]['snapshot']['digest']:assert prefix_ok and end==80 and np.isclose(score,orig['score'],rtol=1e-9,atol=1e-12)
        row=dict(mw=mw,path=k,initial_valid_until_s=orig['valid_until_s'],initial_score=orig['score'],updated_end_s=end,
            score=score,rmse=rmse,peak_steps=max(v['accepted']for v in history),same_prefix=bool(prefix_ok),all_prior_dt_matched=all(v.get('same_steps',True)for v in history),
            accepted=sum(v['accepted']for v in history),history=history,original=sha(std))
        np.savez_compressed(out/f'profiles_{k}_{mw}.npz',prediction=y,reference=target)
        row['prediction_sha']=sha(out/f'profiles_{k}_{mw}.npz')
        rows_diag.append(row)
        say('STEP_LIMIT_TEST',k,mw,orig['valid_until_s'],end,score,row['peak_steps'],prefix_ok)
assert sha(lock)==lockhash
write(out/'summary.json',dict(lock=lockhash,driver=sha(Path(__file__)),core=sha(M/'trajectory_metrics.json'),audit=sha(audit),
    validation=sha(V),note='Exploratory 128 step reselection on 19 MW, all test powers recomputed.',records=rows_diag))

assert len(rows_diag)==24
for k in cfg['paths']:
    q=[r for r in rows_diag if r['path']==k and r['updated_end_s']==80]
    say('SUMMARY',k,len(q),np.mean([z['rmse'] for z in q],axis=0),np.mean([z['score'] for z in q]))
say('FINISHED')
