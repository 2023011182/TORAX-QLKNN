"""Post hoc duration diagnostic on the pre-existing 19 MW validation split only.
Each score below uses the same end frames 4, 6, ..., 80 s, avoiding a duration imbalance.
This script has no optimizer, does not modify weights, and never reads a held-out trajectory.
"""
from paired_support import *
K=X/'checks'
lock=K/'locked_models.json'
identity='9074721757a3b6bd5e355074b5515417b1d525b74f8e0a99c30bd1b4e09bf0ca'
assert sha(lock)==identity
cfg=info()
assert cfg['val']==[19] and len(cfg['paths'])==8
selection=obj(lock)
for k,h in selection['sources'].items():assert h==sha(X/f'src/{k}.py')
dest=X/'validation/horizon_19'
dest.mkdir(exist_ok=True)
file_val=X/'references/ref_val_19.pkl'
ref=j.load_reference(file_val)
assert int(ref['power_MW'])==19
rules=obj(K/'training_windows.json')
s=np.asarray(rules['scales'])
w=np.asarray(rules['weight'])
assert w.shape==(25,)and np.count_nonzero(w)==16 and np.isclose(w.sum(),1.) and s.shape==(3,)
base,step=model_torax()
advance=make_forward(base,step)
mw=jp.asarray(19.,dtype=jp.float64)
ref_y=np.stack([np.asarray(j.get_profiles(z))for z in ref['states']])
assert ref_y.shape==(41,25,3)and np.isfinite(ref_y).all()
def push(p,x,po,t):
    (st,pst),report=advance(p,mw,x,po,jp.asarray(float(t),dtype=jp.float64))
    n,ok,dt,code,ts,y=jax.device_get(report)
    n,cur=int(n),float(ts)
    actual=np.asarray(dt[:n])
    valid=bool(ok) and int(code)==0 and 1<=n<=16 and np.isfinite(y).all() and np.isfinite(actual).all() and abs(cur-t)<1.e-8 and np.min(y)>0 and abs(actual.sum()-2.)<1.e-8 and (actual>0).all()
    return st,pst,y,bool(valid),n
def calc(data):
    assert data.shape==(39,25,3)
    valid=np.isfinite(data).all(axis=(1,2))
    d=(data-ref_y[2:])[valid]
    stats=dict(n=int(valid.sum()),failed_seconds=(np.arange(4,81,2)[~valid]).tolist())
    if valid.all():
        arr=np.einsum('trv,r->tv',(d/s)**2,w)
        stats.update(score=float(arr.mean()),components=arr.mean(axis=0).tolist(),RMSE=np.sqrt(np.einsum('trv,r->tv',(d/units)**2,w).mean(0)).tolist())
    return stats
rows={}
for name in cfg['paths']:
    p=get_params(selection['paths'][name]['snapshot'])
    key,_,kind=name.partition('_')
    proof=X/f'runs/{key}/val_{kind or "single"}_{120 if kind else 0:03d}.json'
    original=obj(proof)
    assert original['snapshot']['digest']==selection['paths'][name]['snapshot']['digest']or original['snapshot']['parameters']==selection['paths'][name]['snapshot']['parameters']
    a=dest/f'{name}.npz'
    if not a.exists():
        status,y_true,ref0=free(p,ref,advance,s,w)
        assert status['valid_until_s']==original['valid_until_s']and np.array_equal(ref0,ref_y)
        if status['complete']:assert np.isclose(status['score'],original['score'],atol=1.e-10,rtol=1.e-10)
        one=np.full((40,25,3),np.nan)
        two=np.full((39,25,3),np.nan)
        long=np.full((40,25,3),np.nan)
        long[:len(y_true)-1]=y_true[1:]
        counts=np.zeros((40,2),dtype=int)
        for i in range(40):
            st,po,u,ok,counts[i,0]=push(p,ref['states'][i],ref['posts'][i],2*i+2)
            if not ok:continue
            one[i]=u
            if i<39:
                _,_,v,ok2,counts[i,1]=push(p,st,po,2*i+4)
                if ok2:two[i]=v
        assert np.array_equal(one[0],long[0]) and np.array_equal(two[0],long[1])
        with a.open('xb')as f:
            np.savez_compressed(f,reset2=one,reset4=two,continuous=long,counts=counts,t_s=np.arange(4,81,2),reference=ref_y,volume_weight=w,scale=s,model=selection['paths'][name]['snapshot']['parameters'])
    with np.load(a,allow_pickle=False)as z:
        assert str(z['model'])==selection['paths'][name]['snapshot']['parameters'] and np.array_equal(ref_y,z['reference'])
        assert np.array_equal(w,z['volume_weight']) and np.array_equal(s,z['scale'])
        traces=dict(reset2=z['reset2'][1:],reset4=z['reset4'],continuous=z['continuous'][1:])
        rec={k:calc(u)for k,u in traces.items()}
        rec['free_end_s']=int(2*np.isfinite(z['continuous']).all(axis=(1,2)).sum())
        assert rec['free_end_s']==original['valid_until_s']
        if rec['free_end_s']==80:
            err=np.sum(w[None,:,None]*((z['continuous']-ref_y[1:])/s)**2,axis=1)
            assert np.isclose(err.mean(),original['score'],rtol=1.e-10,atol=1.e-11)
        rec.update(archive=sha(a),prior=sha(proof))
        say('HORIZON',name,*[(u,rec[u]['n'],round(rec[u].get('score',-1),8))for u in traces])
        rows[name]=rec
assert sha(lock)==identity
data=dict(analysis='After model lock. Independent 2 and 4 s forecasts versus one 80 s trajectory; identical 39 scoring times 4:2:80 s. 19 MW validation only. No reselection. Whole-set metrics only for complete forecasts.',validation=sha(file_val),script=sha(Path(__file__)),locked=identity,by_path=rows)
save(dest/'summary.json',data)
say('HORIZON_VALIDATED',len(rows),sha(dest/'summary.json'))
