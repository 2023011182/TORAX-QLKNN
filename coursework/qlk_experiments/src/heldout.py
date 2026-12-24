"""Held-out evaluation. Fit code never imports this module. It requires a locked final selection before reading test labels."""
from paired_support import *
import pickle
from collections import defaultdict
from itertools import product
M=X/'metrics'
def locked():
    final=obj(X/'checks/ready_for_training.json')
    assert final['audit']==sha(X/'src/release_protocol.py')
    assert set(final['numerics'])=={str(p)for p in range(17,24)}
    assert all(sha(R/(k+'MW')/'SHA256SUMS')==v['manifest']for k,v in final['numerics'].items())
    assert sha(R/'diagnostics/independent_flux_reviews/summary.json')==final['replay']
    assert sha(R/'diagnostics/record_integrity/summary.json')==final['records']
    cfg=info()
    lock=X/'checks/locked_models.json'
    content=obj(lock)
    assert set(content['paths'])==set(cfg['paths'])and len(content['paths'])==8
    for k,h in content['sources'].items():assert h==sha(X/f'src/{k}.py')
    for name,h in content['results'].items():assert h==sha(X/f'runs/{name}/result.json')
    assert sha(X/'configs/comparison_protocol.json')==content['protocol']
    assert sha(X/'checks/paired_schedule.npz')==content['schedule']
    models={z:get_params(content['paths'][z]['snapshot'])for z in cfg['paths']}
    save(M/'selection_seal.json',dict(locked=sha(lock),archived=sha(X/'checks/ready_for_training.json'),
        protocol=content['protocol'],test=cfg['test'],purpose='Evaluate each chosen checkpoint on previously unseen profiles and the existing point split. Never pass test scores to selection.'))
    return cfg,models
def crossing(x,y,tau):
    i=np.flatnonzero((y[:-1]<=tau)&(y[1:]>tau))
    if len(i)==0 or not y[0]<=tau:return None
    a=int(i[0])
    return float(x[a]+(x[a+1]-x[a])*(tau-y[a])/(y[a+1]-y[a]))
def points(cfg,models):
    f=X.parent/'data/point_test.npz'
    assert sha(f)==cfg['points']['test']['hash']
    with np.load(f,allow_pickle=False)as z:
        x=z['X'];y=z['Y'];m=z['mask'];s=z['scales'];idx=z['grid_indices'];indices=z['row_id']
        scan=z['is_threshold_scan'];near=z['is_nearest_match']
        assert tuple(z['output_names'])==tuple(q.OUTPUT_NAMES) and tuple(z['feature_names'])==tuple(q.FEATURE_NAMES)
    assert x.shape==(4000,9) and y.shape==m.shape==(4000,8) and np.array_equal(s,np.asarray(pointdata('train')[-1]))
    model,_=q.load_model(X/'weights/A')
    pred=jax.jit(lambda p:q.predict(p,jp.asarray(x),model))
    z={k:np.asarray(pred(p))for k,p in models.items()}
    common=m&np.isfinite(y)&np.logical_and.reduce([np.isfinite(v)for v in z.values()])
    threshold=obj(X/'configs/offline_protocol.json')['threshold_flux_GB']
    assert threshold==1.e-4
    out=[];scans=[];missing=[];summary=[]
    for k,v in z.items():
        for maskname,mask in [('all',np.ones(len(y),bool)),('neighbors',near.astype(bool)),('gradient_scan',scan.astype(bool))]:
            for i,col in enumerate(q.OUTPUT_NAMES):
                good=common[:,i]&mask
                bad=mask&m[:,i]&~np.isfinite(v[:,i])
                diff=v[good,i]-y[good,i]
                row=dict(path=k,subset=maskname,channel=col,n=int(good.sum()),nonfinite=int(bad.sum()),scale=float(s[i]))
                if np.any(good):
                    rmse=float(np.sqrt(np.mean(diff**2)))
                    row.update(mae=float(np.mean(abs(diff))),rmse=rmse,nRMSE=rmse/float(s[i]),bias=float(diff.mean()))
                    if i in (0,3,6):
                        stable=good&(y[:,i]<=threshold)
                        hits=int((v[stable,i]>threshold).sum())
                        row.update(stable=int(stable.sum()),false_positives=hits,false_positive_rate=hits/int(stable.sum()) if stable.sum()else None)
                out.append(row)
        mean=float(np.mean([r['nRMSE']for r in out if r['path']==k and r['subset']=='all' and r['channel']!='gamma_max']))
        summary.append(dict(path=k,mean_7_nRMSE=mean,mean_8_nRMSE=float(np.mean([r['nRMSE']for r in out if r['path']==k and r['subset']=='all'])),
            gamma_nRMSE=next(a['nRMSE']for a in out if a['path']==k and a['subset']=='all'and a['channel']=='gamma_max'),finite=int(np.isfinite(v).sum()),entries=int(v.size)))
    for col,axis in [(0,1),(3,2),(6,2)]:
        ch=q.OUTPUT_NAMES[col];lines=defaultdict(list)
        for i,g in enumerate(np.delete(idx,axis,1)):
            if common[i,col]:lines[tuple(g.tolist())].append(i)
        use=0
        for fid,g in sorted(lines.items()):
            if len(g)!=12 or len(set(idx[g,axis]))!=12:continue
            g=np.array(g)[np.argsort(x[g,axis])]
            xx=x[g,axis]
            assert np.min(np.diff(xx))>0 and np.all(np.ptp(np.delete(x[g],axis,axis=1),axis=0)<1e-10)
            base=crossing(xx,y[g,col],threshold)
            use+=1
            oracle={k:crossing(xx,v[g,col],threshold)for k,v in z.items()}
            group='-'.join(map(str,fid))
            available=base is not None and all(m is not None for m in oracle.values())
            for k,t in oracle.items():
                scans.append(dict(path=k,channel=ch,axis=q.FEATURE_NAMES[axis],grid=group,reference=base,prediction=t,all_estimable=available,
                    abs_error=abs(t-base)if base is not None and t is not None else None))
        for k in models:
            sw=[a for a in scans if a['channel']==ch and a['path']==k and a['reference']is not None]
            errs=[a['abs_error']for a in sw if a['abs_error']is not None]
            shared=[a['abs_error']for a in sw if a['all_estimable']]
            missing.append(dict(path=k,channel=ch,full_scans=use,ref_cross=len(sw),missing=len(sw)-len(errs),joint=len(shared),
                missing_fraction=1.-len(errs)/len(sw)if sw else None,conditional_mae=float(np.mean(errs))if errs else None,
                shared_mae=float(np.mean(shared))if shared else None))
    np.savez_compressed(M/'point_outputs.npz',row_id=indices,common=common,**z)
    rows(M/'channels.csv',out);rows(M/'point_average.csv',summary);rows(M/'threshold_summary.csv',missing)
    if scans:rows(M/'threshold_lines.csv',scans)
    write(M/'point_metrics.json',dict(source=sha(f),predictions=sha(M/'point_outputs.npz'),channels=out,summary=summary,
        threshold=threshold,scans=missing,units='GB for heat and particle channels, native normalized growth for gamma',source_weights=sha(M/'selection_seal.json')))
    say('POINT_SCORED',len(models),int(common.sum()),len(scans))
def get_test(p,w):
    assert p in (17,21,23)
    d=R/f'{p}MW'
    assert sha(d/'SHA256SUMS')==obj(X/'checks/ready_for_training.json')['numerics'][str(p)]['manifest']
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=d,check=True)
    with (d/'torax_states_2s.pkl').open('rb') as f:raw=pickle.load(f)
    assert raw['power_MW']==p and len(raw['states'])==41 and len(raw['posts'])==41
    # A saved state after t=0 can only contribute a target value, never a restart.
    with np.load(d/'reference_2s.npz',allow_pickle=False)as a:
        assert np.array_equal(a['t_s'],np.arange(0,81,2))
        y=np.stack([a[k]for k in ('T_i_keV','T_e_keV','n_e_m3')],axis=-1)
        assert np.array_equal(y,np.stack([j.get_profiles(u)for u in raw['states']]))
        rho=a['rho'];vol=np.array(a['volume_m3'])
    mask=(rho>=.25)&(rho<.9)
    wt=vol*mask
    wt=wt/wt.sum(axis=1,keepdims=True)
    np.testing.assert_allclose(wt,np.broadcast_to(w,wt.shape),rtol=1e-12,atol=1.e-14)
    return raw,rho,wt
def calc(y,ref,wt):
    e=(y[1:]-ref[1:len(y)])/units
    w=wt[1:len(y)]
    assert e.shape[:2]==w.shape
    squares=np.einsum('tij,ti->tj',e*e,w)
    bias=np.einsum('tij,ti->tj',e,w)
    return np.sqrt(squares),bias
def trajectories(cfg,models):
    _,val,s,w=refs()
    base,step=model_torax()
    forward=make_forward(base,step)
    # Compilation and one 19 MW replay in a new process, no optimizer or selection.
    cold,_,_=free(models['official'],val,forward,s,w)
    say('COMPILE_PLUS_VALIDATION',cold['complete'],cold['seconds'],cold['score'])
    write(M/'compilation_19.json',cold)
    data={};profiles={};trace=[];summary=[];common=[]
    names=list(models)
    for mw in cfg['test']:
        ref,rho,wt=get_test(mw,np.asarray(w))
        for key in names:
            p=models[key];runs=[]
            status=None
            k=f'{key}_{mw}'
            series=M/f'profiles_{k}.npz';store=M/f'free_{k}.json'
            if store.exists()and series.is_file():
                status=obj(store)
                assert status['bound']==sha(M/'selection_seal.json')and status['script']==sha(Path(__file__))and status['profiles']==sha(series)
                with np.load(series)as a:y,true=a['prediction'],a['reference']
            else:
                for r in range(3):
                    a,yp,target=free(p,ref,forward,s,w)
                    if not runs:
                        y,true=yp,target
                    else:
                        assert len(y)==len(yp)and a['complete']==runs[0]['complete']
                        np.testing.assert_allclose(yp,y,rtol=1e-8,atol=1e-12)
                    runs.append(a)
                    if not a['complete']:break
                assert len(runs)==3 or not runs[0]['complete']
                np.savez_compressed(series,prediction=y,reference=true,t_s=np.arange(len(y))*2,rho=rho,weight=wt)
                status=dict(path=key,power=mw,complete=runs[0]['complete'],runs=runs,profiles=sha(series),bound=sha(M/'selection_seal.json'),
                    script=sha(Path(__file__)))
                write(store,status)
            first=status['runs'][0];done=first['complete']
            assert np.array_equal(y[0],true[0]) and len(true)==41
            row=dict(path=key,MW=mw,completed=done,valid_until_s=first['valid_until_s'],steps=first['n_steps'],split_intervals=first['intervals_split'],
                inferred_retries=first['retries'],error_code=first['reason']['code']if not done else 0,solver_score=first['score'],
                runtime_median_seconds=float(np.median([v['seconds']for v in status['runs']]))if done else None)
            rm,bi=calc(y,true,wt)
            for l,(u,v)in enumerate(zip(rm,bi),1):
                trace.append(dict(path=key,MW=mw,completed=done,t_s=l*2,**{'rmse_'+name:float(ui)for name,ui in zip(fields,u)},**{'bias_'+name:float(vi)for name,vi in zip(fields,v)}))
            if done:
                assert len(y)==41 and all(z['complete'] for z in status['runs'])
                err=np.sqrt(np.mean(rm**2,axis=0))
                for label,ee,bb in zip(fields,err,np.mean(bi,axis=0)):
                    row['rmse_'+label]=float(ee);row['bias_'+label]=float(bb)
                recomputed=np.mean((err*units/np.asarray(s))**2)
                assert np.isclose(recomputed,first['score'],rtol=1e-11,atol=1e-14)
            data[key,mw]=row;summary.append(row)
            say('EVALUATED',key,mw,done,first['valid_until_s'],first['n_steps'],first['score'])
        profiles[mw]=rho
    comparisons=[];aggregate=[]
    def report(keys,label):
        shared=[p for p in cfg['test']if all(data[k,p]['completed']for k in keys)]
        for key in keys:
            a=dict(scope=label,path=key,common_powers=shared,n=len(shared),success=sum(data[key,p]['completed']for p in cfg['test']))
            for field in ('solver_score','runtime_median_seconds',*['rmse_'+f for f in fields],*['bias_'+f for f in fields]):
                a[field]=float(np.mean([data[key,u][field]for u in shared]))if shared else None
            aggregate.append(a)
        return shared
    common=report(names,'all')
    main=report(['official','point','point_multi'],'primary')
    report([k for k in names if 'random'not in k],'pretrained')
    for src in sources:
        report([src+'_single',src+'_multi'],src+'_pair')
    for a,b in [('official','point'),('point','point_multi'),('official','point_multi'),('point','point_single'),('official','official_multi'),
        ('official','official_single'),('official_multi','point_multi'),('random_multi','point_multi')]+[(src+'_single',src+'_multi')for src in sources]:
        valid=[p for p in cfg['test']if data[a,p]['completed']and data[b,p]['completed']]
        if not valid:continue
        for field in ['solver_score']+['rmse_'+f for f in fields]:
            for k in valid+['paired_mean']:
                pool=valid if k=='paired_mean' else [k]
                u,v=[float(np.mean([data[n,p][field]for p in pool]))for n in (a,b)]
                comparisons.append(dict(first=a,second=b,field=field,power=k,n=len(pool),base=u,new=v,reduction=u-v,reduction_pct=100.*(u-v)/u if u>0 else None))
    rows(M/'trajectories.csv',summary)
    if trace:rows(M/'time_traces.csv',trace)
    if comparisons:rows(M/'paired_contrasts.csv',comparisons)
    rows(M/'aggregate.csv',aggregate)
    write(M/'trajectory_metrics.json',dict(primary=main,complete_all=common,results=summary,aggregate=aggregate,contrasts=comparisons,denominator=3,
        run_scope='2,4,...80 s. Reset only at t=0, 25 cells, 0.25 <= rho < 0.9, normalized volumes, equally weighted cases. Evaluate three warmed runs with synchronization. Backtracks inferred from accepted step sizes only if every step ratio is an exact power of three.',hash=sha(M/'selection_seal.json')))
    say('EVALUATION_DONE',len(summary),len(common),len(main))
if __name__=='__main__':
 cfg,models=locked()
 points(cfg,models)
 trajectories(cfg,models)
