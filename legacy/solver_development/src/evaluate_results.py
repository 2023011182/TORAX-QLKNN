"""Locked trajectory metrics, always reporting incomplete trajectories."""
from pathlib import Path
import pickle,json,csv
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
VARIABLES=('T_i','T_e','n_e')
UNITS=('keV','keV','1e19 m^-3')
FACTORS=np.array([1.,1.,1e19])
TIMES=np.arange(2.,80.001,2.)

def profiles(bundle):
    states=bundle['states']
    t=np.array([float(s.t) for s in states])
    if len(t)==0 or not np.isfinite(t).all() or np.any(np.diff(t)<=0):raise ValueError('Non-monotonic or invalid trajectory times')
    y=np.stack([np.stack([np.asarray(getattr(s.core_profiles.kinetic,k).value) for k in VARIABLES]) for s in states])/FACTORS[None,:,None]
    return t,y

def interpolate(t,y,target):
    if target.min()<t.min()-1e-8 or target.max()>t.max()+1e-8:raise ValueError('No extrapolation allowed')
    return np.stack([np.stack([np.interp(target,t,y[:,k,r]) for r in range(y.shape[2])],axis=-1) for k in range(3)],axis=1)

def load(path):
    with Path(path).open('rb') as f:return pickle.load(f)

def score(reference,prediction):
    if not prediction.get('states'):
        return {'complete':False,'reason':'no valid states','sim_error':prediction.get('metadata',{}).get('sim_error')},None
    tr,yr=profiles(reference);tp,yp=profiles(prediction)
    if not np.allclose(np.asarray(reference['states'][0].geometry.rho_norm),np.asarray(prediction['states'][0].geometry.rho_norm),rtol=0,atol=1e-12):raise ValueError('Radial grids differ')
    physical=bool(np.all(yp>0))
    official=prediction.get('metadata',{}).get('sim_error','SimError.NO_ERROR')
    complete=bool(tp[-1]>=80.-1e-8 and np.isfinite(yp).all() and physical and official=='SimError.NO_ERROR')
    result={'complete':complete,'last_time_s':float(tp[-1]),'accepted_steps':len(tp)-1,'sim_error':official,'positive_profiles':physical,'failed_time_s':prediction.get('metadata',{}).get('failed_time_s')}
    numeric=[s.solver_numeric_outputs for s in prediction['states'][1:]]
    result['backtracks']=int(sum(max(0,int(s.outer_solver_iterations)-1) for s in numeric))
    result['nonzero_solver_errors']=int(sum(int(s.solver_error_state)!=0 for s in numeric))
    result['nonfinite_values']=int(np.count_nonzero(~np.isfinite(yp)))
    result['complete']=complete and result['nonzero_solver_errors']==0
    target=TIMES[TIMES<=min(tp[-1],tr[-1])+1e-8]
    if len(target)==0:return result,None
    yr=interpolate(tr,yr,target);yp=interpolate(tp,yp,target)
    geo=reference['states'][0].geometry
    rho=np.asarray(geo.rho_norm);dv=np.diff(np.asarray(geo.volume_face))
    mask=(rho>=.25)&(rho<.9)
    error=yp-yr
    valid=mask[None,None,:]&np.isfinite(error)
    weighted=np.where(valid,dv[None,None,:],0)
    den=np.sum(weighted,axis=-1)
    mse=np.divide(np.sum(np.where(valid,error**2,0)*weighted,axis=-1),den,out=np.full(den.shape,np.nan),where=den>0)
    bias=np.divide(np.sum(np.where(valid,error,0)*weighted,axis=-1),den,out=np.full(den.shape,np.nan),where=den>0)
    rmse=[float(np.sqrt(np.mean(mse[np.isfinite(mse[:,k]),k]))) if np.isfinite(mse[:,k]).any() else None for k in range(3)]
    result['rmse']=dict(zip(VARIABLES,rmse))
    result['finite_scoring_cell_fraction']={k:float(valid[:,i,:].sum()/max(len(target)*mask.sum(),1)) for i,k in enumerate(VARIABLES)}
    result['scored_times']=len(target)
    result['full_trajectory_score']=bool(result['complete'] and len(target)==len(TIMES))
    return result,{'time':target,'rmse':np.sqrt(mse),'bias':bias,'central_bias':error[:,:,0],'rho':rho,'reference':yr,'prediction':yp,'mask':mask}

def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":11,"axes.labelsize":11,"axes.titlesize":11,"legend.fontsize":9})
    groups=('A','B','C','single'); rows=[];curves={}
    for power in (17,21,23):
        refpath=ROOT/'data/reference'/f'ref_test_{power}.pkl'
        if not refpath.exists():raise FileNotFoundError(refpath)
        reference=load(refpath)
        if not reference.get('complete') or not reference.get('verified') or float(reference['states'][-1].t)<80-1e-8:raise ValueError(f'Unverified/incomplete reference: {refpath}')
        for group in groups:
            path=ROOT/'results'/group/f'{power:02d}MW.pkl'
            if not path.exists():
                rows.append({'power_MW':power,'group':group,'complete':False,'reason':'missing trajectory'});continue
            result,curve=score(reference,load(path));result.update(power_MW=power,group=group)
            rows.append(result);curves[(power,group)]=curve
    out=ROOT/'results/evaluation';out.mkdir(parents=True,exist_ok=True)
    summary={'cases':rows,'units':dict(zip(VARIABLES,UNITS)),'score_times_s':TIMES.tolist(),'mask':'0.25 <= rho < 0.9','success':{g:sum(r.get('complete',False) for r in rows if r['group']==g)/3 for g in groups}}
    common=[p for p in (17,21,23) if all(any(r['group']==g and r['power_MW']==p and r.get('full_trajectory_score',False) for r in rows) for g in groups)]
    summary['common_complete_powers']=common
    abc=[p for p in (17,21,23) if all(any(r['group']==g and r['power_MW']==p and r.get('full_trajectory_score',False) for r in rows) for g in ('A','B','C'))]
    summary['common_complete_ABC_powers']=abc
    summary['mean_rmse_ABC']={g:{v:float(np.mean([r['rmse'][v] for r in rows if r['group']==g and r['power_MW'] in abc])) for v in VARIABLES} for g in ('A','B','C')} if abc else {}
    summary['mean_rmse']={g:{v:float(np.mean([r['rmse'][v] for r in rows if r['group']==g and r['power_MW'] in common])) for v in VARIABLES} for g in groups} if common else {}
    comparisons=[]
    for base in ('A','B','single'):
        paired=[p for p in (17,21,23) if all(any(r['group']==g and r['power_MW']==p and r.get('full_trajectory_score',False) for r in rows) for g in (base,'C'))]
        for p in paired:
            a=next(r for r in rows if r['group']==base and r['power_MW']==p); c=next(r for r in rows if r['group']=='C' and r['power_MW']==p)
            comparisons.append({'baseline':base,'power_MW':p,'absolute_reduction':{v:a['rmse'][v]-c['rmse'][v] for v in VARIABLES},'relative_reduction_pct':{v:100*(a['rmse'][v]-c['rmse'][v])/a['rmse'][v] if a['rmse'][v] else None for v in VARIABLES}})
    summary['C_paired_comparisons']=comparisons
    (out/'metrics.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    for (power,group),curve in curves.items():
        if curve is not None:np.savez_compressed(out/f'curves_{group}_{power}MW.npz',**curve)
    for p in (17,21,23):
        fig,axs=plt.subplots(1,3,figsize=(10,3.7),constrained_layout=True)
        for g in groups:
            q=curves.get((p,g))
            if q is None:continue
            for k,(v,u) in enumerate(zip(VARIABLES,UNITS)):axs[k].plot(q['time'],q['rmse'][:,k],label=g);axs[k].set(title=v,xlabel='Physical time [s]',ylabel=f'RMSE [{u}]')
        axs[-1].legend();fig.suptitle(f'Held-out ITER case: {p} MW');fig.savefig(out/f'rmse_{p}MW.png',dpi=180);plt.close(fig)
        fig,axs=plt.subplots(3,3,figsize=(10,8),constrained_layout=True)
        for g in groups:
            q=curves.get((p,g))
            if q is None:continue
            for j,time in enumerate((10.,40.,80.)):
                if q['time'][-1]<time:continue
                i=int(np.argmin(abs(q['time']-time)))
                for k,v in enumerate(VARIABLES):
                    ax=axs[k,j];ax.plot(q['rho'],q['prediction'][i,k],label=g)
                    if g=='A':ax.plot(q['rho'],q['reference'][i,k],'k--',label='QuaLiKiz reference')
                    ax.set(title=f'{v}, t={time:g} s',xlabel='Normalized radius',ylabel=UNITS[k])
        axs[0,-1].legend();fig.savefig(out/f'profiles_{p}MW.png',dpi=180);plt.close(fig)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
