"""Secondary sensitivity to the reference time grid, evaluated only after final held-out scores are sealed."""
from pathlib import Path
import sys,os,hashlib,json,csv,subprocess
import numpy as np
X=Path(__file__).resolve().parents[1]
M=X/'metrics'
K=X/'checks'
R=X.parent/'qlk_reference/deliverables'
assert not sys.flags.optimize and X.name=='qlk_experiments'
def obj(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
    raw=json.dumps(x,allow_nan=False,ensure_ascii=False,sort_keys=True,indent=2)+'\n'
    if not p.exists():
        with p.open('x')as f:f.write(raw)
    assert p.read_text()==raw
lock=K/'locked_models.json'
assert sha(lock)=='9074721757a3b6bd5e355074b5515417b1d525b74f8e0a99c30bd1b4e09bf0ca'
gate=obj(K/'ready_for_training.json')
seal=obj(M/'selection_seal.json')
assert seal['locked']==sha(lock)and seal['archived']==sha(K/'ready_for_training.json')
assert seal['test']==[17,21,23]
checks=K/'recomputed_metrics.json'
assert checks.is_file()
t=obj(M/'trajectory_metrics.json')
assert t['hash']==sha(M/'selection_seal.json')and len(t['results'])==24
scores={(v['path'],v['MW']):v for v in t['results']}
models=list(obj(lock)['paths'])
fields=['T_i_keV','T_e_keV','n_e_m3']
tick=np.arange(0,81,2)
scale=np.array(obj(K/'training_windows.json')['scales'])
assert np.isfinite(scale).all()and min(scale)>0 and scale.shape==(3,)
convert=np.array([1.,1.,1.e19])
comparisons=[('official','point'),('point','point_multi'),('point','point_single')]+[(s+'_single',s+'_multi')for s in ['official','point','random']]
allpaths=[];paired=[];residuals=[]
def score(delta,w):
    assert delta.shape==(40,25,3)
    mse=(np.sum((delta/scale)**2*w[:,:,None],axis=1))
    rmse=np.sqrt(np.mean(np.sum((delta/convert)**2*w[:,:,None],axis=1),axis=0))
    return dict(S=float(mse.mean()),channel_mse=mse.mean(0).tolist(),rmse=rmse.tolist(),
        quarters=mse.reshape(4,10,3).mean((1,2)).tolist(),last=mse[-1].mean().item(),frame=mse.mean(axis=1))
def numbers(z):return {k:v for k,v in z.items()if k!='frame'}
def contrast(a,b):
    u,v=a['S'],b['S']
    return dict(first=u,second=v,absolute_gain=u-v,reduction_pct=100*(u-v)/u if u!=0 else None,
        channel_contribution=((np.array(a['channel_mse'])-b['channel_mse'])/3).tolist(),
        quarter_gain=(np.array(a['quarters'])-b['quarters']).tolist(),better=int((a['frame']>b['frame']).sum()),
        equal=int((a['frame']==b['frame']).sum()),worse=int((a['frame']<b['frame']).sum()))
for mw in seal['test']:
    p=R/f'{mw}MW'
    assert sha(p/'SHA256SUMS')==gate['numerics'][str(mw)]['manifest']
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=p,check=True)
    with np.load(p/'reference_2s.npz',allow_pickle=False)as a,np.load(p/'coarse_all_steps.npz',allow_pickle=False)as b:
        ix=np.searchsorted(b['t_s'],tick)
        assert np.array_equal(b['t_s'][ix],tick)and np.array_equal(a['t_s'],tick)
        rho=a['rho']
        assert np.array_equal(rho,b['rho']) and np.allclose(a['volume_m3'],b['volume_m3'][ix],rtol=1.e-12,atol=1.e-12)
        mask=(rho>=.25)&(rho<.90)
        vol=a['volume_m3']*mask
        wt=vol/vol.sum(1,keepdims=True)
        w=wt[1:]
        fine=np.stack([a[k]for k in fields],axis=-1)
        coarse=np.stack([b[k][ix]for k in fields],axis=-1)
    assert np.array_equal(fine[0],coarse[0]) and mask.sum()==16
    residuals.append(dict(mw=mw,coarse_vs_fine=numbers(score((coarse-fine)[1:],w)),source=sha(p/'SHA256SUMS')))
    records={}
    for k in models:
        x=M/f'profiles_{k}_{mw}.npz'
        status=obj(M/f'free_{k}_{mw}.json')
        assert sha(x)==status['profiles']and status['bound']==sha(M/'selection_seal.json')
        main=scores[k,mw]
        if not main['completed']:continue
        with np.load(x,allow_pickle=False)as a:
            assert np.array_equal(a['reference'],fine)and np.array_equal(a['t_s'],tick)
            assert np.allclose(a['weight'],wt,rtol=1e-12,atol=1.e-14)
            pred=a['prediction']
        assert np.array_equal(pred[0],fine[0])
        pf,pc=[score((pred-y)[1:],w)for y in (fine,coarse)]
        assert np.isclose(pf['S'],main['solver_score'],rtol=1e-11,atol=1e-14)
        records[k]=(pf,pc,pred)
        allpaths.append(dict(mw=mw,path=k,fine=numbers(pf),coarse=numbers(pc),profile_sha=sha(x)))
    for prev,nxt in comparisons:
        if prev not in records or nxt not in records:continue
        u,v=records[prev],records[nxt]
        f,c=contrast(u[0],v[0]),contrast(u[1],v[1])
        shift=score((u[2]-v[2])[1:],w)
        # Simultaneously changing the label for both models leaves only the common cross term.
        predicted_shift=2*np.mean(np.einsum('trv,trv,tr->tv',(u[2]-v[2])[1:]/scale,(fine-coarse)[1:]/scale,w))
        np.testing.assert_allclose(c['absolute_gain']-f['absolute_gain'],predicted_shift,rtol=1.e-7,atol=1.e-12)
        paired.append(dict(mw=mw,first=prev,second=nxt,fine=f,coarse=c,sign_change=bool(np.sign(f['absolute_gain'])!=np.sign(c['absolute_gain'])),separation=numbers(shift)))
summary=[]
for prev,nxt in comparisons:
    pairs=[p for p in paired if p['first']==prev and p['second']==nxt]
    if not pairs:continue
    z=dict(first=prev,second=nxt,common=[p['mw']for p in pairs])
    for grid in ('fine','coarse'):
        a,b=[float(np.mean([p[grid][name]for p in pairs]))for name in ('first','second')]
        z[grid]=dict(first=a,second=b,absolute_gain=a-b,reduction_pct=100*(a-b)/a if a else None,
            channels=np.mean([p[grid]['channel_contribution']for p in pairs],axis=0).tolist(),
            quarters=np.mean([p[grid]['quarter_gain']for p in pairs],axis=0).tolist(),
            better=sum(p[grid]['better']for p in pairs),worse=sum(p[grid]['worse']for p in pairs),n=40*len(pairs))
    summary.append(z)
    print('REFERENCE_SENSITIVITY',prev,nxt,z['common'],*[round(z[x]['reduction_pct'],7)for x in ('fine','coarse')],flush=True)
data=dict(scope='Secondary analysis of fixed predictions after locked blind test. Only reference changed on the same 40 exact two-second times. Scales, volumes, completion and checkpoints unchanged. No new model training or checkpoint comparison.',reference=residuals,rows=allpaths,paired=paired,summary=summary,
    source_hash=sha(M/'trajectory_metrics.json'),lock=sha(lock),check=sha(checks),analysis=sha(Path(__file__)))
save(M/'reference_sensitivity.json',data)
print('SENSITIVITY_COMPLETE',len(allpaths),len(paired),sha(M/'reference_sensitivity.json'))
