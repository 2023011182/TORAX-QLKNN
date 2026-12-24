"""Post-selection, no optimization. At each identical initial parameter vector compare the two learning signals on the 117 training windows."""
from paired_training import create_functions,step_lengths,good
from paired_support import *
from jax.flatten_util import ravel_pytree
assert not sys.flags.optimize
info()
K=X/'checks'
lock=K/'locked_models.json'
assert sha(lock)=='9074721757a3b6bd5e355074b5515417b1d525b74f8e0a99c30bd1b4e09bf0ca'
locked=obj(lock)
for k,h in locked['sources'].items():assert sha(X/f'src/{k}.py')==h
assert sha(K/'paired_schedule.npz')==locked['schedule']
with np.load(K/'paired_schedule.npz')as z:
    windows=z['windows'][:117];batches=z['point'][:117]
assert sorted(windows)==list(range(117)) and batches.shape==(117,256)
model,_=q.load_model(X/'weights/A')
wins,_,scales,weights=refs()
train=pointdata('train')
base,step=model_torax()
funcs,auxgrad,_,_=create_functions(base,step,scales,weights,model)
@jax.jit
def describe(g1,g2,ga):
    v1,v2,va=[ravel_pytree(z)[0]for z in (g1,g2,ga)]
    n=jp.linalg.norm
    def cos(u,v):return jp.vdot(u,v)/(n(u)*n(v))
    return dict(trajectory_cos=cos(v1,v2),combined_cos=cos(v1+va,v2+va),single_norm=n(v1),multi_norm=n(v2),aux_norm=n(va),
        single_total=n(v1+va),multi_total=n(v2+va),relative_change=n(v1-v2)/n(v1),norm_ratio=n(v2)/n(v1))
def stat(y):
    y=np.array(y,dtype=np.float64)
    assert len(y) and np.isfinite(y).all()
    return dict(n=len(y),min=float(y.min()),max=float(y.max()),mean=float(y.mean()),
        p10=float(np.quantile(y,.1)),p25=float(np.quantile(y,.25)),median=float(np.median(y)),p75=float(np.quantile(y,.75)),p90=float(np.quantile(y,.9)),
        nonpositive=int((y<=0).sum()))
out=K/'fixed_gradient_diagnostic';out.mkdir(exist_ok=True)
rec_all=[];by={}
for src in ('point','official','random'):
    p=get_params(obj(K/'initialization.json')['weights'][src])
    assert treehash(p)==obj(X/f'runs/{src}/result.json')['key']['initial']
    first=obj(X/f'runs/{src}/history.json')[0];report=[]
    for i,idx in enumerate(windows):
        win=wins[idx]
        entry=dict(root=src,sequence=i+1,window=int(idx),start_s=float(win['times'][0]),power=int(win['power']))
        assert entry['power']in (18,20,22)
        ex=tuple(u[batches[i]]for u in train[:3])+(train[3],)
        (av,sub),ga=auxgrad(p,*ex)
        grads=[];ok=True
        for m in modes:
            (loss,raw),g=funcs[m][1](p,win)
            steps=step_lengths(raw)
            entry[m+'_steps']=sum(steps['accepted'])
            entry[m+'_loss']=float(loss)if np.isfinite(loss)else None
            entry[m+'_valid']=bool(good(steps)and np.isfinite(loss))
            ok &=entry[m+'_valid']
            grads.append(g)
        entry['accepted']=bool(ok)
        if ok:
            desc={k:float(v)for k,v in jax.device_get(describe(*grads,ga)).items()}
            if not np.isfinite(list(desc.values())).all():entry['accepted']=False
            else:
                entry.update(desc)
                entry['aux_loss']=float(av)
                entry['extra_loss']=entry['multi_loss']-entry['single_loss']
                assert abs(entry['combined_cos'])<1.000001 and abs(entry['trajectory_cos'])<1.000001
                if i==0:
                    assert entry['window']==first['index']
                    for md in modes:
                        np.testing.assert_allclose([entry[md+'_total'],entry[md+'_loss'],entry['aux_loss']],[first[md]['grad'],first[md]['loss'],first[md]['aux']],rtol=2e-8,atol=1.e-12)
        report.append(entry)
        if (i+1)%30==0:say('GRADIENT_DIAGNOSTIC',src,i+1,sum(z['accepted']for z in report))
    yes=[z for z in report if z['accepted']]
    stats={k:stat([z[k]for z in yes])for k in ('trajectory_cos','combined_cos','single_norm','multi_norm','norm_ratio','aux_norm','single_total','multi_total','relative_change','single_loss','multi_loss','extra_loss')}
    stats['n_aux_increases_cos']=sum(v['combined_cos']>v['trajectory_cos']for v in yes)
    stats['n_multi_higher_loss']=sum(v['extra_loss']>0 for v in yes)
    stats['excluded']=len(report)-len(yes)
    stats['initial']=treehash(p)
    assert stats['initial']==obj(K/'initialization.json')['weights'][src]['parameters']
    by[src]=stats
    rows(out/(src+'.csv'),report)
    rec_all+=report
    say('INITIAL_GRADIENTS',src,len(yes),*[round(stats[k]['median'],6)for k in ('trajectory_cos','combined_cos','norm_ratio')])
assert len(rec_all)==351 and sha(lock)=='9074721757a3b6bd5e355074b5515417b1d525b74f8e0a99c30bd1b4e09bf0ca'
rows(out/'all_windows.csv',rec_all)
write(out/'summary.json',dict(locked=sha(lock),schedule=locked['schedule'],rows=sha(out/'all_windows.csv'),source=sha(Path(__file__)),profiles=by,
    method='Exploratory derivative comparison with fixed starting weights. Same 117 full training windows, same auxiliary batch per pair. No updates. No held-out cases. The original 16-step limit is unchanged. Incomplete windows excluded pairwise; first accepted step double-checked against original loss and gradient.'))
say('FIXED_GRADIENTS_COMPLETE',len(by),sha(out/'summary.json'))
