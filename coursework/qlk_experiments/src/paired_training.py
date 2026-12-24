"""Train matched single-interval and free two-interval TORAX rollouts without changing the published MLP architecture."""
from paired_support import *
import optax,pickle
from collections import Counter
assert not sys.flags.optimize
K=X/'checks'
def step_lengths(v):
 n,ok,dts=jax.device_get(v)
 return dict(accepted=n.astype(int).tolist(),success=bool(ok),dt=[[float(h)if np.isfinite(h)else None for h in v[:i]] for v,i in zip(dts,n)])
def good(x):
 return x['success']and len(x['accepted'])==2 and all(0<i<=16 for i in x['accepted'])and all(all(f is not None and f>0 for f in row) and abs(sum(row)-2)<1e-8 for row in x['dt'])
def norms(g):
 return {name:float(optax.global_norm(v))for name,v in g.items()}
def create_functions(base,step,s,w,model):
 # Both modes use original TORAX, the same parameters at both times, all subnetworks and the same minibatches.
 def make(md):
    def trajectory(p,win):
        return j.trajectory_loss(p,win,base,step,s,w,md)
    return jax.jit(trajectory),jax.jit(jax.value_and_grad(trajectory,has_aux=True))
 funcs={k:make('single' if k=='single' else 'C')for k in modes}
 def aux(p,x,y,mask,scale):
    f,g=q.point_loss(p,x,y,mask,scale,model)
    return .0875*f+.0125*g,(f,g)
 tx=optax.chain(optax.clip_by_global_norm(1.),optax.adam(learning_rate=1e-6,b1=.9,b2=.999,eps=1e-8))
 @jax.jit
 def update(p,state,gt,ga):
    g=jax.tree.map(jp.add,gt,ga)
    updates,state=tx.update(g,state,p)
    new=optax.apply_updates(p,updates)
    return new,state,optax.global_norm(g),{n:optax.global_norm(x)for n,x in gt.items()},{n:optax.global_norm(x)for n,x in g.items()}
 return funcs,jax.jit(jax.value_and_grad(aux,has_aux=True)),tx,update
def agreement(ag,fd):
 return float(abs(ag-fd)/max(abs(ag),abs(fd),1e-14))
def perturb(p,path,h):
 a,b,c,idx=path
 updated={**p}
 layers=dict(p[a]['params']); parts=dict(layers[b])
 parts[c]=parts[c].at[idx].add(h)
 layers[b]=parts;updated[a]={'params':layers}
 return updated
def max_param(g,names):
 candidates=[]
 for name in names:
    for lay,row in g[name]['params'].items():
        for key,v in row.items():
            z=np.asarray(v)
            m=np.unravel_index(np.argmax(abs(z)),z.shape)
            candidates.append((float(z[m]),(name,lay,key,tuple(int(x)for x in m))))
 return max(candidates,key=lambda z:abs(z[0]))
def checkgrad(init,wins,funcs,train,auxgrad):
 dst=K/'derivatives'
 dst.mkdir(exist_ok=True)
 p=init['point']
 control=K/'derivative_report.json'
 if control.exists():
    done=obj(control);assert done['passed'] and done['init']==treehash(p)and done['code']==sha(Path(__file__))
    return
 evidence=[]
 names={k:[n for n in p if k in n]for k in ('itg','tem','etg','gamma')}
 assert all(names.values())and len(sum(names.values(),[]))==8
 point=tuple(t[:256] for t in train[:3])+(train[3],)
 (lp,_),ga=auxgrad(p,*point)
 val,path=max_param(ga,names['gamma'])
 assert np.isfinite(val) and abs(val)>1e-12
 for h in [1e-4,1e-5,1e-6]:
    vp,vm=[float(auxgrad(perturb(p,path,h*u),*point)[0][0])for u in (+1,-1)]
    fd=(vp-vm)/(2*h)
    evidence.append(dict(mode='aux',branch='gamma',window=None,param=path,h=h,ad=val,fd=fd,relative=agreement(val,fd),same_steps=True))
 assert min(z['relative']for z in evidence)<1.e-4
 results={}
 for md in modes:
    objective,grad=funcs[md]
    required={'itg','tem','etg'}
    # Pre-specified training-only probes spanning powers, before any optimizer update.
    for ix in [9,58,106,5,79,38,41,77,115,0,20,28,51,65,91,100,116]:
        win=wins[ix]
        (loss,raw),gradp=grad(p,win)
        meta=step_lengths(raw)
        g=norms(gradp)
        valid=good(meta)and np.isfinite(loss)and all(math.isfinite(v)for v in g.values())
        say('DERIVATIVE_PROBE',md,ix,meta['accepted'],valid)
        if not valid:continue
        for name in sorted(required):
            val,path=max_param(gradp,names[name])
            if abs(val)<1e-10:continue
            eligible=[]
            for h in (1.e-4,1.e-5,1.e-6):
                (lp,ap),(lm,am)=[objective(perturb(p,path,h*u),win)for u in (+1,-1)]
                a,b=map(step_lengths,[ap,am])
                same=a==meta==b and bool(np.isfinite(lp)&np.isfinite(lm))
                fd=(float(lp)-float(lm))/(2*h) if same else None
                e=agreement(val,fd) if same else None
                evidence.append(dict(mode=md,branch=name,window=ix,power=int(win['power']),initial_s=int(win['times'][0]),
                    param=path,h=h,ad=val,fd=fd,relative=e,same_steps=same,original=meta,positive=a,negative=b))
                if same and fd*val>0 and e<.05:eligible.append(e)
            if len(eligible)>=2:
                results[md+'_'+name]=dict(probe=ix,relative_min=min(eligible),matching_scales=len(eligible))
                required.remove(name)
        write(dst/(md+'_completed.json'),dict(rows=evidence,remaining=sorted(required)))
        if not required:break
    if required:raise RuntimeError(('No verified nonzero derivative for these modes',md,sorted(required)))
 save(control,dict(passed=True,checks=results,init=treehash(p),records=evidence,code=sha(Path(__file__)),
    interpretation='Two or more matched perturbation scales per transport branch with common accepted dt, sign agreement and relative discrepancy below 0.05. This local check does not cover all clipping boundaries.'))
 say('DERIVATIVE_PASSED',len(evidence))
def finite(x):
 v=float(x)
 return v if math.isfinite(v)else None
def resume_file(f,data):
 tmp=f.with_name(f.name+'.saving')
 with tmp.open('wb')as g:pickle.dump(jax.device_get(data),g,protocol=5)
 tmp.replace(f)
def fit(src,init,model,wins,val,s,w,functions,auxgrad,tx,update,forward,training,pointval,schedule_data):
 directory=X/'runs'/src;directory.mkdir(exist_ok=True)
 done=directory/'result.json'
 ids,batches,sh=schedule_data
 initial=init[src]
 key=dict(initial=treehash(initial),schedule=sh,src=src,driver=sha(Path(__file__)),support=sha(X/'src/paired_support.py'),training=sha(K/'training_gate.json'))
 if done.exists():
    assert obj(done)['key']==key
    return obj(done)
 latest=directory/'resume.pkl'
 if latest.exists():
    with latest.open('rb')as f:d=pickle.load(f)
    assert d['key']==key
    state=jax.tree.map(jp.asarray,d['state'])
    history=d['history'];validations=d['validations'];elapsed=d['elapsed'];first=d['first']
    say('RESUME_PAIR',src,len(history))
 else:
    state={m:(initial,tx.init(initial))for m in modes}
    history=[];validations=[];elapsed={m:0. for m in modes};first={}
 start=time.perf_counter()
 def checkpoint():
    data=dict(key=key,state=state,history=history,validations=validations,elapsed=elapsed,first=first)
    resume_file(latest,data)
    write(directory/'progress.json',dict(key=key,updates=len(history),last=history[-1:]or[],updated=now()))
 def validate(i):
    for m in modes:
        p=state[m][0]
        f=directory/f'{m}_{i:03d}.pkl'
        snapshot=store_params(f,p)
        result,_,_=free(p,val,forward,s,w)
        ff,gg=q.point_loss(p,*pointval,model)
        assert np.isfinite([float(ff),float(gg)]).all()
        item=dict(mode=m,update=i,snapshot=snapshot,point_val=[float(ff),float(gg)],**result)
        validations.append(item)
        write(directory/f'val_{m}_{i:03d}.json',item)
        say('VALIDATE',src,m,i,result['score'],result['valid_until_s'],result['n_steps'])
    checkpoint()
 if len(validations)==0:validate(0)
 for i in range(len(history),120):
    win=wins[ids[i]]
    point=tuple(x[batches[i]]for x in training[:3])+(training[3],)
    detail=dict(update=i+1,index=int(ids[i]),power=int(win['power']),start_s=int(win['times'][0]),timestamp=now())
    nxt={}
    for m in (modes if i%2==0 else modes[::-1]):
        p,os0=state[m]
        t0=time.perf_counter()
        (loss,raw),gt=functions[m][1](p,win)
        (loss_aux,fg),ga=auxgrad(p,*point)
        new,state_new,magnitude,nt,nn=update(p,os0,gt,ga)
        jax.block_until_ready((new,magnitude,loss,loss_aux,fg,raw))
        seconds=time.perf_counter()-t0
        elapsed[m]+=seconds
        trace=step_lengths(raw)
        detail[m]=dict(loss=finite(loss),aux=finite(loss_aux),flux=finite(fg[0]),gamma=finite(fg[1]),
            grad=finite(magnitude),trajectory_grads={k:finite(v) for k,v in nt.items()},total_grads={k:finite(v)for k,v in nn.items()},
            seconds=seconds,**trace)
        if not good(trace)or any(detail[m][k]is None for k in ('loss','aux','grad','flux','gamma')):
            write(directory/f'unaccepted_{i+1:03d}_{m}.json',detail)
            checkpoint()
            raise RuntimeError(('unaccepted training interval or gradient',src,m,i+1,ids[i],trace))
        nxt[m]=(new,state_new)
        if i==0:
            first[m]=dict(before=float(loss+loss_aux),after=finite(functions[m][0](new,win)[0]+auxgrad(new,*point)[0][0]),
                changed=changed(changes(initial,new)))
            assert first[m]['changed']>0
    state=nxt
    history.append(detail)
    if (i+1)%5==0 or i==0:
        say('TRAINING_PAIR',src,i+1,int(ids[i]),round(detail['single']['loss'],8),round(detail['multi']['loss'],8),round(time.perf_counter()-start,2))
    if (i+1)%20==0:validate(i+1)
    elif (i+1)%5==0 or i==0:checkpoint()
 assert len(history)==120 and len(validations)==14
 rows(directory/'training.csv',[dict(update=r['update'],power=r['power'],start_s=r['start_s'],index=r['index'],mode=m,**r[m]) for r in history for m in modes])
 rows(directory/'validation.csv',[{k:v for k,v in r.items()if k not in ('steps','snapshot')}for r in validations])
 write(directory/'history.json',history)
 chosen={}
 for m in modes:
    best=[r for r in validations if r['mode']==m and r['complete'] and r['score']is not None]
    ok=bool(best)
    # A model with no complete validation trajectory is a recorded failure; only its final iterate may be diagnosed.
    v=min(best,key=lambda r:(r['score'],r['update'])) if best else [r for r in validations if r['mode']==m][-1]
    selected=get_params(v['snapshot'])
    final_changes=changes(initial,state[m][0])
    selected_changes=changes(initial,selected)
    say('CHECKPOINT',src,m,v['update'],v['score'],changed(final_changes),changed(selected_changes))
    assert changed(final_changes)==64
    chosen[m]=dict(snapshot=v['snapshot'],update=v['update'],score=v['score'],complete_validation_found=ok,
        changes_final=final_changes,changes_selected=selected_changes,total_seconds=elapsed[m],final_layers_changed=changed(final_changes),
        selected_layers_changed=changed(selected_changes),n_accepted=sum(sum(r[m]['accepted'])for r in history),
        n_intervals_split=sum(h>1 for r in history for h in r[m]['accepted']),n_windows_split=sum(max(r[m]['accepted'])>1 for r in history),
        warm_ms=float(np.median([r[m]['seconds']for r in history[4:]])*1000),first_update=first[m])
 data=dict(key=key,choice=chosen,history=sha(directory/'history.json'),updates=len(history),done_utc=now())
 save(done,data)
 return data
def main():
 cfg=info()
 model,init=source_weights()
 wins,val,s,w=refs()
 data=schedule()
 train=pointdata('train');pointval=pointdata('val')
 assert np.array_equal(train[3],pointval[3])
 base,step=model_torax()
 forward=make_forward(base,step)
 funcs,auxgrad,tx,update=create_functions(base,step,s,w,model)
 say('START_GRADIENT_AUDIT',now())
 checkgrad(init,wins,funcs,train,auxgrad)
 paths={}
 for z in ('official','point'):
    paths[z]=dict(snapshot=obj(K/'initialization.json')['weights'][z],update=0 if z=='official' else obj(X/'results/B_DONE.json')['selected_update'])
 failed=[]
 for src in sources:
    try:
        result=fit(src,init,model,wins,val,s,w,funcs,auxgrad,tx,update,forward,train,pointval,data)
        for m in modes:paths[src+'_'+m]=result['choice'][m]
    except Exception as e:
        import traceback
        traceback.print_exc()
        say('PAIR_FAILED',src,type(e).__name__,str(e)[:120])
        failed.append(src)
 if failed:raise RuntimeError(('At least one incomplete pair',failed))
 assert set(paths)==set(cfg['paths'])
 for z,v in paths.items():get_params(v['snapshot'])
 lock=X/'checks/locked_models.json'
 save(lock,dict(paths=paths,schedule=data[2],protocol=sha(X/'configs/comparison_protocol.json'),gradient=sha(K/'derivative_report.json'),
    results={k:sha(X/f'runs/{k}/result.json')for k in sources},sources={k:sha(X/f'src/{k}.py')for k in ('paired_training','paired_support','train_joint','trainable_qlknn','train_offline')}))
 say('ALL_MODELS_LOCKED',len(paths),sha(lock),now())
if __name__=='__main__':main()
