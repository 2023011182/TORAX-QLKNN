"""B: full-layer fine tuning against independent public QuaLiKiz labels."""
import os,time,json,csv,hashlib
from pathlib import Path
os.environ.setdefault('JAX_ENABLE_X64','true')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
import jax
import jax.numpy as jnp
import optax
from trainable_qlknn import load_model,predict,save_params,parameter_counts
ROOT=Path(__file__).resolve().parents[1]
def normtree(t):return float(np.sqrt(sum(np.asarray(x*x).sum() for x in jax.tree.leaves(t))))
def main():
 os.chdir(ROOT);cfg=json.loads(Path('configs/offline_protocol.json').read_text());seed=cfg['seed']
 tr=np.load('data/point_train.npz');va=np.load('data/point_val.npz')
 if len(tr['X'])<128 or len(va['X'])<32:raise RuntimeError('Not enough independent group-disjoint rows')
 if np.intersect1d(tr['row_id'],va['row_id']).size:raise RuntimeError('Train-validation row leakage')
 train={k:jnp.asarray(tr[k]) for k in ['X','Y','mask','scales']};val={k:jnp.asarray(va[k]) for k in ['X','Y','mask','scales']}
 model,original=load_model(ROOT/'weights/A');scales=train['scales'];batch_size=cfg['batch_size'];maxsteps=cfg['maximum_updates_per_candidate'];freq=cfg['validate_every_updates'];patience=cfg['early_stop_patience_updates']
 def losses(p,x,y,m):
  errors=(predict(p,x,model)-jnp.where(m,y,0))/scales
  per=jnp.sum(jnp.where(m,errors*errors,0),axis=0)/jnp.maximum(m.sum(0),1)
  return per.mean(),per
 eval_fn=jax.jit(losses)
 baseline_train,base_channels=eval_fn(original,train['X'],train['Y'],train['mask']);baseline_val,base_val_channels=eval_fn(original,val['X'],val['Y'],val['mask'])
 baseline_train=float(baseline_train);baseline_val=float(baseline_val)
 baseline={'train':baseline_train,'val':baseline_val,'train_channels':np.asarray(base_channels).tolist(),'val_channels':np.asarray(base_val_channels).tolist()}
 print('A_POINT_BASELINE',baseline,flush=True)
 allhistory=[];candidates=[];global_best=float('inf');best_params=None;start=time.perf_counter()
 rng=np.random.default_rng(seed);batches=rng.integers(0,len(tr['X']),(maxsteps,batch_size));np.save('data/B_minibatch_indices.npy',batches)
 for lr in cfg['learning_rates']:
  params=original;optimizer=optax.chain(optax.clip_by_global_norm(cfg['global_gradient_clip']),optax.adam(lr));opt_state=optimizer.init(params)
  @jax.jit
  def update(params,opt_state,x,y,m):
   (loss,channels),grads=jax.value_and_grad(losses,has_aux=True)(params,x,y,m)
   updates,opt_state=optimizer.update(grads,opt_state,params);params=optax.apply_updates(params,updates)
   return params,opt_state,loss,channels,optax.global_norm(grads)
  best=float('inf');best_step=0;candidate_best=None;candidate_start=time.perf_counter();gradient_checks={}
  for i,ix in enumerate(batches,1):
   params,opt_state,loss,ch,gn=update(params,opt_state,train['X'][ix],train['Y'][ix],train['mask'][ix])
   if i==1:
    def scalar(p):return losses(p,train['X'],train['Y'],train['mask'])[0]
    g=jax.jit(jax.grad(scalar))(params);gradient_checks={k:normtree(v) for k,v in g.items()}
    if not all(np.isfinite(v) and v>0 for v in gradient_checks.values()):raise RuntimeError('A subnetwork has no finite supervised gradient '+str(gradient_checks))
   if i==1 or i%freq==0:
    vl,vc=eval_fn(params,val['X'],val['Y'],val['mask']);tl,tc=eval_fn(params,train['X'],train['Y'],train['mask']);vl=float(vl);tl=float(tl)
    row={'lr':lr,'update':i,'train_loss':tl,'val_loss':vl,'minibatch_loss':float(loss),'gradient_norm_before_clip':float(gn),'elapsed_seconds':time.perf_counter()-candidate_start};allhistory.append(row)
    print('B_UPDATE',json.dumps(row),flush=True)
    if not np.isfinite(vl+tl):raise FloatingPointError('Nonfinite B loss')
    if vl<best:
     best=vl;best_step=i;candidate_best=jax.tree.map(lambda x:x.copy(),params)
     save_params(ROOT/f'weights/B_lr_{lr:g}.pkl',params)
    if i-best_step>=patience:break
  candidate={'lr':lr,'best_update':best_step,'best_val_loss':best,'updates_completed':i,'wall_seconds':time.perf_counter()-candidate_start,'gradient_norm_per_subnet':gradient_checks};candidates.append(candidate)
  if best<global_best:global_best=best;best_params=candidate_best;selected=candidate
 if best_params is None:raise RuntimeError('No B checkpoint')
 save_params(ROOT/'weights/B.pkl',best_params)
 delta=jax.tree.map(lambda a,b:a-b,best_params,original)
 changes={k:{'l2_delta':normtree(delta[k]),'all_leaves_changed':all(np.any(np.asarray(d)!=0) for d in jax.tree.leaves(delta[k])),'leaf_l2_deltas':[normtree(d) for d in jax.tree.leaves(delta[k])]} for k in delta}
 if not all(v['l2_delta']>0 and v['all_leaves_changed'] for v in changes.values()):raise RuntimeError('Some network layer failed to update '+str(changes))
 report={'protocol':cfg,'baseline':baseline,'selected':selected,'candidates':candidates,'parameter_counts':parameter_counts(best_params),'parameter_changes':changes,'elapsed_seconds':time.perf_counter()-start,'train_rows':len(tr['X']),'val_rows':len(va['X']),'test_labels_used_for_training_or_selection':False,'B_checkpoint_sha256':hashlib.sha256(Path('weights/B.pkl').read_bytes()).hexdigest(),'devices':[str(d) for d in jax.devices()],'device_memory_stats':[{k:int(v) for k,v in (d.memory_stats() or {}).items()} for d in jax.devices()]}
 Path('weights/B.json').write_text(json.dumps(report,indent=2));Path('results/B_training.json').write_text(json.dumps(report,indent=2))
 with open('results/B_training_history.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(allhistory[0]));w.writeheader();w.writerows(allhistory)
 done={'selected_learning_rate':selected['lr'],'selected_update':selected['best_update'],'validation_score':selected['best_val_loss'],'checkpoint':'weights/B.pkl','checkpoint_sha256':report['B_checkpoint_sha256'],'all_candidates_completed':True,'test_labels_used':False}
 temporary=ROOT/'results/B_DONE.json.tmp';temporary.write_text(json.dumps(done,indent=2));temporary.replace(ROOT/'results/B_DONE.json')
 print('B_READY',json.dumps(selected),flush=True)
if __name__=='__main__':main()
