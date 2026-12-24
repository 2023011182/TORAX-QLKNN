"""Paired continuation from both random 120-update checkpoints."""
from pathlib import Path
import hashlib
import json
import math
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

import coursework2_train as exp
import coursework2_random_experiment as previous

BASE=exp.OUT
START=BASE.parent/'random_initialization'
OUT=BASE.parent/'random_continued'
ARMS={'C_random':False,'S_random':True}
BLOCK=20
SPAN=120
STABILITY_LIMIT=.01
MAX_UPDATES=4800


def atomic_pickle(path,value):
    temporary=path.with_suffix('.tmp')
    with temporary.open('wb') as stream:pickle.dump(jax.device_get(value),stream,protocol=5)
    temporary.replace(path)


def read_pickle(path):
    with path.open('rb') as stream:return pickle.load(stream)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol():
    return dict(start_update=120, validation_interval=BLOCK, span_updates=SPAN,
        relative_plateau_limit=STABILITY_LIMIT,max_updates_per_arm=MAX_UPDATES,
        criterion='both arms for two successive non-overlapping 120-update blocks have validation loss range at most 1% of the block minimum',
        learning_rate=3e-5,auxiliary_weight=.1, point_batch=128, seed=736,
        windows=117,temperature_scales=[4,8],density_scale_1e19=3,
        checkpoints={name:digest(START/f'{name}.pkl') for name in ARMS},
        initial_weights=digest(START/'random_initial.pkl'),
        original_protocol_sha256=digest(START/'protocol.json'))


def validation(params,reference):
    result=exp.run(params,reference[0],float(exp.VALID))
    value=float(exp.profile_loss(result,reference[1:]))
    if not math.isfinite(value) or not bool(jnp.all(jnp.isfinite(result)&(result>0))):
        raise FloatingPointError('Validation trajectory is invalid')
    return value


def batches(size,data_size):
    rng=np.random.default_rng(736)
    first=np.concatenate((rng.permutation(size),rng.permutation(size)))[:120]
    labels=rng.integers(data_size,size=(120,128))
    more=MAX_UPDATES-120
    indices=np.concatenate([rng.permutation(size) for _ in range(math.ceil(more/size))])[:more]
    return np.concatenate((first,indices)),np.concatenate((labels,rng.integers(data_size,size=(more,128))))


def build_updater(reset):
    loss=exp.train_loss(reset)
    adam=optax.chain(optax.clip_by_global_norm(1.),optax.adam(3e-5))
    def update(carry,batch):
        p,state=carry
        value,gradient=jax.value_and_grad(loss)(p,*batch)
        change,state=adam.update(gradient,state,p)
        return (optax.apply_updates(p,change),state),value
    return adam,jax.jit(update),jax.jit(lambda p,state,batch:jax.lax.scan(update,(p,state),batch))


def plateau(history,at):
    if at<120+2*SPAN or at%SPAN:
        return False,None
    values=dict(history)
    spans=[]
    for last in (at-SPAN,at):
        scores=[values[i] for i in range(last-SPAN,last+1,BLOCK)]
        spans.append((max(scores)-min(scores))/min(scores))
    return max(spans)<=STABILITY_LIMIT,spans


def run_training(refs,x,y):
    windows=jnp.stack([refs[p][i:i+3] for p in exp.TRAIN for i in range(39)])
    t0=jnp.tile(2*jnp.arange(39,dtype=float),3)
    powers=jnp.repeat(jnp.asarray(exp.TRAIN,dtype=float),39)
    order,point=batches(len(windows),len(x))
    initial=read_pickle(START/'random_initial.pkl')
    checkpoint=OUT/'paired_resume.pkl'
    updaters={name:build_updater(reset) for name,reset in ARMS.items()}
    if checkpoint.exists():
        result=read_pickle(checkpoint)
    else:
        result=dict(step=120, arms={},replay_absolute_differences={})
        for name,(adam,update,_) in updaters.items():
            p,state=initial,adam.init(initial)
            for i in range(120):
                idx,aux=order[i],point[i]
                (p,state),_=update((p,state),(windows[idx],t0[idx],powers[idx],x[aux],y[aux]))
            frozen=read_pickle(START/f'{name}.pkl')
            difference=max(float(np.max(np.abs(a-b))) for a,b in zip(jax.tree.leaves(jax.device_get(p)),jax.tree.leaves(frozen)))
            if difference>1e-10:
                raise RuntimeError(f'Cannot reconstruct original Adam state for {name}: {difference}')
            print('REPLAY_VERIFIED',name,difference,flush=True)
            history=json.loads((START/f'{name}_history.json').read_text())['validation']
            result['arms'][name]=dict(params=frozen,adam=state,history=history,best=frozen,best_step=120,best_score=history[-1][1])
            result['replay_absolute_differences'][name]=difference
        atomic_pickle(checkpoint,result)
    start=time.monotonic()
    for target in range(result['step']+BLOCK,MAX_UPDATES+1,BLOCK):
        items=order[target-BLOCK:target]
        aux=point[target-BLOCK:target]
        data=(windows[items],t0[items],powers[items],x[aux],y[aux])
        for name,(_,_,update_block) in updaters.items():
            arm=result['arms'][name]
            (p,state),loss=update_block(arm['params'],arm['adam'],data)
            if not bool(jnp.all(jnp.isfinite(loss))):
                raise FloatingPointError(f'Invalid training loss: {name} update {target}')
            score=validation(p,refs[exp.VALID])
            arm.update(params=p,adam=state)
            arm['history'].append([target,score])
            if score<arm['best_score']:
                arm.update(best=p,best_score=score,best_step=target)
        result['step']=target
        tests={name:plateau(arm['history'],target) for name,arm in result['arms'].items()}
        result['plateau']=tests
        result['stabilized']=all(v[0] for v in tests.values())
        atomic_pickle(checkpoint,result)
        print('PAIRED_PROGRESS',json.dumps(dict(update=target,validation={n:a['history'][-1][1] for n,a in result['arms'].items()},plateau=tests,seconds=time.monotonic()-start)),flush=True)
        if result['stabilized']:
            break
    return result


def main():
    OUT.mkdir(exist_ok=True)
    exp.OUT=OUT
    exp.write('protocol.json',protocol())
    exp.OUT=BASE
    refs={p:exp.read_teacher(p) for p in (*exp.TRAIN,exp.VALID)}
    with np.load(BASE/'point_data.npz') as archive:
        x,y=map(jnp.asarray,(archive['B_train'],archive['B_train_labels']))
    result=run_training(refs,x,y)
    exp.OUT=OUT
    exp.write('training_summary.json',dict(
        updates_per_arm=result['step'],stabilized=result.get('stabilized',False),
        plateau=result.get('plateau'), replay_absolute_differences=result['replay_absolute_differences'],
        histories={name:dict(validation=arm['history'],best_update=arm['best_step'],best_score=arm['best_score']) for name,arm in result['arms'].items()}))
    for name,arm in result['arms'].items():
        exp.save(name,arm['best']); exp.save(name+'_last',arm['params'])
    if not result.get('stabilized',False):
        print('LIMIT_REACHED_WITHOUT_PAIRED_PLATEAU',result['step'],flush=True)
        return
    exp.OUT=BASE
    teachers={p:exp.read_teacher(p) for p in exp.TEST}
    exp.OUT=previous.OUT=OUT
    arms={name:arm['best'] for name,arm in result['arms'].items()}
    previous.evaluate(arms,teachers)
    exp.write('COMPLETE.json',dict(done=True,stabilized=True,updates_per_arm=result['step'],selected={name:arm['best_step'] for name,arm in result['arms'].items()}))


if __name__=='__main__':main()
