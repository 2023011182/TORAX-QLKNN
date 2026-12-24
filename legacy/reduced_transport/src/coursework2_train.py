"""Train A, B, C and matched one-interval control, then run held-out evaluations."""
import json
import pickle
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import coursework2_sim as sim

OUT = Path(__file__).resolve().parents[1] / 'coursework2' / 'validated'
TRAIN, VALID, TEST = (18,20,22), 19, (17,21,23)
PROFILE_SCALE = jnp.array([4.,8.,3.])
COEFFICIENT_SCALE = jnp.array([1.,1.,.35])
WEIGHTS = sim.VOLUMES / sim.VOLUMES.sum()


def write(name, data):
    temporary = OUT/(name+'.tmp')
    temporary.write_text(json.dumps(data,indent=2,allow_nan=False))
    temporary.replace(OUT/name)


def save(name, params):
    with (OUT/f'{name}.pkl').open('wb') as out:
        pickle.dump(jax.device_get(params),out)


def read_teacher(power):
    with np.load(OUT.parent/f'teacher_{power}MW.npz') as data:
        assert np.array_equal(data['t_s'][::8],np.arange(0,81,2))
        return jnp.asarray(data['profiles'][::8])


def initialize():
    dims = (2,32,32,3)
    keys = jax.random.split(jax.random.key(20261210),len(dims)-1)
    return tuple((jax.random.normal(key,(a,b),dtype=jnp.float64)*np.sqrt(2/(a+b)),
                  jnp.zeros(b)) for a,b,key in zip(dims[:-1],dims[1:],keys))


def point_loss(params, x, y):
    return jnp.mean(((sim.mlp(params,x)-y)/COEFFICIENT_SCALE)**2)


def optimizer(loss, learning_rate, params):
    algorithm = optax.chain(optax.clip_by_global_norm(1.),optax.adam(learning_rate))
    @jax.jit
    def update(p, state, *batch):
        value, grad = jax.value_and_grad(loss)(p,*batch)
        changes, state = algorithm.update(grad,state,p)
        return optax.apply_updates(p,changes),state,value
    return update,algorithm.init(params)


def best_points(name, params, train_x, val_x, iterations, rate):
    train_y,val_y = sim.analytic(train_x),sim.analytic(val_x)
    rng = np.random.default_rng(321)
    update,state = optimizer(point_loss,rate,params)
    assess = jax.jit(point_loss)
    history = [(0,float(assess(params,val_x,val_y)))]
    best,best_score = params,history[-1][1]
    for i in range(1,iterations+1):
        ix = rng.integers(len(train_x),size=128)
        params,state,_ = update(params,state,train_x[ix],train_y[ix])
        if i % 25 == 0:
            score = float(assess(params,val_x,val_y))
            history.append((i,score))
            if score < best_score:
                best,best_score = params,score
    write(f'{name}_history.json',history)
    save(name,best)
    print('POINT_COMPLETE',name,history[0][1],best_score,flush=True)
    return best


run = jax.jit(sim.rollout)
extract_drives = jax.jit(jax.vmap(lambda s,t:sim.features(s,t)[0]))


def case_drives(params, teacher, power):
    predicted = run(params,teacher[0],float(power))
    states = jnp.concatenate((teacher[:1],predicted),axis=0)
    return extract_drives(states,jnp.arange(0,81,2,dtype=float)).reshape(-1,2)


def profile_loss(prediction, target):
    return jnp.mean(jnp.sum(WEIGHTS[:,None]*((prediction-target)/PROFILE_SCALE)**2,axis=-2))


def train_loss(reset):
    def loss(params, window, time0, power, inputs, targets):
        first = sim.interval(params,window[0],time0,power)
        second = sim.interval(params,window[1] if reset else first,time0+2,power)
        trajectory = (profile_loss(first,window[1])+profile_loss(second,window[2]))/2
        return trajectory+.1*point_loss(params,inputs,targets)
    return loss


def fit_trajectory(name, initial, windows, t0, powers, x, y, teacher, reset):
    params = initial
    loss = train_loss(reset)
    update,state = optimizer(loss,3e-5,params)
    rng = np.random.default_rng(736)
    order = np.concatenate((rng.permutation(len(windows)),rng.permutation(len(windows))))[:120]
    batches = rng.integers(len(x),size=(120,128))
    def validation(p):
        return float(profile_loss(run(p,teacher[0],float(VALID)),teacher[1:]))
    start = validation(params)
    best,score,best_update = params,start,0
    history = [(0,start)]
    for i,(index,batch) in enumerate(zip(order,batches),1):
        params,state,value = update(params,state,windows[index],t0[index],powers[index],x[batch],y[batch])
        if i%20==0:
            val = validation(params)
            if not np.isfinite(val) or not np.isfinite(float(value)):
                raise FloatingPointError(f'{name} non-finite at update {i}')
            history.append((i,val))
            print('TRAJECTORY_UPDATE',name,i,val,flush=True)
            if val < score:
                best,score,best_update = params,val,i
    save(name,best)
    write(f'{name}_history.json',dict(samples=len(windows),updates=120,best_update=best_update,validation=history))
    return best


def gradient_audit(params, window, inputs):
    labels = sim.analytic(inputs)
    pure = jax.jit(lambda p: train_loss(False)(p,window,8.,20.,inputs,labels) - .1*point_loss(p,inputs,labels))
    grad = jax.grad(pure)(params)
    norm = float(jnp.sqrt(sum(jnp.vdot(a,a) for a in jax.tree.leaves(grad))))
    if not np.isfinite(norm) or norm<=0:
        raise FloatingPointError('Invalid trajectory gradient')
    direction = jax.tree.map(lambda g:g/norm,grad)
    epsilon = 1e-4
    plus = jax.tree.map(lambda p,g:p+epsilon*g,params,direction)
    minus = jax.tree.map(lambda p,g:p-epsilon*g,params,direction)
    fd = float((pure(plus)-pure(minus))/(2*epsilon))
    relative = abs(fd-norm)/norm
    if not np.isfinite(relative) or relative>1e-3:
        raise RuntimeError(f'Trajectory derivative mismatch {relative}')
    write('gradient_audit.json',dict(passed=True,autodiff=norm,finite_difference=fd,relative_error=relative,epsilon=epsilon))


def evaluate(groups):
    rows=[]
    ref_solver = jax.jit(lambda state,power:sim.rollout(None,state,power,lambda _,d:sim.analytic(d)))
    for power in TEST:
        teacher = read_teacher(power)
        inputs = case_drives(groups['A'],teacher,power)
        point_target = sim.analytic(inputs)
        for name, params in (*groups.items(),('analytic_discrete',None)):
            started = time.monotonic()
            prediction = np.asarray(ref_solver(teacher[0],float(power)) if params is None
                                    else run(params,teacher[0],float(power)))
            elapsed = time.monotonic()-started
            ok = prediction.shape==(40,25,3) and bool(np.all(np.isfinite(prediction)&(prediction>0)))
            if not ok:
                raise FloatingPointError(f'{name} {power} MW free-run failed')
            rmse = np.sqrt(np.mean(np.einsum('trv,r->tv',(prediction-np.asarray(teacher[1:]))**2,np.asarray(WEIGHTS)),axis=0))
            point = None if params is None else np.sqrt(np.mean(np.asarray(((sim.mlp(params,inputs)-point_target)/COEFFICIENT_SCALE)**2),axis=0)).tolist()
            rows.append(dict(group=name,power_MW=power,complete=True,rmse=rmse.tolist(),point_nrmse=point,wall_s=elapsed))
            np.savez_compressed(OUT/f'{name}_{power}MW.npz',t_s=np.arange(0,81,2),
                                profiles=np.concatenate((np.asarray(teacher[:1]),prediction)),reference=np.asarray(teacher))
            print('TEST_COMPLETE',name,power,rmse.tolist(),flush=True)
    means={name:np.mean([r['rmse'] for r in rows if r['group']==name],axis=0).tolist()
           for name in (*groups,'analytic_discrete')}
    write('metrics.json',dict(cases=rows,mean_rmse=means,variables=['T_i','T_e','n_e'],
          units=['keV','keV','1e19 m^-3'],test_MW=TEST,validation_MW=VALID,train_MW=TRAIN,
          scheme_dt_s=sim.DT,score_times_s=list(range(2,81,2))))


def main():
    audit=json.loads((OUT.parent/'teacher_audits.json').read_text())
    assert set(audit)==set(map(str,(*TRAIN,VALID,*TEST))) and all(r['verified'] for r in audit.values())
    rng=np.random.default_rng(145)
    train_x=jnp.asarray(rng.uniform(-4,24,(3000,2)))
    val_x=jnp.asarray(rng.uniform(-4,24,(1000,2)))
    a=best_points('A',initialize(),train_x,val_x,600,1e-3)
    refs={p:read_teacher(p) for p in (*TRAIN,VALID)}
    bx=jnp.concatenate([case_drives(a,refs[p],p) for p in TRAIN])
    bv=case_drives(a,refs[VALID],VALID)
    np.savez_compressed(OUT/'point_data.npz',A_train=np.asarray(train_x),A_validation=np.asarray(val_x),
                        B_train=np.asarray(bx),B_train_labels=np.asarray(sim.analytic(bx)),B_validation=np.asarray(bv))
    b=best_points('B',a,bx,bv,350,3e-4)
    windows=jnp.stack([refs[p][i:i+3] for p in TRAIN for i in range(39)])
    times=jnp.tile(2*jnp.arange(39,dtype=float),3)
    powers=jnp.repeat(jnp.asarray(TRAIN,dtype=float),39)
    by=sim.analytic(bx)
    gradient_audit(b,refs[20][4:7],bx[:128])
    c=fit_trajectory('C',b,windows,times,powers,bx,by,refs[VALID],False)
    single=fit_trajectory('single',b,windows,times,powers,bx,by,refs[VALID],True)
    evaluate(dict(A=a,B=b,C=c,single=single))
    write('COMPLETE.json',dict(done=True,model='standalone reduced radial transport',groups=['A','B','C','single']))


if __name__=='__main__':
    main()
