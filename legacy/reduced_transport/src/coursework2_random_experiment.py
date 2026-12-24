"""Matched random initialization ablation for trajectory training."""
import hashlib
import json
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import coursework2_train as exp

BASE=exp.OUT
OUT=BASE.parent/'random_initialization'


def save_protocol():
    labels=BASE/'point_data.npz'
    record=dict(random_only=True,uses_pretrained_weights=False,
        initialization_seed=20261210,windows=117,updates_per_arm=120,
        evaluation_interval_s=2,solver_dt_s=exp.sim.DT,optimizer='Adam',
        learning_rate=3e-5,auxiliary_weight=.1,validation_MW=exp.VALID,
        training_MW=exp.TRAIN,test_MW=exp.TEST,
        auxiliary_source='Same B-training point samples and analytic labels as original paired comparison, points selected on A trajectories',
        fixed_input_hashes={str(p.relative_to(BASE.parent)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [labels,*[BASE.parent/f'teacher_{power}MW.npz' for power in (*exp.TRAIN,exp.VALID,*exp.TEST)]]})
    exp.write('protocol.json',record)


def check_and_save_initial(initial):
    exp.save('random_initial',initial)
    reference=exp.jax.jit(exp.sim.rollout)
    before=np.asarray(reference(initial,exp.read_teacher(exp.VALID)[0],float(exp.VALID)))
    if not np.all(np.isfinite(before)&(before>0)):
        raise RuntimeError('Initial random rollout is non-finite or non-positive')


def evaluate(arms,teachers):
    records=[]
    w=np.asarray(exp.WEIGHTS)
    for power,teacher in teachers.items():
        for name,model in arms.items():
            predicted=np.asarray(exp.run(model,teacher[0],float(power)))
            success=predicted.shape==(40,25,3) and bool(np.all(np.isfinite(predicted)&(predicted>0)))
            rmse=None
            if success:
                error=predicted-np.asarray(teacher[1:])
                rmse=np.sqrt(np.mean(np.einsum('trv,r->tv',error**2,w),axis=0)).tolist()
                np.savez_compressed(OUT/f'{name}_{power}MW.npz',t_s=np.arange(0,81,2),
                    profiles=np.concatenate((np.asarray(teacher[:1]),predicted)),reference=np.asarray(teacher))
            row=dict(group=name,power_MW=power,complete=success,rmse=rmse)
            print('TEST',json.dumps(row,allow_nan=False),flush=True)
            records.append(row)
    means={g:None for g in arms}
    for name in arms:
        group=[r['rmse'] for r in records if r['group']==name and r['complete']]
        if len(group)==len(exp.TEST):means[name]=np.mean(group,axis=0).tolist()
    exp.write('metrics.json',dict(cases=records,mean_rmse=means,
                                units=['keV','keV','1e19 m^-3'],variables=['T_i','T_e','n_e']))


def main():
    OUT.mkdir(exist_ok=True)
    refs={p:exp.read_teacher(p) for p in (*exp.TRAIN,exp.VALID)}
    windows=jnp.stack([refs[p][i:i+3] for p in exp.TRAIN for i in range(39)])
    times=jnp.tile(2*jnp.arange(39,dtype=float),3)
    powers=jnp.repeat(jnp.asarray(exp.TRAIN,dtype=float),39)
    with np.load(BASE/'point_data.npz') as archive:
        x,y=map(jnp.asarray,(archive['B_train'],archive['B_train_labels']))
    initial=exp.initialize()
    exp.OUT=OUT
    save_protocol()
    exp.save('random_initial',initial)
    initial_prediction=np.asarray(exp.run(initial,refs[exp.VALID][0],float(exp.VALID)))
    assert np.all(np.isfinite(initial_prediction)&(initial_prediction>0))
    arms={}
    for name,reset in [('C_random',False),('S_random',True)]:
        arms[name]=exp.fit_trajectory(name,initial,windows,times,powers,x,y,refs[exp.VALID],reset)
    exp.OUT=BASE
    tests={p:exp.read_teacher(p) for p in exp.TEST}
    exp.OUT=OUT
    evaluate(arms,tests)
    exp.write('COMPLETE.json',dict(done=True,seed=20261210,arm_names=list(arms)))


if __name__=='__main__':main()
