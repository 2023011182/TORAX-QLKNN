"""Direct A-to-C ablation with the original matched C training budget."""
import hashlib
import json
import pickle

import jax.numpy as jnp
import numpy as np

import coursework2_random_experiment as heldout
import coursework2_train as exp

BASE=exp.OUT
OUT=BASE.parent/'A_direct_trajectory'


def hash_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol():
    return dict(initial='A pretrained checkpoint', skips_B_weight_training=True,
                A_weight_hash=hash_of(BASE/'A.pkl'), C_reference_hash=hash_of(BASE/'C.pkl'),
                auxiliary_data_hash=hash_of(BASE/'point_data.npz'),
                windows=117, updates=120, learning_rate=3e-5, validation_interval=20,
                initial_weight_is_candidate=True, second_interval_reset=False,
                training_MW=exp.TRAIN, validation_MW=exp.VALID, test_MW=exp.TEST,
                student_dt_s=exp.sim.DT, auxiliary_weight=.1,
                auxiliary_input='same analytical labels and A-trajectory states used by C from B')


def audit(reference):
    current=json.loads((OUT/'metrics.json').read_text())
    progress=json.loads((OUT/'C_from_A_history.json').read_text())
    assert len(current['cases'])==3 and progress['samples']==117 and progress['updates']==120
    assert progress['best_update']==min(progress['validation'],key=lambda row:row[1])[0]
    assert all(row['complete'] for row in current['cases'])
    weights=np.asarray(exp.WEIGHTS)
    max_diff=0.
    for row in current['cases']:
        p=row['power_MW']
        with np.load(OUT/f'C_from_A_{p}MW.npz') as data, np.load(BASE.parent/f'teacher_{p}MW.npz') as teacher:
            y=data['profiles']; truth=teacher['profiles'][::8]
            assert np.array_equal(data['reference'],truth)
            assert np.array_equal(data['t_s'],np.arange(0,81,2))
        assert y.shape==(41,25,3) and np.array_equal(y[0],truth[0])
        assert np.all(np.isfinite(y)&(y>0))
        recomputed=np.sqrt(np.sum(np.mean((y[1:]-truth[1:])**2,axis=0)*weights[:,None],axis=0))
        max_diff=max(max_diff,float(np.max(np.abs(recomputed-row['rmse']))))
    assert max_diff<1e-12
    direct=current['mean_rmse']['C_from_A']
    comparison={g:[100*(1-a/b) for a,b in zip(direct,reference[g])] for g in ('A','B','C','single')}
    result=dict(passed=True,mean_rmse={'A_to_C':direct,'A_to_B_to_C':reference['C'],'A':reference['A'],'B':reference['B']},
        percent_reduction_A_to_C_vs=comparison,trajectory_count=len(current['cases']),
        recompute_max_absolute_rmse_difference=max_diff,validation=progress)
    exp.write('audit.json',result)
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    manifest=protocol()
    refs={p:exp.read_teacher(p) for p in (*exp.TRAIN,exp.VALID)}
    windows=jnp.stack([refs[p][i:i+3] for p in exp.TRAIN for i in range(39)])
    times=jnp.tile(2*jnp.arange(39,dtype=float),3)
    powers=jnp.repeat(jnp.asarray(exp.TRAIN,dtype=float),39)
    with np.load(BASE/'point_data.npz') as points:
        x,y=map(jnp.asarray,(points['B_train'],points['B_train_labels']))
    with (BASE/'A.pkl').open('rb') as stream:
        initial=pickle.load(stream)
    exp.OUT=OUT
    exp.write('protocol.json',manifest)
    direct=exp.fit_trajectory('C_from_A',initial,windows,times,powers,x,y,refs[exp.VALID],False)
    exp.OUT=BASE
    teachers={p:exp.read_teacher(p) for p in exp.TEST}
    exp.OUT=heldout.OUT=OUT
    heldout.evaluate({'C_from_A':direct},teachers)
    original=json.loads((BASE/'metrics.json').read_text())
    audit(original['mean_rmse'])
    assert protocol()==manifest
    exp.write('COMPLETE.json',dict(done=True,audited=True))


if __name__=='__main__':main()
