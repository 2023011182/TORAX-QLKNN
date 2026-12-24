"""Round-trip test of the new training path with the official, unmodified (no trainable override) base provider."""
from paired_support import *
cfg=info()
assert obj(X/'checks/mlp_equivalence.json')['max_abs']<=1.e-12
a,p=q.load_model(X/'weights/A')
ref=j.load_reference(X/'references/ref_train_20.pkl')
base,step=model_torax()
s,w=j.training_scales([j.load_reference(X/f'references/ref_train_{k}.pkl')for k in (18,20,22)])
win=j.make_windows(ref)
forward=make_forward(base,step)
def cold(st,po,target):
    st,po,n,ok,dt=j.advance_to(step,base,st,po,target,max_steps=16)
    return (st,po),(n,ok,dt,st.solver_numeric_outputs.solver_error_state,st.t,j.get_profiles(st))
cold=jax.jit(cold)
values=[]
for t in (0,20,40,60,76):
    seedcase=win[t//2]
    st=seedcase['states'][0];po=seedcase['posts'][0]
    tg=seedcase['times'][1];pw=seedcase['power']
    assert float(pw)==20 and float(st.t)==float(t)
    (s0,z0),b=cold(st,po,tg)
    (s1,z1),y=forward(p,pw,st,po,tg)
    n,ok,dt,c,u,v=jax.device_get(b)
    en,eok,edt,ec,eu,ev=jax.device_get(y)
    say('NATIVE_STEP',t,int(n),bool(ok),int(c),float(u),int(en),bool(eok),int(ec),float(eu))
    assert int(n)==int(en) and bool(ok)==bool(eok) and int(c)==int(ec)
    assert np.isclose(u,eu)
    if not bool(ok) or c!=0 or not np.isclose(u,t+2):continue
    np.testing.assert_allclose(dt[:n],edt[:n],rtol=1e-12,atol=1e-13)
    gap=np.max(np.abs(ev-v)/np.maximum(np.abs(v),1.e-12),axis=0)
    assert np.isfinite(v).all() and np.max(gap)<1.e-8
    values.append(dict(start=t,n=int(n),dt=dt[:n].tolist(),max_relative=gap.tolist()))
assert values
out=dict(comparisons=values,attempted=5,training_case=20,weights=treehash(p),method='20 MW, native parameter provider vs trainable provider at the same released weights. Actual reference start states, accepted dt and three profiles compared.',
    solver=type(step.solver).__name__,interface=sha(X/'src/trainable_qlknn.py'),jit=sha(X/'src/train_joint.py'),code=sha(Path(__file__)))
write(X/'checks/solver_equivalence.json',out)
say('NATIVE_PASSED',len(values),max(max(q['max_relative'])for q in values))
