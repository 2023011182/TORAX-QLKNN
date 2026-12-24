"""Before the first update compare the original released MLP with the differentiable interface on previously selected training inputs only."""
from paired_support import *
import inspect
cfg=confirm()
model,p=q.load_model(X/'weights/A')
x=pointdata('train')[0]
orig=model.predict(x)
ys=np.column_stack([np.asarray(orig[n]).reshape(-1) for n in q.OUTPUT_NAMES])
shadow=np.asarray(q.predict(p,x,model))
assert np.isfinite(ys).all() and ys.shape==shadow.shape==(6653,8)
np.testing.assert_allclose(ys,shadow,rtol=1.e-11,atol=1.e-13)
result=dict(model=model.name,weights=verify_params(p),n=len(x),source=sha(X/'data/point_train.npz'),
    max_abs=float(np.max(np.abs(ys-shadow))),max_channel=np.max(np.abs(ys-shadow),axis=0).tolist(),
    outputs=list(q.OUTPUT_NAMES),torax_version='2.0.0',test_labels_used=False)
write(X/'checks/mlp_equivalence.json',result)
say('FORWARD_MLP',result['n'],result['max_abs'],result['weights'])
