"""Post-selection validation-only stratified audit. Does not change B."""
import os
os.environ['JAX_PLATFORMS']='cpu'
os.environ['OMP_NUM_THREADS']='1'
import json
from pathlib import Path
import numpy as np,jax
from trainable_qlknn import load_model,load_params,predict,OUTPUT_NAMES
R=Path(__file__).resolve().parents[1];d=np.load(R/'data/point_val.npz');model,a=load_model(R/'weights/A');b=load_params(R/'weights/B.pkl');f=jax.jit(lambda p,x:predict(p,x,model));rows=[]
for name,p in [('A',a),('B',b)]:
 P=np.asarray(f(p,d['X']));errors=(P-d['Y'])/d['scales']
 for kind,m in [('all',np.ones(len(P),bool)),('nearest',d['is_nearest_match']),('scan',d['is_threshold_scan'])]:
  per=(errors[m]**2).mean(0);rows.append({'model':name,'subset':kind,'n':int(m.sum()),'mean_normalized_MSE':float(per.mean()),'per_channel_nRMSE':dict(zip(OUTPUT_NAMES,np.sqrt(per).tolist()))})
report={'purpose':'Frozen-model validation audit only, not final test and not further checkpoint selection','metrics':rows};(R/'results/B_validation_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
