import os
os.environ['JAX_PLATFORMS']='cpu'
os.environ['OMP_NUM_THREADS']='1'
import json
import numpy as np
import jax
from trainable_qlknn import load_model,predict
model,p=load_model('weights/A');d=np.load('data/point_train.npz');X=d['X'];Y=d['Y'];P=np.asarray(jax.jit(lambda x:predict(p,x,model))(X));out=[]
for k,n in enumerate(d['output_names']):
 m=(np.abs(Y[:,k])>.05*np.std(Y[:,k]))&(np.abs(P[:,k])>.05*np.std(Y[:,k]));y=Y[m,k];p=P[m,k]
 out.append({'channel':str(n),'count':len(y),'median_pred_label_ratio':float(np.median(p/y)),'least_squares_pred_per_label':float(np.dot(p,y)/np.dot(y,y)),'correlation':float(np.corrcoef(p,y)[0,1]),'max_label':float(np.max(np.abs(y))),'max_prediction':float(np.max(np.abs(p)))})
open('results/normalization_diagnostic.json','w').write(json.dumps(out,indent=2));print(json.dumps(out,indent=2),flush=True)
