"""Held-out point metrics; run only after checkpoint selection is frozen."""
import os
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
from pathlib import Path
import json
import numpy as np
import jax
from trainable_qlknn import load_model,load_params,predict,OUTPUT_NAMES
ROOT=Path(__file__).resolve().parents[1]

def main():
    data=np.load(ROOT/'data/point_test.npz');train=np.load(ROOT/'data/point_train.npz')
    x=data['X'];y=data['Y'];mask=data['mask'] if 'mask' in data else np.isfinite(y)
    scale=train['scales'];model,a=load_model(ROOT/'weights/A')
    params={'A':a,**{g:load_params(ROOT/'weights'/f'{g}.pkl') for g in ('B','C','single')}}
    pred={}
    function=jax.jit(lambda p,x:predict(p,x,model))
    for g,p in params.items():pred[g]=np.concatenate([np.asarray(function(p,x[i:i+256])) for i in range(0,len(x),256)])
    finite=mask.astype(bool)&np.isfinite(y)
    for p in pred.values():finite&=np.isfinite(p)
    rows=[]
    subsets={'all':np.ones(len(x),dtype=bool)}
    for key in ('is_nearest_match','is_threshold_scan'):
        if key in data:subsets[key]=data[key].astype(bool)
    for subset,subset_mask in subsets.items():
      for g,p in pred.items():
        for k,name in enumerate(OUTPUT_NAMES):
            m=finite[:,k]&subset_mask;err=p[m,k]-y[m,k]
            rows.append({'subset':subset,'group':g,'channel':name,'n':int(m.sum()),'coverage':float(m.sum()/max(subset_mask.sum(),1)),'MAE':float(np.mean(abs(err))) if len(err) else None,'RMSE':float(np.sqrt(np.mean(err**2))) if len(err) else None,'nRMSE':float(np.sqrt(np.mean(err**2))/scale[k]) if len(err) and scale[k]>0 else None,'nonfinite_predictions':int(np.count_nonzero(~np.isfinite(p[subset_mask,k])))})
    # Predeclared activity tolerance in GB units, consistent across groups.
    threshold=1e-4
    stable=[]
    for k in (0,3,6):
        for g,p in pred.items():
            m=finite[:,k]&(y[:,k]<=threshold);n=int(m.sum())
            stable.append({'group':g,'channel':OUTPUT_NAMES[k],'n_stable':n,'false_positive_rate':float(np.mean(p[m,k]>threshold)) if n else None,'threshold':threshold})
    critical=[]
    for k,axis in ((0,1),(3,2),(6,2)):
        other=np.delete(x,axis,axis=1)
        _,line_id=np.unique(other,axis=0,return_inverse=True)
        for g,p in pred.items():
            errors=[]; nlines=0; reference_no_cross=0; model_no_cross=0
            for line in np.unique(line_id):
                ids=np.where((line_id==line)&finite[:,k])[0]
                if len(ids)<4:continue
                ids=ids[np.argsort(x[ids,axis])]
                xx=x[ids,axis]
                if np.unique(xx).size<4:continue
                nlines+=1
                def crossing(values):
                    cross=np.where((values[:-1]<=threshold)&(values[1:]>threshold)&(np.diff(xx)>0))[0]
                    if not len(cross):return None
                    j=int(cross[0]);return xx[j]+(threshold-values[j])*(xx[j+1]-xx[j])/(values[j+1]-values[j])
                yr=crossing(y[ids,k]);pr=crossing(p[ids,k])
                if yr is None:reference_no_cross+=1
                if pr is None:model_no_cross+=1
                if yr is not None and pr is not None:errors.append(abs(pr-yr))
            critical.append({'group':g,'channel':OUTPUT_NAMES[k],'axis':axis,'n_scanned_lines':nlines,'n_paired_crossings':len(errors),'reference_no_cross':reference_no_cross,'model_no_cross':model_no_cross,'mean_abs_critical_gradient_error':float(np.mean(errors)) if errors else None})
    out=ROOT/'results/evaluation';out.mkdir(exist_ok=True,parents=True)
    (out/'point_metrics.json').write_text(json.dumps({'point_metrics':rows,'stable_false_positive':stable,'critical_gradients':critical,'source':'Public QLKNN data held out from this fine-tuning, not necessarily from original A training'},indent=2,allow_nan=False))
    np.savez_compressed(out/'point_predictions.npz',X=x,Y=y,mask=finite,**{k:v for k,v in subsets.items() if k!='all'},**pred)
    print('POINT_EVALUATION_DONE',len(x))
if __name__=='__main__':main()
