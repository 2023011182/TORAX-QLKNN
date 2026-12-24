from pathlib import Path
import numpy as np,json
R=Path(__file__).resolve().parents[1]
E=R/'controlled_teacher_experiment/results/evaluation'
d=np.load(E/'point_predictions.npz');x=d['X'];y=d['Y'];m=d['mask'];groups=('A','B','C','single');threshold=1e-4
result=[]
def crossing(xx,v):
 z=np.where((v[:-1]<=threshold)&(v[1:]>threshold)&(np.diff(xx)>0))[0]
 if not len(z):return None
 i=z[0];return float(xx[i]+(threshold-v[i])*(xx[i+1]-xx[i])/(v[i+1]-v[i]))
for k,axis,name in ((0,1,'qi_itg'),(3,2,'qe_tem'),(6,2,'qe_etg')):
 _,line=np.unique(np.delete(x,axis,axis=1),axis=0,return_inverse=True)
 eligible=0;missing={g:0 for g in groups};errs={g:[] for g in groups};line_ids=[]
 for j in np.unique(line):
  ids=np.where((line==j)&m[:,k])[0]
  if len(ids)<4:continue
  ids=ids[np.argsort(x[ids,axis])];xx=x[ids,axis]
  if np.unique(xx).size<4:continue
  ref=crossing(xx,y[ids,k])
  if ref is None:continue
  eligible+=1;pred={g:crossing(xx,d[g][ids,k]) for g in groups}
  for g in groups:missing[g]+=int(pred[g] is None)
  if any(v is None for v in pred.values()):continue
  line_ids.append(int(j))
  for g in groups:errs[g].append(abs(pred[g]-ref))
 result.append({'channel':name,'gradient_axis':axis,'n_reference_crossings':eligible,'n_common_all_four_crossings':len(line_ids),'missing_crossings_on_reference_lines':missing,'common_mean_absolute_error':{g:float(np.mean(v)) if v else None for g,v in errs.items()},'common_line_ids':line_ids})
out={'threshold_GB':threshold,'criterion':'Same scan lines with threshold crossings in reference and ALL four models; conditional accuracy plus missing crossing counts','metrics':result}
(E/'critical_gradient_common.json').write_text(json.dumps(out,indent=2));print(json.dumps(result))
