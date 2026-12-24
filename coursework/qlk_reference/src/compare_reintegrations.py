"""Compare independent re-integration after 70.25 s to the archived time grids only at identical physical times. Keep out of training."""
from export_checked import D,sha,read
import pilot,sys,json,subprocess,csv
import numpy as np
from pathlib import Path
r=D/'results/full17'
e=D/'results/independent_replay'
def obj(p):return json.loads(p.read_text())
def check(p):subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=p,check=True)
z=r/'window_change/reconsider7025_1797690067850132547'
check(z);check(z/'previous_grid_evidence')
old=obj(z/'previous_grid_evidence/summary.json')
assert old['start_s']==69 and old['end_s']==71 and sha(z/'interval_70.25.pkl')==sha(r/'interval_70.25.pkl')
def profiles(folder,tend):
   t=[];y=[];vv=[]
   for p in sorted(folder.glob('check_*.json'),key=lambda p:float(p.stem[6:])):
      v=obj(p)
      if not 70.25<v['t']<=tend:continue
      assert v['passed']
      a=read(folder/f'interval_{v["t"]:g}.pkl')
      for row in a['half']:
          s=row[0];t.append(float(s.t));y.append(np.array(pilot.profiles(s)));vv.append(np.diff(s.geometry.volume_face))
   assert np.all(np.diff(t)>0)and np.max(abs(np.diff(vv,axis=0)))<1.e-8
   return np.asarray(t),np.stack(y),np.asarray(vv[0])
Tnew,Ynew,V=profiles(r,72.125)
Told,Yold,Vo=profiles(z,72.125)
np.testing.assert_allclose(V,Vo)
with np.load(e/'fine_history_512/results/sensitivity_fine1701/profiles_512.npz')as a,np.load(e/'tail_grid_17/results/sensitivity_tail1701/refined_states.npz')as b:
 thirdt=np.r_[a['t'][:448],b['time']]
 thirdy=np.concatenate([a['profiles'][:448],b['profiles']])
assert len(thirdt)==524 and thirdt[-1]==71.
def compare(t1,a,t2,b,kind):
   t,one,two=np.intersect1d(t1,t2,return_indices=True,assume_unique=True)
   p=a[one];q=b[two]
   d=100*np.sqrt(((p-q)**2*V).sum(-1)/((q**2*V).sum(-1)))
   assert np.isfinite(d).all()
   print('REINTEGRATION_GAP',kind,len(t),t[-1],np.round(d.max(0),5),np.round(d[-1],5),flush=True)
   return [[kind,*z]for z in zip(t,*d.T)]
res=compare(Told,Yold,Tnew,Ynew,'old_fine_to_retained_fine')+compare(thirdt,thirdy,Tnew,Ynew,'archived_alternate_to_retained_fine')
if '--export'in sys.argv:
    assert Tnew[-1]==72.125
    p=D/'deliverables/diagnostics/reintegration_17';p.mkdir(exist_ok=True,parents=True)
    with (p/'matched.csv').open('w',newline='')as fd:
        w=csv.writer(fd);w.writerow(['comparison','time_s','Ti_pct','Te_pct','ne_pct']);w.writerows(res)
    report=dict(previous=sha(z/'SHA256SUMS'),retained=sha(r/'check_72.125.json'),method=sha(Path(__file__)),
        scope='Archived vs retained solutions at exactly coincident times, divided by the retained profile norm. Archived alternate grid is not always finer. This sensitivity analysis does not replace the strict main comparison.')
    (p/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    (p/'SHA256SUMS').write_text(''.join(sha(x)+'  '+x.name+'\n' for x in sorted(p.iterdir()) if x.name!='SHA256SUMS'))
