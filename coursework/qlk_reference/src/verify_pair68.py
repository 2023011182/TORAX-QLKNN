"""Check the extra 23 MW two-trajectory perturbation test against the final retained trajectory."""
from export_checked import D,sha
import numpy as np
import json,csv,sys,subprocess
from pathlib import Path
assert not sys.flags.optimize
e=D/'results/independent_replay'
b=e/'window_23_proof'
subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=b,check=True)
f=b/'results/independent_replay/case23windows/SHA256SUMS'
assert sha(f)=='70d2cb842b58ca5eb816b7b532a29dec7563b26d283607fd6b7b7d16d23f6550'
raw=D/'results/full23'
for text in f.read_text().splitlines():
    h,name=text.split()
    assert Path(name).name==name and sha(raw/name)==h
x=e/'east2/comparison.jsonl'
assert sha(x)=='6ecdcc6ca14a195bce67e4edf592d2df7a146ab74c23fd69cd4c6acb0f605ee1'
record,=[item for item in map(json.loads,x.open()) if item['selection']['MW']==23 and item['selection']['t']==68]
info=record['selection']
payload=b/'results/sensitivity_window2301/local_2s_68.json'
m=json.loads(payload.read_text())
assert m['inputs_sha256']==sha(f)
assert m['tool']==sha(b/'src/chained_sensitivity_v1.py')=='37886aaf3c2a01f0117f2377143efe0cf86d57523c3dd5a72dbb8aca919f543f'
assert (m['power'],m['start'],m['end'],m['index'])==(23,68,70,info['index'])
assert sha(raw/info['file'])==info['sha']
assert record['warning']==[] and record['changed_face']==[19]
with np.load(D/'deliverables/23MW/physical_fluxes.npz',allow_pickle=False)as z:
    t=z['half_t_s']
    ix,=np.flatnonzero(t==68)
    assert z['half_spectrum_id'][ix]==info['index']
    times=t[(t>68)&(t<=70)]
assert np.array_equal(times,m['time'])and len(times)==160
mat=np.array(m['difference_pct'])
assert mat.shape==(len(times),3) and np.isfinite(mat).all() and np.min(mat)>=0
np.testing.assert_allclose(mat.max(axis=0),m['maximum_pct'])
np.testing.assert_allclose(mat[-1],m['final_pct'])
base,cold=m['results']
assert (base['mode'],cold['mode'])==('recorded','recomputed')
assert base['calls'][0]['actual_input']==cold['calls'][0]['actual_input']
assert base['calls'][0]['source']==cold['calls'][0]['source']
assert base['calls'][1]['actual_input']!=cold['calls'][1]['actual_input']
for z in [base,cold]:
    assert len(z['calls'])==len(times)+1
    first=z['calls'][0]
    assert first['gap']<1e-10 and first['saved']==record['retained'] and first['computed']==record['cold26']
    assert all(set(c)=={'actual_input','computed','i'} for c in z['calls'][1:])
    res=np.asarray(z['residuals'])
    assert res.shape==(len(times),)and np.max(np.abs(res))<=1e-8
    extra=np.asarray(z['difference_to_original_pct'])
    assert extra.shape==mat.shape and np.isfinite(extra).all()
dest=D/'deliverables/diagnostics/paired_followup_23'
dest.mkdir(exist_ok=True,parents=True)
report=dict(MW=23,start=68,end=70,steps=len(times),spectrum=info['index'],face=record['changed_face'],difference_GB=record['diff'],
   max_response_pct=m['maximum_pct'],final_response_pct=m['final_pct'],max_replay_to_original_pct=np.max(base['difference_to_original_pct'],axis=0).tolist(),
   scope='At t=68 s only, choose between the original and fresh spectrum. Advance both branches with new QuaLiKiz calls for 160 steps until 70 s. Compare branch responses and report drift of the original-input restart separately. This does not bound errors after 70 s.',
   initial_gap=max([x['calls'][0]['gap']for x in m['results']]),proof=sha(b/'SHA256SUMS'),code=sha(Path(__file__)),payload=sha(payload))
with (dest/'profile_differences_pct.csv').open('w',newline='')as fd:
    w=csv.writer(fd)
    w.writerow(['t_s','Ti_pct','Te_pct','ne_pct','recorded_restart_Ti_pct','recorded_restart_Te_pct','recorded_restart_ne_pct','fresh_restart_Ti_pct','fresh_restart_Te_pct','fresh_restart_ne_pct'])
    w.writerows(zip(times,*mat.T,*np.array(base['difference_to_original_pct']).T,*np.array(cold['difference_to_original_pct']).T))
(dest/'summary.json').write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
(dest/'SHA256SUMS').write_text(''.join(sha(z)+'  '+z.name+'\n' for z in sorted(dest.iterdir())if z.is_file()and z.name!='SHA256SUMS'))
print('TWO_PATH_23',np.round(mat.max(axis=0),6),np.round(mat[-1],6),np.round(report['max_replay_to_original_pct'],6),flush=True)
