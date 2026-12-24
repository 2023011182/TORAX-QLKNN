"""Report the independent, paired two-second response checks with the reported cold-start discrepancies."""
from export_checked import D,sha
import sys,json,numpy as np,csv,subprocess,shutil
from pathlib import Path
assert not sys.flags.optimize
e=D/'results/independent_replay'
sources={n:e/f'cloud_evidence_{n}' for n in (1,2,3)}
def parse(x):return json.loads(x.read_text())
for x in sources.values():subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=x,check=True)
method=sha(sources[1]/'src/chained_sensitivity_v1.py')
origins={}
for k in ('primary1','east1'):
 for row in map(json.loads,(sources[1]/f'results/independent_replay/{k}/comparison.jsonl').open()):
    r=row['selection']
    if row['changed_face']:origins[r['MW'],r['t']]=row
assert set(origins)=={(17,6),(17,42),(22,70)}
dst=D/'deliverables/diagnostics/paired_followup'
dst.mkdir(parents=True,exist_ok=True)
summary=[]
drift=[]
for p,t,idx in ((17,6,2),(17,42,1),(22,70,3)):
    case=sources[idx]/f'results/sensitivity_window{p}01/local_2s_{t}.json'
    q=parse(case)
    assert q['power']==p and q['start']==t and q['end']==t+2 and q['tool']==method
    assert sha(e/f'case{p}windows/SHA256SUMS')==q['inputs_sha256']
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=e/f'case{p}windows',check=True)
    anchor=origins[p,t]
    orig,alt=q['results']
    assert orig['calls'][0]['saved']==alt['calls'][0]['saved']==anchor['retained']
    assert orig['calls'][0]['computed']==alt['calls'][0]['computed']==anchor['cold26']
    assert q['index']==anchor['selection']['index']
    assert orig['calls'][0]['actual_input']==alt['calls'][0]['actual_input']
    v=np.asarray(q['difference_pct'])
    tr=np.array(q['time'])
    assert np.all(np.isfinite(v))and v.shape==(len(tr),3)and np.all(np.diff(tr)>0)and tr[0]>t and tr[-1]==t+2
    assert np.max(orig['difference_to_original_pct'][0])<1e-5
    assert max(max(orig['residuals']),max(alt['residuals']))<=1.e-8
    for i,sec in enumerate(tr):
        drift.append([p,t,sec,*v[i],*orig['difference_to_original_pct'][i],*alt['difference_to_original_pct'][i]])
    a=dict(MW=p,start=t,steps=len(tr),spectrum=q['index'],face=anchor['changed_face'],difference_GB=anchor['diff'],
           max_response_pct=v.max(axis=0).tolist(),final_response_pct=v[-1].tolist(),
           max_replay_to_original_pct=np.max(orig['difference_to_original_pct'],axis=0).tolist(),
           max_perturbed_to_original_pct=np.max(alt['difference_to_original_pct'],axis=0).tolist(),
           proof_sha=sha(case),proof=case.relative_to(D).as_posix())
    summary.append(a)
    print('LOCAL',p,t,len(tr),v.max(axis=0).round(6),v[-1].round(6),'replay shift',round(float(np.max(orig['difference_to_original_pct'])),5),flush=True)
with (dst/'profile_differences_pct.csv').open('w',newline='')as h:
 w=csv.writer(h)
 w.writerow(['MW','t0_s','t_s']+[kind+'_'+key for kind in ('between_runs','saved_flux_replay_vs_original','cold_flux_replay_vs_original')for key in ('Ti','Te','ne')])
 w.writerows(drift)
(dst/'summary.json').write_text(json.dumps(dict(check=sha(Path(__file__)),simulator=method,
 measure='volume-weighted relative L2 percent (Ti,Te,ne). For each pair start at the SAME fine-grid simulation state and preserve BDF history. Only the first call differs between the paired experiments. All subsequent fluxes are evaluated afresh on their own evolving state. Drift versus the original solution is also reported. Two seconds only.',
 scenarios=summary),indent=2,allow_nan=False)+'\n')
(dst/'SHA256SUMS').write_text(''.join(sha(x)+'  '+x.name+'\n'for x in sorted(dst.iterdir())if x.name!='SHA256SUMS'))
print('RESPONSES_VERIFIED',len(summary),len(drift),flush=True)
