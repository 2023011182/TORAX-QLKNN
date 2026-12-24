"""Enforce complete unsplit spectra throughout the released 17 MW trajectory.
The failed distributed trial must remain visible and entirely quarantined.
"""
import sys,os,hashlib,subprocess,json,collections,time
from pathlib import Path
from partner17 import sig,files,D,np,sha
assert not sys.flags.optimize and sys.argv[1:] in (['--progress'],['--export'])
release=sys.argv[1]=='--export'
r=D/'results/full17'
rej=r/'window_change/parallel_rejected_10021'
subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=rej,check=True)
raw=(r/'radial_work.jsonl').read_bytes()
old=(rej/'radial_work.jsonl').read_bytes()
assert raw.startswith(old)
ev=[json.loads(q) for q in raw.splitlines() if q.endswith(b'}')]
prior=[json.loads(q) for q in old.splitlines()]
stages=sorted([json.loads(z.read_text()) for z in r.glob('check_*.json')],key=lambda x:x['t'])
assert stages[0]['t0']==0 and all(a['t']==b['t0'] for a,b in zip(stages,stages[1:]))
assert all(x['passed'] and max(x['maxdiff'])<.01 for x in stages)
t=stages[-1]['t']
assert t>=63.1875 and (not release or t==80)
trial={s['trial']:s for s in stages}
assert len(stages)==len(trial)
steps=[json.loads(l)for l in (r/'step_data.jsonl').read_text().splitlines() if l.endswith('}')]
rows=[q for q in steps if q['trial'] in trial]
assert len(rows)==sum(s['base']+s['half'] for s in stages)
assert rows[0]['qlk_begin']==1
expected={1}
for x in rows:
    a,b=x['qlk_begin'],x['qlk_end']
    assert 1<=b-a<=2
    expected.update(range(a+1,b+1))
    if b-a==2:expected.add(a)
assert len(expected)>7000
assert not any(9928<i<10021 for i in expected)
by=collections.defaultdict(list)
for num,q in enumerate(ev):
    if 'i' in q:by[q['i']].append((num,q))
assert sum(x['event']=='begin'for x in ev)==1
splits={x['i'] for x in ev if x['event']=='split'}
controls=[x for x in ev if x['event']=='control']
assert splits==set(range(9959,10021)) and not splits.intersection(expected)
assert [c['i'] for c in controls]==[9958,10021]
assert max(controls[0]['comparison'])==0 and max(controls[1]['comparison'])>0
assert prior[-1]==controls[-1] and not (D/'config/performance/use_peer_for_17.json').exists()
fresh='fresh_official_cli'
assert all(x['event']=='complete_local' and x['reason'] in ('standard',fresh) for x in ev[len(prior):])
first_fresh=next(n for n,x in enumerate(ev) if x.get('reason')==fresh)
fresh_start=ev[first_fresh]['i']
assert fresh_start==10416
assert all(x['reason']==fresh and x['event']=='complete_local' for x in ev[first_fresh:])
assert not any(10311<i<fresh_start for i in expected)
assert 10324 not in expected and 10324 not in splits
if release:assert any(x['t0']==63.875 and x['t']==64. for x in stages)
from worker import QLK
launcher_sha=sha(D/'src/fresh17.py')
official_sha=sha(QLK)
for x in ev[first_fresh:]:
    assert x['executable']==official_sha and x['source']==launcher_sha and x['mode']==1
    assert (x['budget']==20000000 and x['independent160M'] is None) or (x['budget']==80000000 and x['independent160M']==x['outputs'])
assert len([x for x in ev if x.get('i')==10324])==1
proof=json.loads((r/'independent_sensitivity/10324/proof.json').read_text())
assert len(proof['runs'])==3 and all(max(x['same_as_check'])==0 and max(x['same_as_trajectory'])>1 for x in proof['runs'])
assert any(q['t0']==63.125 and q['trial'].endswith('_10021') for q in stages)
assert by[10021][-1][0]>=len(prior)
assert all(q['event']=='complete_local' and q['reason'] in ('standard',fresh) for _,q in [by[i][-1] for i in expected])
print('UNSPLIT_PROVENANCE',t,len(expected),'checking numerical arrays',flush=True)
digests=hashlib.sha256()
for n,i in enumerate(sorted(expected),1):
    event_id,q=by[i][-1]
    with np.load(r/f'call{i:05d}.npz',allow_pickle=False) as a:
        v={k:a[k][7:24] for k in files}
        assert np.allclose(a['rho'][7:24],np.arange(7,24)/25,rtol=0,atol=1.e-10)
        if i>=fresh_start:
            assert q['reason']==fresh
            inputs={k:a[k][7:24]for k in a.files if k not in [*files,'mode','elapsed']}
            assert sig(inputs)==q['input_all'],('Fresh input mismatch',i)
        assert sig(v)==q['outputs'],('Flux out of provenance',i,event_id)
        assert int(np.asarray(a['mode']).item())==1
        digests.update(f"{i}:{event_id}:{q['outputs']}\n".encode('ascii'))
    if n%1000==0:print('UNSPLIT_PROGRESS',n,flush=True)
a=dict(MW=17,checked_through_s=t,steps=len(rows),retained_calls=len(expected),retained_partitioned=0,
       actual_rejected_partitions=len(splits),control_failure=controls[-1],unchanged_checkpoint_s=63.125,
       reloaded_call_10021_event_id=by[10021][-1][0],reloaded_call_10021=by[10021][-1][-1],
       rejected_ledger_sha256=sha(rej/'radial_work.jsonl'),quarantine_file_list_sha256=sha(rej/'SHA256SUMS'),
       audit_source_sha256=sha(Path(__file__)),accepted_ledger_sha256=digests.hexdigest(),
       pre_cli_end_s=63.875,fresh_cli_start_index=fresh_start,excluded_retry_call=10324,
       new_calls=sum(1 for i in expected if i>=fresh_start),official_sha256=official_sha,cli_driver_sha256=launcher_sha,
       raw_ledger_sha256=hashlib.sha256(raw).hexdigest(),reviewed_utc=time.time())
if release:
    assert raw==(r/'radial_work.jsonl').read_bytes()
    out=D/'deliverables/diagnostics/full_spectra_17'
    out.mkdir(exist_ok=True,parents=True)
    (out/'audit.json').write_text(json.dumps(a,indent=2,allow_nan=False)+'\n')
    (out/'SHA256SUMS').write_text(sha(out/'audit.json')+'  audit.json\n')
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=out,check=True)
print('UNSPLIT_VERIFIED',t,len(expected),'retained split 0; rejected split',len(splits))
