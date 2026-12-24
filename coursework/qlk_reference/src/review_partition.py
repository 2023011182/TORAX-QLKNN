"""Independently verify the optional distribution of the 17 MW radial calculations."""
from pathlib import Path
import json,time,os,sys,csv,hashlib,io
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
D=Path(__file__).resolve().parents[1]
P=D/'config/performance'
R=D/'results/full17'
base=D/'deliverables'
F=['efi_GB','efe_GB','pfe_GB']
V=list(json.loads((D/'config/probe0/parameters.json').read_text())['scan_dict'])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dig(x):
    return hashlib.sha256(json.dumps(x,allow_nan=False,sort_keys=True,separators=(',',':'),default=lambda a:np.asarray(a).tolist()).encode('ascii')).hexdigest()
def compare(state,n):
    k=state['i']
    with np.load(io.BytesIO((D/'results'/f'full{n}'/f'call{k:05d}.npz').read_bytes())) as d:
        assert int(d['mode'])==1
        assert np.array_equal(np.flatnonzero((d['rho']>.25)&(d['rho']<=.95)),np.arange(7,24))
        x={v:d[v][7:24] for v in V}
        y={v:d[v][7:24] for v in F}
    assert all(np.isfinite(a).all() for a in list(x.values())+list(y.values()))
    assert dig(y)==state['outputs'],k
    if state['event']=='complete_local':return True
    assert not any(state['flags'])
    assert dig(x)==state['input_all'],k
    m=len(state['peer_cases'])+1
    assert m in (2,3) and set(state['peer_cases'])<={21,23}
    assert len(set(state['peer_cases']))==m-1
    for package,key in [(x,'input_parts'),(y,'output_parts')]:
        parts=[{k:v[rank::m] for k,v in package.items()} for rank in range(m)]
        assert [dig(z) for z in parts]==state[key],(k,key)
    assert state['wall']>0 and len(state['seconds'])==m
    if state['event']=='control':assert not any(state['comparison'])
    return True
def test():
    evs=json.loads((P/'test_switch17.json').read_text())['tests']
    count=0
    for rec in evs:
        if rec['event'] not in ['complete_local','control','split']:continue
        p,i={211:(20,545),212:(20,7273),213:(19,7350),214:(19,7700),215:(20,545)}[rec['i']]
        assert compare(dict(rec,i=i),p)
        count+=1
    assert count==7
    print('CHECKED_SWITCH_LOGS',count)
def audit(final):
    evs=[json.loads(x) for x in (R/'radial_work.jsonl').read_text().splitlines()]
    local={}
    accepted={}
    controls=[]
    for rec in evs:
        e=rec['event']
        if e=='begin':
            assert rec['sha']==json.loads((P/'partition17_test.json').read_text())['version']
        if e=='complete_local':
            accepted[rec['i']]=rec
            local[rec['i']]=rec
        elif e=='control':
            assert rec['i'] in local
            if not any(rec['flags']):
                assert rec['outputs']==local[rec['i']]['outputs'] and not any(rec['comparison'])
                accepted[rec['i']]=rec
            controls.append(dict(i=rec['i'],n=1+len(rec['peer_cases']),flagged=bool(any(rec['flags'])),delta=rec['comparison']))
        elif e=='split':
            assert not any(rec['flags'])
            accepted[rec['i']]=rec
    if final:
        with np.load(base/'17MW/physical_fluxes.npz') as data:
            ids=sorted(set(data['base_spectrum_id'].tolist()+data['half_spectrum_id'].tolist()))
        assert all(k in accepted for k in ids)
    else:
        ids=sorted(k for k in accepted if (R/f'call{k:05d}.npz').exists())
    assert ids
    jobs=[accepted[k] for k in ids]
    with ThreadPoolExecutor(4) as pool:
        assert all(pool.map(lambda q:compare(q,17),jobs))
    counts=Counter(q['event'] for q in jobs)
    summary=dict(accepted_distinct_spectra=len(jobs),retained_full_results=sum(q['event']!='split' for q in jobs),
        retained_partitioned_results=counts['split'],partition_control_pairs=counts['control'],
        full_recomputations_after_warnings=sum(q.get('reason')=='warn_retry' for q in jobs),
        connections_retried_locally=sum(q.get('reason')=='communication_or_input_check' for q in jobs),
        partitions_used_by_host_count={str(m):sum(1 for q in jobs if q['event']=='split' and len(q['peer_cases'])+1==m) for m in (2,3)},
        controls_on_all_attempts=controls,accepted_results_match_all_logged_outputs=True,
        full_recomputation_on_flag=True,faces=17,radial_order_verified=True,sha256_radial_work_jsonl=sha(R/'radial_work.jsonl'))
    print('RADIAL_VERIFIED', {k:v for k,v in summary.items() if k not in ('controls_on_all_attempts','sha256_radial_work_jsonl')})
    if final:
        out=base/'diagnostics'/'partition'
        out.mkdir(exist_ok=True,parents=True)
        (out/'summary17.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
        with (out/'usage17.csv').open('w') as f:
            w=csv.writer(f)
            w.writerow(['spectrum_id','mode','hosts','local_or_assembled','sha256_flux'])
            for q in jobs:
                w.writerow([q['i'],q['event'],1+len(q.get('peer_cases',[])),'assembled' if q['event']=='split' else 'local',q['outputs']])
        with (out/'SHA256SUMS').open('w') as f:
            for filename in ['summary17.json','usage17.csv','../../SHA256SUMS','../../../src/review_partition.py','../../../results/full17/radial_work.jsonl']:
                f.write(sha(out/filename)+'  '+filename+'\n')
if __name__=='__main__':
    assert not sys.flags.optimize
    assert sys.argv[1:] in (['--test'],['--progress'],['--export'])
    if sys.argv[1]=='--test':test()
    else:audit(sys.argv[1]=='--export')
