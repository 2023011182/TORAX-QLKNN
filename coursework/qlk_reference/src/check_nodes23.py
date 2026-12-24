"""Check independent radial partitioning, all recorded control calls and any fallback.
This audit has no access to the SSH transport and makes no changes to profiles."""
from pathlib import Path
import sys,os,json,hashlib,csv,shutil
import numpy as np
from collections import Counter
assert not sys.flags.optimize
D=Path(__file__).resolve().parents[1]
R=D/'results/full23'
P=R/'node_pairs'
checked='afd5b3c0a43696f6f1b8eab9'
channels=['efi_GB','efe_GB','pfe_GB']
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def load(f):return json.loads(f.read_bytes())
def signature(a):
    data=json.dumps(a,sort_keys=True,separators=(',',':'),allow_nan=False,default=lambda v:np.asarray(v).tolist()).encode('ascii')
    return hashlib.sha256(data).hexdigest()
def check(v,i,channel):
    d=P/channel
    with np.load(R/('call%05d.npz'%i)) as raw:
        assert int(raw['mode'])==1
        full={x:raw[x][7:24] for x in channels}
        inp={x:raw[x][7:24] for x in load(D/'config/probe0/parameters.json')['scan_dict']}
        assert np.allclose(inp['rho'],np.arange(7,24)/25,rtol=0.,atol=1.e-10)
        assert v['outputs']==signature(full)
        if v.get('event')=='complete_local':return
        assert v['channel']==channel and v['peer_cases']==[21] and not any(v['flags'])
        assert v['input_all']==signature(inp)
        for k,arr in [('input_parts',inp),('output_parts',full)]:
            assert v[k]==[signature({n:x[j::2] for n,x in arr.items()}) for j in range(2)]
        idx=v['i']
        request=load(d/f'request_{idx}.json')
        answer=load(d/f'answer_{idx}.json')
        assert request['i']==answer['i']==idx
        assert request['sig']==answer['sig']==v['input_parts'][1]==signature(request['scan'])
        assert answer['hash']==v['output_parts'][1]==signature(answer['flux'])
        assert not answer['quality'] and load(d/'ready')['peer']!=load(d/'owner')['host']
def inspect():
    v=P/checked/'verification.json'
    assert sha(v)=='e451d586470fae34df10a526846074910f029099c60d158f3a0506ba10333d83'
    z=load(v)
    assert len(z['tests'])==4
    for a in z['tests']:
        check(a,a['spectrum'],checked)
        assert not any(a['comparison'])
    print('RADIAL_TEST_CONTROLS',len(z['tests']))
    return z
def complete(z):
    dest=D/'deliverables/23MW'
    assert load(dest/'validation.json')['complete']
    with np.load(dest/'physical_fluxes.npz') as g:
        ids=set(map(int,np.r_[g['base_spectrum_id'],g['half_spectrum_id']]))
    records={}
    counts=Counter()
    stream=R/'radial_work.jsonl'
    if stream.exists():
        for line in stream.read_text().splitlines():
            row=json.loads(line)
            ev=row['event']
            counts[ev]+=1
            if ev=='begin':assert row['sha']==z['version']
            if ev=='complete_local':records[row['i']]=row
            if ev=='control' and not any(row['flags']):
                assert not any(row['comparison']) and records[row['i']]['outputs']==row['outputs']
                records[row['i']]=row
            if ev=='split':
                assert not any(row['flags'])
                records[row['i']]=row
    rows=[]
    for i in sorted(records.keys()&ids):
        rec=records[i]
        check(rec,i,rec.get('channel',checked))
        rows.append({'spectrum':i,'event':rec['event'],'channel':rec.get('channel',''),'outputs':rec['outputs']})
    n=Counter(a['event'] for a in rows)
    assigned={a['channel'] for a in rows if a['channel']}
    if stream.exists() and records:
        assert min(records)>0 and all(i in records for i in ids if i>=min(records))
    stats=dict(verified_benchmark_spectra=4,accepted_spectra=len(ids),recorded_events=dict(counts),
        production_control_calls=n['control'],retained_partitioned_spectra=n['split'],
        unpartitioned_spectra=len(ids)-n['split'],production_connections=len(assigned),
        all_retained_results_verified=True)
    if sys.argv[1]=='--export':
        root=D/'deliverables/diagnostics/partition23'
        root.mkdir(exist_ok=True,parents=True)
        with (root/'modes.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['spectrum','event','channel','outputs'])
            w.writeheader();w.writerows(rows)
        (root/'summary.json').write_text(json.dumps(stats,indent=2)+'\n')
        with (root/'SHA256SUMS').open('w') as f:
            names=['modes.csv','summary.json','../../SHA256SUMS','../../../src/check_nodes23.py',
                   '../../../results/full23/node_pairs/'+checked+'/verification.json']
            if stream.exists():names.append('../../../results/full23/radial_work.jsonl')
            for k in names:f.write(sha(root/k)+'  '+k+'\n')
    print('RADIAL_AUDIT_23',stats)
if __name__=='__main__':
    assert sys.argv[1:] in (['--test'],['--case'],['--export'])
    z=inspect()
    if sys.argv[1]!='--test':complete(z)
