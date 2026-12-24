"""Release the predeclared training experiment only after all seven cases are complete."""
from pathlib import Path
import sys,json,hashlib,os,subprocess
from datetime import datetime,timezone
import numpy as np
X=Path(__file__).resolve().parents[1]
R=X.parent/'qlk_reference'/'deliverables'
def obj(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,data):
    raw=(json.dumps(data,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=2)+'\n').encode()
    if p.exists():assert p.read_bytes()==raw
    else:
        with p.open('xb')as f:f.write(raw)
def confirm():
    assert X.name=='qlk_experiments' and not sys.flags.optimize
    assert sha(X/'checks/input_hashes.json')=='8627ecae83d4dcde412f17230f9fbc7386decba1bdbc8c92b53f0fae05cdbf30'
    for rel,h in obj(X/'checks/input_hashes.json').items():assert sha(X/rel)==h
    assert sha(X/'checks/training_windows.json')=='ba67144b6a80d1303268838c27d374e2caaa007ad3d451a2263eb257ddee2c90'
    a=obj(X/'configs/comparison_protocol.json')
    assert a['train']==[18,20,22] and a['val']==[19] and a['test']==[17,21,23]
    assert not (X/'data/point_test.npz').exists()
    assert sorted(z.name for z in (X/'references').glob('*.pkl'))==['ref_train_18.pkl','ref_train_20.pkl','ref_train_22.pkl','ref_val_19.pkl']
    return a
def verify():
    a=confirm()
    numerics={}
    for p in range(17,24):
        f=R/f'{p}MW'
        assert (f/'SHA256SUMS').is_file(),('incomplete',p)
        subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=f,check=True)
        v=obj(f/'validation.json')
        assert v['end_s']==80 and v['complete'] and v['power_MW']==p and v['matched_geometry']
        assert v['temporal_threshold']==.01
        peak=[v['grid_comparison'][k]['max_ratio']for k in ('T_i_keV','T_e_keV','n_e_m3')]
        assert all(0<=z<.01 for z in peak)
        assert all(0<=v[g]['max_discrete_residual']<=1e-8 for g in ('base','half'))
        m=obj(f/'accepted_timesteps.json')
        assert m[0]['t0']==0 and m[-1]['t']==80 and all(x['passed'] and x['t']>x['t0'] and max(x['maxdiff'])<.01 for x in m)
        assert all(x['t']==y['t0']for x,y in zip(m,m[1:]))
        l=obj(f/'lineage.json')
        assert l['end_s']==80 and l['MW']==p and all(l[q]['max_timing_gap_s']<1e-10 for q in ('half','base'))
        if str(p) in a['reference']:assert sha(f/'torax_states_2s.pkl')==a['reference'][str(p)]['sha']
        failures=[z['time_s']for z in v.get('standalone',[])if not z['all_identical']]
        numerics[p]=dict(manifest=sha(f/'SHA256SUMS'),peak=peak,standalone_mismatches=failures,reported_pass=v['passed_to_end'])
        print('RELEASE_CHECK',p,m[-1]['t'],np.round(100*np.array(peak),5),failures,flush=True)
    d=R/'diagnostics'
    for z in ('record_integrity','independent_flux_reviews','paired_followup_23','local_grid_22'):
        subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=d/z,check=True)
    qc=obj(d/'record_integrity/summary.json')
    assert qc['profile_count']==287 and qc['cell_records']==7175
    replay=obj(d/'independent_flux_reviews/summary.json')
    assert replay['samples']==287 and replay['exact']+len(replay['differing'])==287
    gate=X/'checks/ready_for_training.json'
    save(gate,{'numerics':numerics,'replay':sha(d/'independent_flux_reviews/summary.json'),'records':sha(d/'record_integrity/summary.json'),
        'audit':sha(Path(__file__)),'point_and_profile_hashes':sha(X/'checks/input_hashes.json'),
        'scope':'Verified resolution in time on a fixed spatial mesh. Flux replay differences remain in the record. No statement of experimental accuracy.'})
    print('TRAINING_DATA_RELEASE',sha(gate),flush=True)
if __name__=='__main__':verify()
