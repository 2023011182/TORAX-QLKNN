"""Match every two-second reference sample to a retained flux call and to a full fresh external replay."""
from pathlib import Path
import json,csv,os,sys,hashlib,subprocess,shutil
from collections import Counter
import numpy as np
from export_checked import D,sha
from partner17 import sig,files
assert sys.argv[1:] in (['--available'],['--export']) and not sys.flags.optimize
release=sys.argv[1]=='--export'
audit=D/'results/independent_replay'
ev=audit/'cloud_evidence_1'
subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=ev,check=True)
collections=[(ev/'results/independent_replay'/k/'comparison.jsonl',h) for k,h in [
    ('primary1','85c60ff1c1423fedf8ba65ca9f467eadb1ff8b8db37d6e84c79e3d08c900e015'),('east1','92b9b880da83d510da7869f8ea2a0a3d7f7206e95c9999c19922a1b4583a647f')]]
if release:
    for k in ('primary2','east2'):
        z=audit/k
        collections.append((z/'comparison.jsonl',(z/'comparison.sha256').read_text().split()[0]))
proofs={}
for path,h in collections:
    assert sha(path)==h
    for row in map(json.loads,path.open()):
        sel=row['selection']
        p,t=sel['MW'],sel['t']
        assert p in range(17,24) and t in range(0,81,2)
        assert (p,t) not in proofs and row['review']==sha(ev/'src/independent_full26.py')
        assert not row['warning'],('unresolved replay warning',p,t)
        assert bool(row['changed_face'])==(row['retained']!=row['cold26'])==(max(row['diff'].values())>0)
        proofs[p,t]=row
assert len(proofs)==(287 if release else 270)
out=[]
verified=0
for p in range(17,24):
    x=(D.parent/'qlk_gridcheck17'if p==17 else D)/f'results/full{p}'
    if p==17:
        assert sha(D.parent/'qlk_gridcheck17/evidence/immutable_prefix.json')=='0680b74d469c0cea40cdb6c655d173d7ceb7d7feb705e0d7845e923623358d2f'
        assert sha(D/'deliverables/17MW/SHA256SUMS')==sha(D.parent/'qlk_gridcheck17/deliverables/17MW/SHA256SUMS')
    archive=D/f'deliverables/{p}MW'
    if not x.exists():
        assert not release and p==23
        continue
    complete=(archive/'physical_fluxes.npz').exists()
    if release:assert complete
    if complete:
        with np.load(archive/'physical_fluxes.npz',allow_pickle=False)as f:
            ft=f['half_t_s']; ids=f['half_spectrum_id']
    else:
        ok={json.loads(z.read_text())['trial']for z in x.glob('check_*.json')}
        ts=[z for z in map(json.loads,(x/'step_data.jsonl').open())if z['trial']in ok and z['branch']=='half']
        ft=np.array([0]+[z['t']for z in ts])
        ids=np.array([1]+[z['qlk_end']for z in ts])
    for t in range(0,81,2):
        if not release and (p,t) not in proofs:continue
        z=proofs[p,t]
        sel=z['selection']
        j,=np.flatnonzero(ft==t)
        i=int(ids[j])
        assert i==sel['index'],('reselected after original test',p,t,i,sel['index'])
        src=x/f'call{i:05d}.npz'
        assert sha(src)==sel['sha'],('changed call',p,t,i)
        with np.load(src,allow_pickle=False)as a:
            data={k:a[k]for k in a.files if k not in [*files,'mode','elapsed']}
            origin={k:a[k][7:24]for k in files}
        assert sig(data)==z['input'] and sig(origin)==z['retained']
        verified+=1
        out.append(dict(MW=p,time_s=t,source=i,identical=(z['retained']==z['cold26']),
            differing_faces=' '.join(map(str,z['changed_face'])),**{'max_abs_'+k:z['diff'][k]for k in files},
            input_sha256=z['input'],saved_flux_sha256=z['retained'],independent_flux_sha256=z['cold26']))
    rows=[v for v in out if v['MW']==p]
    print('SAMPLES',p,len(rows),'mismatch times',[v['time_s']for v in rows if not v['identical']],flush=True)
if release:
    assert verified==287
    prod=D/'deliverables/diagnostics/independent_flux_reviews'
    prod.mkdir(parents=True,exist_ok=True)
    with (prod/'replay_comparison.csv').open('w',newline='')as f:
        wr=csv.DictWriter(f,fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)
    summary=dict(samples=verified,exact=sum(x['identical']for x in out),differing=[x for x in out if not x['identical']],
      method='Initial spectrum and every two seconds on the accepted fine trajectory. Fresh 26-face driver, compare the 17 active faces. This test checks flux replay, not temporal convergence of the profiles.',
      code=sha(Path(__file__)),checks=[h for _,h in collections])
    (prod/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    (prod/'SHA256SUMS').write_text(''.join(sha(f)+'  '+f.name+'\n' for f in sorted(prod.iterdir())if f.is_file() and f.name!='SHA256SUMS'))
print('REPLAY_LINKED',verified,len(proofs),flush=True)
