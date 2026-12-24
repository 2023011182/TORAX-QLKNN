"""Bind additional stock reruns and flagged integrals to accepted spectra.
The original case manifests are read-only. Diagnostics are exported separately."""
from pathlib import Path
import json,csv,hashlib,sys
from collections import Counter
import numpy as np
assert not sys.flags.optimize and sys.argv[1:] in (['--available'],['--export'])
D=Path(__file__).resolve().parents[1]
base=D/'deliverables'
binary=D.parent/'vendor/QuaLiKiz/QuaLiKiz'
fields=['efi_GB','efe_GB','pfe_GB']
terms=(b'exceeds maxeval',b'integral is still not converged',b'hcubature ifail_cub',b'error stop')
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def clean(p):
    s=p.read_bytes().lower()
    assert not any(word in s for word in terms),p
def one(p):
    r=D/f'results/full{p}'
    dst=base/f'{p}MW'
    assert load(dst/'validation.json')['passed_to_end']
    with np.load(dst/'physical_fluxes.npz',allow_pickle=False) as a:
        g=dict(a)
    assert g['channels'].tolist()==['efi_GB_main_ion','efe_GB','pfe_GB']
    idmap={}
    for key in ('half','base'):
        for j,i in enumerate(g[key+'_spectrum_id']):
            idmap.setdefault(int(i),[]).append((key,j))
    def accepted(i):
        raw=r/('call%05d.npz'%i)
        with np.load(raw) as a:
            d=dict(a)
        assert int(d['mode'])==1
        mask=(d['rho']>.25)&(d['rho']<=.95)
        assert mask.sum()==17
        for k,j in idmap[i]:
            assert np.array_equal(np.stack([d['efi_GB'][mask,0],d['efe_GB'][mask],d['pfe_GB'][mask]]),g[k+'_flux_GB'][j])
        return d,mask,sha(raw)
    def compare_plan(path,d,mask):
        x=load(path)['scan_dict']
        assert len(x)==20
        for k,v in x.items():
            assert np.array_equal(v,d[k][mask]),(path,k)
    cold=[]
    for f in (r/'stock_recovery').glob('*/audit.json'):
        u=load(f)
        z=f.parent
        i=int(u['source_input'])
        t=float(u['time_s'])
        assert u['all_identical'] and u['standalone_binary_sha256']==sha(binary)
        match=np.flatnonzero(abs(g['half_t_s']-t)<1e-9)
        assert len(match)==1 and g['half_spectrum_id'][match[0]]==i
        d,mask,h=accepted(i)
        compare_plan(z/'parameters.json',d,slice(None))
        clean(z/'standalone.log')
        for k in fields:
            out=np.loadtxt(z/(k+'.dat'))
            assert out.shape==d[k].shape and out.shape[0]==26 and np.array_equal(out[mask],d[k][mask])
            assert u['max_absolute_difference_GB'][k]==0.
        cold.append(dict(MW=p,branch='half',time_s=t,spectrum_id=i,max_abs_GB=0.,active_faces=17,full_faces=26,input_sha256=h,stock_audit_sha256=sha(f)))
    flagged=[]
    for z in sorted((r/'failed_calls').glob('*')):
        i=int(z.name.split('_')[0])
        out=dict(MW=p,attempt=z.name,spectrum_id=i,disposition='absent_from_final_trajectory',accepted_on='',failed_log_sha256=sha(z/'failure.log'),replacement_audit_sha256='')
        if i in idmap:
            d,mask,h=accepted(i)
            extended=list((r/'quadrature_extended').glob(f'{i}_*/audit.json'))
            if extended:
                from review_high import review_high
                attempts,proof=review_high(p,i)
                assert z.name in attempts
                out.update(disposition='solved_80M_verified_160M',accepted_on=','.join(k for k,j in idmap[i]),replacement_audit_sha256=proof)
                flagged.append(out)
                continue
            entries=list((r/'quadrature_retry').glob(f'{i}_*/audit.json'))
            assert len(entries)==1,(z,entries)
            f=entries[0]
            m=f.parent
            a=load(f)
            assert a['index']==i and a['same_physical_input'] and a['successful_retry']
            assert a['maxpts']==20000000 and a['original_maxpts']==5000000
            assert sha(m/'input_before.json')==a['original_sha256']==sha(z/'parameters.json')
            assert sha(m/'input_retry.json')==a['accepted_sha256']
            compare_plan(m/'input_retry.json',d,mask)
            clean(m/'retry.log')
            with np.load(m/'accepted_flux.npz') as ref:
                for k in fields:assert np.array_equal(ref[k],d[k][mask])
            out.update(disposition='successful_same_state_recalculation',accepted_on=','.join(k for k,j in idmap[i]),replacement_audit_sha256=sha(f))
        flagged.append(out)
    print('HANDOVER',p,len(cold),dict(Counter(x['disposition'] for x in flagged)),flush=True)
    return cold,flagged
cases=[i for i in range(17,24) if (base/f'{i}MW/SHA256SUMS').exists()]
cold=[];flags=[]
for p in cases:
    c,f=one(p)
    cold+=c
    flags+=f
if sys.argv[1]=='--export':
    assert len(cases)==7
    assert all(sum(a['MW']==p for a in cold)>=n for p,n in [(19,12),(21,2),(23,2)])
    dest=base/'diagnostics/recovery'
    dest.mkdir(parents=True,exist_ok=True)
    for name,rows in [('stock_reruns',sorted(cold,key=lambda x:(x['MW'],x['time_s']))),('flagged_integrals',flags)]:
        with (dest/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary=dict(additional_full_face_checks=len(cold),max_absolute_flux_difference_GB=0.,logged_warnings=len(flags),
        recorded_outcomes=dict(Counter(x['disposition'] for x in flags)),
        distinct_retained_extended_spectra=len({(x['MW'],x['spectrum_id']) for x in flags if x['disposition']=='solved_80M_verified_160M'}),
        standalone_sha256=sha(binary),
        scope='Each recorded warning is checked against the final accepted spectra. Early cases without per-call warning logs have only independent spot checks.')
    (dest/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (dest/'SHA256SUMS').open('w') as f:
        for n in ('stock_reruns.csv','flagged_integrals.csv','summary.json','../../../src/review_handover.py','../../SHA256SUMS'):
            f.write(sha(dest/n)+'  '+n+'\n')
    print('HANDOVER_AUDIT_COMPLETE',summary)
