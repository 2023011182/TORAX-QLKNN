"""Recalculate temporal convergence from every saved field separately from flux-repeatability testing."""
from pathlib import Path
from export_checked import D,sha
import os,json,sys,numpy as np,subprocess,hashlib,csv
assert not sys.flags.optimize
def read(p):return json.loads(p.read_text())
target=D/'deliverables'
manifest=read(D.parent/'configs/experiment_manifest.json')
split={p:group for group in ['train','validation','test'] for p in manifest[group+'_MW']}
assert sorted(split)==list(range(17,24))
profiles=['T_i_keV','T_e_keV','n_e_m3']
def check(p):
    d=target/f'{p}MW'
    a=read(d/'validation.json')
    link=read(d/'lineage.json')
    assert (a['power_MW'],a['end_s'],a['validated_duration_s'])==(p,80,80)
    assert a['passed_to_end'] and a['complete'] and a['temporal_threshold']==.01
    assert link['exact_time_matches'] and link['end_s']==80 and link['MW']==p
    with np.load(d/'coarse_all_steps.npz',allow_pickle=False)as c,np.load(d/'fine_all_steps.npz',allow_pickle=False)as f,np.load(d/'reference_2s.npz',allow_pickle=False)as z,np.load(d/'physical_fluxes.npz',allow_pickle=False)as u:
        assert set(z.files)==set(c.files)==set(f.files)
        assert np.array_equal(z['t_s'],np.arange(41,dtype=float)*2)
        assert np.array_equal(c['t_s'],f['t_s'][::2])
        assert np.allclose((f['t_s'][:-2:2]+f['t_s'][2::2])/2,f['t_s'][1::2],rtol=0,atol=1.e-11)
        for kind,m in [('base',c),('half',f)]:
            t=m['t_s']
            assert (t[0],t[-1])==(0.,80.) and np.diff(t).min()>0
            assert np.allclose(np.diff(t),m['dt_s'][1:],rtol=0,atol=1.e-10)
            assert all(np.isfinite(m[k]).all() for k in m.files)
            assert np.allclose(m['P_aux_W'],p*1.e6,atol=1.e-5,rtol=0)
            assert np.allclose(m['I_p_A'],3.e6+7.5e6*t/80,atol=.01,rtol=0)
            assert all(np.min(m[k])>0 for k in (*profiles,'volume_m3','q_face','W_thermal_J'))
            assert np.max(abs(m['res']))<=1.e-8
            assert np.array_equal(u[kind+'_t_s'],t)
            assert u[kind+'_flux_GB'].shape==(len(t),3,17) and np.isfinite(u[kind+'_flux_GB']).all()
            assert np.allclose(u['rho_face'],np.arange(7,24)/25,rtol=0,atol=1.e-11)
            assert link[kind]['states']==len(t) and link[kind]['max_timing_gap_s']<=1.e-10
            for k in ('max_abs_state_to_history','max_abs_match_Ti_Te_ne19_q'):
                assert max(link[kind][k])<1.e-8
            assert link[kind]['max_Eaux_error_J']/(p*1e6*80)<1.e-9
            assert a[kind]['max_pedestal_ne_relative_error']<1.e-8
            for k in ('max_pedestal_Ti_error_keV','max_pedestal_Te_error_keV'):assert a[kind][k]<1.e-8
        assert z['rho'].shape==(25,) and z['rho_face'].shape==(26,)
        j=np.searchsorted(f['t_s'],z['t_s'])
        for k in z.files:
            v=f[k] if k in ('rho','rho_face')else f[k][j]
            assert np.array_equal(v,z[k]),('not a directly solved state',p,k)
        w=f['volume_m3'][::2]
        assert np.array_equal(w,c['volume_m3'])
        res=float(max(np.max(abs(m['res']))for m in (c,f)))
        report=dict(MW=p,split=split[p],coarse_steps=len(c['t_s'])-1,fine_steps=len(f['t_s'])-1,frames=len(j),max_residual=res)
        for k in profiles:
            truth=f[k][::2]
            delta=abs(c[k]-truth)
            rms=100.*np.sqrt(np.sum(delta**2*w,axis=1)/np.sum(truth**2*w,axis=1))
            loc=delta/truth*100.
            m,n=np.unravel_index(np.argmax(loc),loc.shape)
            assert rms.max()<1. and abs(rms.max()/100.-a['grid_comparison'][k]['max_ratio'])<1.e-11
            report[k+'_peak_pct']=float(rms.max())
            report[k+'_peak_s']=float(c['t_s'][np.argmax(rms)])
            report[k+'_point_pct']=float(loc[m,n])
            report[k+'_point_s']=float(c['t_s'][m])
            report[k+'_point_rho']=float(c['rho'][n])
        report['ref_hash']=sha(d/'reference_2s.npz')
        report['strict_original_pass']=any(l.startswith('FINAL_QA_OK full'+str(p)) for l in (D/f'logs/qa{p}.log').read_text(errors='replace').splitlines())
        print('TEMPORAL',p,len(j),report['fine_steps'],[round(report[k+'_peak_pct'],5)for k in profiles],'original_QA',report['strict_original_pass'],flush=True)
        return report
def main():
    assert sys.argv[1:]in (['--available'],['--export'])
    release=sys.argv[1]=='--export'
    rows=[check(p) for p in sorted(split) if release or (target/f'{p}MW/lineage.json').is_file()]
    assert rows
    if release:
        assert len(rows)==7
        output=target/'diagnostics/temporal_validation'
        output.mkdir(exist_ok=True,parents=True)
        with (output/'metrics.csv').open('w',newline='')as h:
            wr=csv.DictWriter(h,fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        (output/'metrics.json').write_text(json.dumps(dict(method='Time-step refinement at every common time. Volume-weighted relative L2. This validation does not guarantee identical pointwise fluxes.',source=sha(Path(__file__)),cases=rows),indent=2,allow_nan=False)+'\n')
        (output/'SHA256SUMS').write_text(''.join(sha(x)+'  '+x.name+'\n'for x in sorted(output.glob('metrics.*'))))
    print('TRAJECTORY_AUDITED',len(rows),sum(r['frames']for r in rows),flush=True)
if __name__=='__main__':main()
