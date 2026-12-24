"""Check every delivered profile against the actual accepted fine states, independent of flux bitwise tests."""
import json,csv,os,sys,hashlib,subprocess
import numpy as np
from pathlib import Path
from export_checked import D,sha
assert not sys.flags.optimize and sys.argv[1:] in (['--available'],['--export'])
release='--export'in sys.argv
root=D/'deliverables'
source=D.parent/'configs/experiment_manifest.json'
def obj(f):return json.loads(f.read_text())
manifest=obj(source)
split={g:manifest[g+'_MW'] for g in ['train','validation','test']}
assert split==dict(train=[18,20,22],validation=[19],test=[17,21,23])
assert manifest['physics_duration_s']==80 and manifest['nominal_dt_s']==2 and manifest['radial_cells']==25
times=np.arange(0,81,2)
def conf(c):
    x=obj(c/'configuration.json')
    assert x==obj(D/f'results/full{int(c.name[:-2])}/cfg.json')
    power=x['sources']['generic_heat'].pop('P_total')
    assert power==int(c.name[:-2])*1e6
    return x
shared=conf(root/'20MW')
same=('T_i_keV','T_e_keV','n_e_m3','psi_Wb','q_face','volume_m3','W_thermal_J','I_p_A')
with np.load(root/'20MW/reference_2s.npz',allow_pickle=False)as f:
    init={k:f[k][0]for k in same}
    rho=f['rho']
    faces=f['rho_face']
all_rows=[];review=[]
for p in range(17,24):
    c=root/f'{p}MW'
    if not (c/'SHA256SUMS').is_file():
        assert not release
        continue
    group,=[k for k,v in split.items()if p in v]
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=c,check=True)
    assert conf(c)==shared and (c/'torax_states_2s.pkl').stat().st_size>0
    chk=obj(c/'validation.json')
    assert chk['power_MW']==p and chk['end_s']==80 and chk['matched_geometry']
    fcsv=c/'profiles_2s.csv'
    table=np.genfromtxt(fcsv,delimiter=',',names=True)
    assert len(table)==41*25 and len(table.dtype.names)==10
    with np.load(c/'reference_2s.npz',allow_pickle=False)as m, np.load(c/'fine_all_steps.npz',allow_pickle=False)as h,np.load(c/'physical_fluxes.npz',allow_pickle=False)as f:
        assert set(m.files)==set(h.files) and np.array_equal(m['t_s'],times)
        assert np.all(np.diff(h['t_s'])>0) and h['t_s'][0]==0 and h['t_s'][-1]==80
        ix=np.searchsorted(h['t_s'],times)
        assert np.array_equal(f['half_t_s'],h['t_s'])
        assert f['half_flux_GB'].shape==(len(h['t_s']),3,17) and np.isfinite(f['half_flux_GB']).all()
        assert np.array_equal(m['rho'],rho) and np.array_equal(m['rho_face'],faces)
        assert all(np.array_equal(m[k][0],v)for k,v in init.items())
        assert all(np.isfinite(m[k]).all()and np.array_equal(m[k],h[k]if k in ('rho','rho_face')else h[k][ix])for k in m)
        for k in table.dtype.names:
            v=m[{'rho_norm':'rho','cell_volume_m3':'volume_m3'}.get(k,k)]
            if v.ndim==1 and v.shape[0]==41:v=v[:,None]
            assert np.array_equal(table[k].reshape(41,25),np.broadcast_to(v,(41,25)))
        assert all(m[k].shape==(41,25) and m[k].min()>0 for k in ('T_i_keV','T_e_keV','n_e_m3','volume_m3'))
        assert np.allclose(h['P_aux_W'],p*1.e6,rtol=1.e-12,atol=0)
        assert np.allclose(m['I_p_A'][[0,-1]],[3.e6,1.05e7],rtol=1.e-12,atol=0)
        for j,step in enumerate(ix):
            all_rows.append(dict(MW=p,split=group,t_s=int(times[j]),fine_index=int(step),spectrum_id=int(f['half_spectrum_id'][step]),
                last_physical_substep_s=float(m['dt_s'][j]),W_thermal_MJ=float(m['W_thermal_J'][j]*1.e-6)))
        review.append(dict(MW=p,split=group,frames=len(times),cells=len(table),fine_steps=len(h['t_s'])-1,
            W_end_MJ=float(m['W_thermal_J'][-1]*1.e-6),reference_sha256=sha(c/'reference_2s.npz'),archive_manifest=sha(c/'SHA256SUMS')))
        print('FRAME_CHECK',p,group,len(times),len(table),len(h['t_s'])-1,flush=True)
if release:
    assert len(all_rows)==287 and sum(r['cells']for r in review)==7175
    dst=root/'diagnostics/record_integrity'
    dst.mkdir(exist_ok=True,parents=True)
    for name,data in [('data_split.csv',review),('fine_indices.csv',all_rows)]:
        with (dst/name).open('w',newline='')as f:
            w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader();w.writerows(data)
    meta=dict(method='Every CSV value equals its NPZ field. All sample arrays match fine states at exact times, without interpolation. Numerical reproducibility is assessed separately.',sample_dt_s=2,solver_dt='variable',profile_count=len(all_rows),cell_records=len(all_rows)*25,split=split,records=review,code=sha(Path(__file__)),experiment_manifest=sha(source))
    (dst/'summary.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    (dst/'SHA256SUMS').write_text(''.join(sha(f)+'  '+f.name+'\n' for f in sorted(dst.iterdir()) if f.is_file()and f.name!='SHA256SUMS'))
print('FRAME_CHECK_COMPLETE',len(review),len(all_rows),len(all_rows)*25,flush=True)
