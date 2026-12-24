"""Cross-power verification, including the predefined train/validation/test split."""
from export_checked import *
import csv,datetime
base=D/'deliverables'
manifest=json.loads((D.parent/'configs/experiment_manifest.json').read_text())
split={int(p):s for s in ['train','validation','test'] for p in manifest[s+'_MW']}
assert split=={18:'train',20:'train',22:'train',19:'validation',17:'test',21:'test',23:'test'}
def verify(allow_incomplete=False):
    accepted={}
    cfg0=None
    x0=None
    seen=set()
    digests=set()
    codes=set()
    physics=set()
    drivers={}
    build=json.loads((D/'config/performance/build.json').read_text())
    for name,h in build['sha256'].items():assert sha(Path(name))==h
    library=D.parent/'vendor/QuaLiKiz/lib/libQLK-gcc-release-default-mpi.a'
    reference=(D/'src/qlk_repeat')
    alternative=D/'config/performance/qlk_yield'
    data={}
    for p in sorted(split):
        folder=base/f'{p}MW'
        if not (folder/'SHA256SUMS').exists() and allow_incomplete:continue
        subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=folder,check=True)
        v=json.loads((folder/'validation.json').read_text())
        src=json.loads((folder/'provenance.json').read_text())
        lines=json.loads((folder/'lineage.json').read_text())
        cfg=json.loads((folder/'configuration.json').read_text())
        assert cfg['sources']['generic_heat'].pop('P_total')==p*1.e6
        assert cfg['transport']['core_transport_models']['qlknn']['model_name']=='qualikiz'
        if cfg0 is None:cfg0=cfg
        assert cfg==cfg0,'configuration differs apart from heating power'
        assert v['power_MW']==p and lines['MW']==p and v['end_s']==lines['end_s']==80.
        assert v['complete'] and v['passed_to_end'] and v['temporal_threshold']==.01
        assert len(v['standalone'])==9 and all(s['all_identical'] for s in v['standalone'])
        assert [s['time_s'] for s in v['standalone']]==[0,.25,1.5,6,12,20,40,60,80]
        rck=src['hashes']
        drivers[p]=set()
        for entry in v['provenance']:
            assert entry['qlk_library']==sha(library)
            assert entry['code']['qlk_repeat']==sha(reference)
            assert entry['driver'] in {'qlk_repeat','qlk_yield'}
            assert entry['all_spectra_from_scratch'] and entry['contour_period']==1
            if entry['driver']=='qlk_yield':
                assert entry['actual_executable']==sha(alternative)
                assert entry['code']['../config/performance/qlk_yield']==sha(alternative)
                assert entry['code']['../config/performance/yield_idle.f90']==sha(D/'config/performance/yield_idle.f90')
            drivers[p].add(entry['driver'])
            physics.add(entry['qlk_library'])
        assert drivers[p]
        codes.add(tuple(rck[k] for k in ('src/sbdf.py','src/base.py','src/worker.py','src/qlk_repeat','../vendor/iterhybrid.mat2cols')))
        assert src['run_directory'] not in seen
        seen.add(src['run_directory'])
        h=sha(folder/'reference_2s.npz')
        assert h not in digests
        digests.add(h)
        c,f,u=[dict(np.load(folder/(fn+'.npz'))) for fn in ['coarse_all_steps','fine_all_steps','reference_2s']]
        ts=np.arange(0.,81.,2.)
        assert len(f['t_s'])==2*len(c['t_s'])-1==lines['half']['states']
        assert len(c['t_s'])==lines['base']['states']
        assert np.allclose(f['t_s'][::2],c['t_s'],rtol=0,atol=1e-10)
        assert np.allclose(np.diff(f['t_s']),np.repeat(.5*np.diff(c['t_s']),2),rtol=0,atol=1e-10)
        assert np.allclose(u['t_s'],ts,rtol=0,atol=1e-10)
        ids=exact(f,ts)
        xx=np.stack([u[k][0] for k in (*names,'psi_Wb')]+[u['rho']])
        if x0 is None:x0=xx
        assert np.array_equal(xx,x0)
        for k in names:
            assert np.all(np.isfinite(u[k])) and np.min(u[k])>0 and u[k].shape==(41,25)
            assert np.array_equal(u[k],f[k][ids])
        assert np.max(abs(u['P_aux_W']-p*1.e6))<1
        assert np.max(abs(u['I_p_A']-(3.e6+7.5e6*ts/80.)))<.01
        score=metrics(c,f)
        for k in names:
            assert score[k]['max_ratio']<.01
            assert abs(score[k]['max_ratio']-v['grid_comparison'][k]['max_ratio'])<1.e-12
        row={'MW':p,'split':split[p],'coarse_steps':len(c['t_s'])-1,'fine_steps':len(f['t_s'])-1,
             'snapshots':len(ts),'radial_cells':25,'common_times':len(c['t_s']),
             'max_Ti_pct':score[names[0]]['max_ratio']*100,
             'max_Te_pct':score[names[1]]['max_ratio']*100,
             'max_ne_pct':score[names[2]]['max_ratio']*100,
             'weighted_Ti_pct':score[names[0]]['weighted_ratio']*100,
             'weighted_Te_pct':score[names[1]]['weighted_ratio']*100,
             'weighted_ne_pct':score[names[2]]['weighted_ratio']*100,
             'max_scaled_residual':max(v['base']['max_discrete_residual'],v['half']['max_discrete_residual']),
             'rejected_intervals':v['n_rejected_comparisons'],
             'direct_standalone_checks':len(v['standalone']),
             'T_i_rho002_final_keV':u[names[0]][-1,0],'T_e_rho002_final_keV':u[names[1]][-1,0],
             'n_e_rho002_final_m3':u[names[2]][-1,0],'W_thermal_final_MJ':u['W_thermal_J'][-1]/1.e6}
        data[p]=u
        accepted[p]={'summary':row,'folder':folder.name,'reference_sha256':h,'checksums_sha256':sha(folder/'SHA256SUMS')}
        print('CHECKED_MW',p,row['fine_steps'],[round(row[k],5) for k in ['max_Ti_pct','max_Te_pct','max_ne_pct']],flush=True)
    assert len(codes)==len(physics)==1
    for p,a in data.items():
        for q,b in data.items():
            if q<=p:continue
            assert np.array_equal(a['rho'],b['rho']) and np.array_equal(a['t_s'],b['t_s'])
            assert np.max(np.abs(a['T_e_keV'][1:]-b['T_e_keV'][1:]))>1.e-6
    if allow_incomplete:
        print('Available verified cases',list(accepted),'remaining',sorted(set(split)-set(accepted)))
        return
    assert set(accepted)==set(split)
    records=[x['summary'] for x in accepted.values()]
    index={'complete':True,'MW_cases':accepted,'split_MW':{s:manifest[s+'_MW'] for s in ('train','validation','test')},
            'all_physical_inputs_identical_except_heating_power':True,'same_physics_library_and_geometry':True,
            'same_mpi_frontend_binary':len(set.union(*drivers.values()))==1,
            'mpi_frontends_by_MW':{str(p):sorted(v) for p,v in drivers.items()},
            'mpi_frontend_note':'Same original QuaLiKiz library. qlk_yield uses PMPI_Test to yield the dispatcher while idle. Solver, tolerances and physical model are identical. Steps differ adaptively.',
            'qlk_library_sha256':sha(library),
            'mpi_frontends_sha256':{'qlk_repeat':sha(reference),'qlk_yield':sha(alternative)},
            'same_initial_Ti_Te_ne_psi':True,'time_interpolation':False,'independent_time_grids':True,
            'scope':'Paired-time-step verification on 25 radial cells, not experimental validation.',
            'snapshots_total':sum(x['snapshots'] for x in records),'profile_rows_total':sum(x['snapshots']*x['radial_cells'] for x in records),
            'stock_recomputations_total':sum(x['direct_standalone_checks'] for x in records),
            'total_fine_steps':sum(x['fine_steps'] for x in records)}
    save(base/'reference_index.json',index)
    with open(base/'comparison.csv','w',encoding='utf-8',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    from series_report import make_report
    make_report(base,index,records)
    with open(base/'SHA256SUMS','w') as fh:
        for name in sorted(['reference_index.json','comparison.csv','verification.png','README_zh.txt']+[f'{n}MW/SHA256SUMS' for n in accepted]):
            fh.write(sha(base/name)+'  '+name+'\n')
    subprocess.run(['sha256sum','-c','SHA256SUMS'],cwd=base,check=True)
    print('ALL_SEVEN_VERIFIED',base)
if __name__=='__main__':verify('--available' in sys.argv)
