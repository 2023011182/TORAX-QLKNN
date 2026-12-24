"""Fail closed. Export a public reference only for a verified 80 s pair of independent solves."""
from export_checked import *
import csv,io
def data(path):
    restart=read(path/'resume.pkl')
    last=restart['t']
    base,half=[[read(path/'initial.pkl')] for _ in range(2)]
    for file in sorted(path.glob('interval_*.pkl'),key=lambda fi:float(fi.stem.split('_')[-1])):
        if float(file.stem.split('_')[-1])>last+1e-9:break
        d=read(file)
        assert len(d['half'])==2*len(d['base'])
        for x,y,z in zip(d['base'],d['half'][::2],d['half'][1::2]):
            assert abs(x[3]['t']-z[3]['t'])<1e-9
            assert abs(x[3]['h']/2-y[3]['h'])<1e-9 and abs(x[3]['h']/2-z[3]['h'])<1e-9
        base.extend(d['base'])
        half.extend(d['half'])
    assert abs(float(base[-1][0].t)-last)<1e-9 and abs(float(half[-1][0].t)-last)<1e-9
    return base,half
def arrays(pairs):
    d=stack(pairs)
    for k in ('res','stabilization','max_relative_increment'):
        v=np.stack([p[3][k] for p in pairs[1:]])
        d[k]=np.concatenate([np.zeros_like(v[:1]),v],axis=0)
    return d
def as_csv(d,path):
    with open(path,'w',encoding='utf-8',newline='') as fh:
        w=csv.writer(fh)
        w.writerow(['t_s','rho_norm','cell_volume_m3',*names,'psi_Wb','I_p_A','W_thermal_J','P_aux_W'])
        for i,t in enumerate(d['t_s']):
            for j,r in enumerate(d['rho']):
                w.writerow([t,r,d['volume_m3'][i,j],*[d[k][i,j] for k in (*names,'psi_Wb')],d['I_p_A'][i],d['W_thermal_J'][i],d['P_aux_W'][i]])
def compare_ref(path,base,fine):
    directpath=D/'results'/path
    if not (directpath/'resume.pkl').exists():return {}
    _,d,_=direct(directpath)
    dd=stack(d)
    times=np.array(sorted(set(np.round(dd['t_s'],9))&set(np.round(fine['t_s'],9))))
    if len(times)<2:return {}
    return {'n_common_exact':len(times),'last_s':float(times[-1]),'vs_direct_fine':metrics(choose(dd,exact(dd,times)),choose(fine,exact(fine,times)))}
def full(path,write_final=False):
    path=Path(path)
    cfg=json.loads((path/'cfg.json').read_text())
    power=cfg['sources']['generic_heat']['P_total']/1e6
    source=cfg['transport']['core_transport_models']['qlknn']
    assert source['model_name']=='qualikiz' and source['n_max_runs']==1
    a,b=data(path)
    c,f=arrays(a),arrays(b)
    rr=metrics(c,f)
    report={'power_MW':power,'end_s':float(f['t_s'][-1]),
            'base':checks(c,power),'half':checks(f,power),
            'grid_comparison':rr,'validated_duration_s':float(f['t_s'][-1]),
            'method':'TORAX finite volumes. First step stabilized IMEX Euler, then variable-step stabilized IMEX-BDF2 in conserved variables. Each distinct plasma state uses a full 16-wavenumber Fortran QuaLiKiz spectrum (17 active faces).',
            'residual_definition':'The residual is of the linearly stabilized time discretization including the converged thermodynamic mass. It is not a fully implicit backward-Euler residual.',
            'units_note':'Relative RMS ratios are dimensionless fractions. T_i and T_e in keV, n_e in m^-3. Times in physical seconds.',
            'temporal_threshold':0.01,
            'scope':'Numerical time-step test for this configured model at 25 radial cells. No experimental validation or spatial-convergence claim.'}
    valid=True
    for label,d in [('base',c),('half',f)]:
        q=report[label]
        q.update(max_discrete_residual=float(np.max(d['res'])),stabilization_max=np.max(d['stabilization'],axis=0).tolist(),
              max_step_change=np.max(d['max_relative_increment'],axis=0).tolist(),
              dt_range_s=[float(np.min(np.diff(d['t_s']))),float(np.max(np.diff(d['t_s'])))])
        valid=valid and q['max_discrete_residual']<1.e-8 and q['max_Ip_error_A']<.01 and q['max_Paux_error_W']<1. and q['max_pedestal_ne_relative_error']<1.e-8 and q['max_pedestal_Ti_error_keV']<1.e-8 and q['max_pedestal_Te_error_keV']<1.e-8
    valid=valid and all(rr[k]['max_ratio']<.01 for k in names)
    report['passed_to_end']=bool(valid)
    report['complete']=bool(abs(f['t_s'][-1]-80.)<1.e-9)
    if power==20:
        report['cross_method']=compare_ref('direct01',c,f)
    save(path/'recheck.json',report)
    print('Recheck',power,report['end_s'],report['passed_to_end'],'base',len(a),'fine',len(b),'max %',[round(rr[k]['max_ratio']*100,4) for k in names],flush=True)
    assert valid
    if not write_final:return
    assert report['complete']
    dst=D/'deliverables'/('%gMW'%power)
    dst.mkdir(exist_ok=True,parents=True)
    protocols=[]
    for fn in path.glob('protocol_*.json'):
        meta=json.loads(fn.read_text())
        assert meta['all_spectra_from_scratch'] and meta['contour_period']==1
        protocols.append(meta)
    assert protocols
    report['provenance']=protocols
    spectra=sorted(path.glob('call*.npz'))
    hashes=hashlib.sha256()
    for fp in spectra:
        buf=fp.read_bytes()
        hashes.update(buf)
        with np.load(io.BytesIO(buf)) as q:
            if int(q['mode'])!=1:raise ValueError(fp)
            for nm in ('efe_GB','efi_GB','pfe_GB','Ate','Ane','q','Ti0','Te','ne'):
                if not np.isfinite(q[nm][7:24]).all():raise ValueError((fp,nm))
    report.update(spectra_including_retries=len(spectra),spectrum_log_hash=hashes.hexdigest())
    tt=np.arange(0,81,2,dtype=float)
    ii=exact(f,tt)
    u=choose(f,ii)
    assert u['T_i_keV'].shape==(41,25) and len(c['rho'])==25
    np.savez_compressed(dst/'reference_2s.npz',**u)
    np.savez_compressed(dst/'fine_all_steps.npz',**f)
    np.savez_compressed(dst/'coarse_all_steps.npz',**c)
    as_csv(u,dst/'profiles_2s.csv')
    package={'states':[b[i][0] for i in ii],'posts':[b[i][1] for i in ii],'metadata':dict(reference_model='QuaLiKiz',version='2.8.7',torax_version='2.0.0',solver='stabilized variable-step IMEX-BDF2, full contour at each state',source='real_external_Fortran_QuaLiKiz',config_sha256=sha(path/'cfg.json'),dt_nominal=2.0,step_size_note='2 s is the sample spacing, not the internal step size',newton_residual_certified=False,initial_profiles='matched pedestal and LCFS at t=0'),
             'power_MW':power,'complete':True,'verified':True}
    with open(dst/'torax_states_2s.pkl','wb') as fh:pickle.dump(package,fh,protocol=5)
    save(dst/'configuration.json',cfg)
    save(dst/'validation.json',report)
    reloaded=np.load(dst/'reference_2s.npz')
    assert np.allclose(reloaded['t_s'],tt,rtol=0,atol=1.e-9)
    assert np.array_equal(reloaded['T_e_keV'],u['T_e_keV'])
    assert len(read(dst/'torax_states_2s.pkl')['states'])==41
    with open(dst/'SHA256SUMS','w') as f:
        for fp in sorted(dst.iterdir()):
            if fp.name!='SHA256SUMS' and fp.is_file():f.write(sha(fp)+'  '+fp.name+'\n')
    print('VERIFIED',dst)
if __name__=='__main__':full(D/'results'/sys.argv[1],'--export' in sys.argv)

