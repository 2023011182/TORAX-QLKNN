"""Independent state-to-state and Fortran input audit for the accepted branches."""
import audit_full as au
from export_checked import *
import io
from concurrent.futures import ThreadPoolExecutor
fields=['Ti0','Te','ne','q']
sl=slice(7,24)
def xmat(s):
    k=s.core_profiles.kinetic
    return np.column_stack([k.T_i.value,k.T_e.value,s.core_profiles.poloidal_flux.psi.value,k.n_e.value/1.e20])
def ff(s):
    k=s.core_profiles.kinetic
    def face(x):return .5*(x[6:23]+x[7:24])
    return np.array([face(k.T_i.value),face(k.T_e.value),face(k.n_e.value)/1.e19,s.core_profiles.poloidal_flux.q_face[sl]])
def state_flux(z):
    path,idx,s=z
    fp=path/f'call{idx:05d}.npz'
    with np.load(io.BytesIO(fp.read_bytes())) as q:
        assert int(q['mode'])==1,idx
        assert np.array_equal(np.flatnonzero((q['rho']>.25)&(q['rho']<=.95)),np.arange(7,24))
        delta=abs(np.stack([q[v][sl] for v in fields])-ff(s))
        assert np.max(delta)<1.e-10,(idx,delta.max(axis=1))
        tr=np.array([q['efi_GB'][sl,0],q['efe_GB'][sl],q['pfe_GB'][sl]])
        assert tr.shape==(3,17) and np.isfinite(tr).all()
        return delta.max(axis=1),tr
def check(path,write):
    config=json.loads((path/'cfg.json').read_text())
    power=config['sources']['generic_heat']['P_total']/1.e6
    grids=au.data(path)
    end=float(grids[0][-1][0].t)
    summary={'end_s':end,'MW':power,'fields':fields,'exact_time_matches':True}
    data={}
    for key,seq in zip(['base','half'],grids):
        counts=[1]
        gap=[]
        history=[]
        for a,b in zip(seq,seq[1:]):
            meta=b[3]
            assert meta['branch']==key and meta['positive']
            assert meta['qlk_end']>meta['qlk_begin']
            counts.append(meta['qlk_end'])
            gap.append(max(abs(float(a[0].t)+meta['h']-float(b[0].t)),abs(float(b[0].t)-meta['t']),abs(float(b[0].dt)-meta['h']),abs(float(b[2][-1])-meta['h'])))
            history.append(abs(np.asarray(b[2][0])-xmat(a[0])).max(axis=0))
            assert all(np.isfinite(v).all() for v in b[2])
        assert max(gap)<1.e-9
        assert np.max(history)<1.e-10,(key,np.max(history,axis=0))
        tt=np.array([float(p[0].t) for p in seq])
        assert len(set(counts))==len(counts)
        assert all(b>a for a,b in zip(counts,counts[1:]))
        jobs=[(path,idx,p[0]) for idx,p in zip(counts,seq)]
        with ThreadPoolExecutor(3) as pool:
            ds,flux=zip(*pool.map(state_flux,jobs))
        a=np.asarray(flux)
        aux=np.array([float(p[1].E_aux_total) for p in seq])
        err=np.max(abs(aux-tt*power*1.e6))
        assert err<.5,err
        summary[key]={'states':len(seq),'max_abs_state_to_history':np.max(history,axis=0).tolist(),
            'max_abs_match_Ti_Te_ne19_q':np.max(ds,axis=0).tolist(),'max_timing_gap_s':float(max(gap)),
            'max_Eaux_error_J':float(err),'flux_rms_GB':np.sqrt(np.mean(a**2,axis=(0,2))).tolist(),
            'last_spectrum_id':int(counts[-1])}
        data[key+'_t_s']=tt
        data[key+'_spectrum_id']=np.array(counts)
        data[key+'_flux_GB']=a
        print(key,summary[key],flush=True)
    save(path/'lineage.json',summary)
    if write:
        assert abs(end-80.)<1.e-9
        dst=D/'deliverables'/('%gMW'%power)
        dst.mkdir(exist_ok=True,parents=True)
        save(dst/'lineage.json',summary)
        np.savez_compressed(dst/'physical_fluxes.npz',**data,rho_face=grids[0][0][0].geometry.rho_face_norm[sl],
              channels=np.array(['efi_GB_main_ion','efe_GB','pfe_GB']))
if __name__=='__main__':check(D/'results'/sys.argv[1],'--export' in sys.argv)
