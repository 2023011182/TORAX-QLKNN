"""Independent reconstruction and audit at exactly solved times. No interpolation."""
from pathlib import Path
import json,os,pickle,sys,hashlib,subprocess,time
import numpy as np
D=Path(__file__).resolve().parent.parent
names=('T_i_keV','T_e_keV','n_e_m3')
def save(path,obj):
    tmp=path.with_name(path.name+'.part')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=1))
    tmp.replace(path)
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        while b:=f.read(2**20):h.update(b)
    return h.hexdigest()
def read(path):
    with open(path,'rb') as f:return pickle.load(f)
def convert(pair):
    s,p=pair[:2]
    k=s.core_profiles.kinetic
    b=s.core_profiles.poloidal_flux
    g=s.geometry
    tr=s.core_transport.turbulent.total
    return dict(t_s=float(s.t),dt_s=float(s.dt),
        T_i_keV=k.T_i.value,T_e_keV=k.T_e.value,n_e_m3=k.n_e.value,
        psi_Wb=b.psi.value,q_face=b.q_face,I_p_A=b.I_p_profile_face[-1],
        volume_m3=np.diff(g.volume_face),rho=g.rho_norm,rho_face=g.rho_face_norm,
        W_thermal_J=p.W_thermal_total,P_aux_W=p.P_aux_total,
        chi_i_m2s=tr.chi_face_ion,chi_e_m2s=tr.chi_face_el,
        D_e_m2s=tr.d_face_el,V_e_ms=tr.v_face_el)
def stack(pairs):
    fields=[convert(x) for x in pairs]
    d={k:np.stack([f[k] for f in fields]) for k in fields[0]}
    assert all(np.isfinite(f).all() for f in d.values())
    assert all(np.min(d[k])>0 for k in (*names,'volume_m3','q_face','W_thermal_J'))
    assert np.all(np.diff(d['t_s'])>0)
    for k in ['rho','rho_face']:
        assert np.max(abs(d[k]-d[k][0]))<1.e-12
        d[k]=d[k][0]
    assert np.all(np.diff(d['rho'])>0)
    return d
def choose(d,ii):
    return {k:(a if k in ['rho','rho_face'] else a[ii]) for k,a in d.items()}
def exact(d,times):
    t=d['t_s']
    indices=np.searchsorted(t,np.asarray(times)-1e-9)
    if np.any(indices>=len(t)) or np.max(abs(t[indices]-times))>1e-8:
        raise ValueError('Missing a required solved time')
    return indices
def metrics(c,f):
    i=exact(f,c['t_s'])
    v=f['volume_m3'][i]
    t=c['t_s']
    w=np.diff(t)
    wt=(np.r_[w,0.]+np.r_[0.,w])*.5
    stats={}
    for k in (*names,'q_face'):
        a=c[k]
        b=f[k][i]
        vol=v if k!='q_face' else np.ones_like(b)
        err2=np.sum((a-b)**2*vol,axis=1)
        ref2=np.sum(b**2*vol,axis=1)
        delta=np.sqrt(err2/ref2)
        stats[k]=dict(weighted_ratio=float(np.sqrt((err2@wt)/(ref2@wt))),
             max_ratio=float(delta.max()),time_of_max_s=float(t[delta.argmax()]),final_ratio=float(delta[-1]))
    return stats
def checks(d,power):
    t=d['t_s']
    j=int(np.argmin(abs(d['rho']-.9)))
    assert abs(d['rho'][j]-.9)<1e-10
    itarget=3.e6+t/80.*7.5e6
    ntarget=(.3+.4*t/80.)*itarget/1.e6/(np.pi*4.)*1.e20
    q=dict(
        max_Ip_error_A=float(abs(d['I_p_A']-itarget).max()),
        max_Paux_error_W=float(abs(d['P_aux_W']-power*1.e6).max()),
        max_pedestal_Ti_error_keV=float(abs(d['T_i_keV'][:,j]-1.).max()),
        max_pedestal_Te_error_keV=float(abs(d['T_e_keV'][:,j]-1.).max()),
        max_pedestal_ne_relative_error=float(abs(d['n_e_m3'][:,j]/ntarget-1.).max()),
        q_min=float(d['q_face'].min()),time_s=float(t[-1]),solved_states=len(t),
        minima={k:float(d[k].min()) for k in names},
        maxima={k:float(d[k].max()) for k in names})
    return q
def direct(path):
    sr=read(path/'resume.pkl')
    zero=read(path/'init.pkl')
    c,f=[zero],[zero]
    files=sorted(path.glob('trajectory_*.pkl'),key=lambda p:float(p.stem.split('_')[1]))
    for fi in files:
        if float(fi.stem.split('_')[1])>sr['t']+1e-10:break
        interval=read(fi)
        c.extend(interval['base'])
        f.extend(interval['half'])
    ls=[json.loads(line) for line in (path/'audit.jsonl').read_text().splitlines() if line.strip()]
    lookup={(r['branch'],round(r['t0'],10),round(r['t'],10)):r for r in ls if r['accepted']}
    matched=[]
    for pairs,label in [(c,'base'),(f,'half')]:
        for first,second in zip(pairs,pairs[1:]):
            key=(label,round(float(first[0].t),10),round(float(second[0].t),10))
            rec=lookup[key]
            assert rec['physical'] and rec['err']<1.e-4
            assert rec['calls'][1]-rec['calls'][0]==rec['iteration']
            matched.append(rec)
    return c,f,dict(max_scaled_implicit_residual=max(r['err'] for r in matched),
        max_per_channel=np.max([r['best'][-1] for r in matched],axis=0).tolist(),
        rejected_trials=sum(not r['accepted'] for r in ls if r['t']<=sr['t']+1e-9),
        qlk_evaluations_in_accepted_steps=sum(r['iteration']+1 for r in matched))
def bdf(path,until=np.inf):
    pairs=[read(path/'initial.pkl')]
    for p in sorted(path.glob('interval_*.pkl'),key=lambda p:float(p.stem.split('_')[1])):
        if float(p.stem.split('_')[1])>until+1e-10:break
        pairs.extend(read(p))
    return pairs
def main():
    path=D/'results'/sys.argv[1]
    cfg=json.loads((path/'cfg.json').read_text())
    power=cfg['sources']['generic_heat']['P_total']/1.e6
    c,f,detail=direct(path)
    dc,df=stack(c),stack(f)
    report=dict(base=checks(dc,power),half=checks(df,power),difference=metrics(dc,df),implicit=detail)
    print(json.dumps(report,indent=1))
    save(path/'verified_span.json',report)
    np.savez(path/'paired_progress.npz',**df)
if __name__=='__main__':main()

