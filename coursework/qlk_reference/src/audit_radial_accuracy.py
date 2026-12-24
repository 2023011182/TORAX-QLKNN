"""Independent reference integrator checks. No surrogate or trained predictions are used."""
from pathlib import Path
import os,sys,json,hashlib,csv,subprocess
import numpy as np
D=Path(os.environ['D'])
root=D/'deliverables'
assert not sys.flags.optimize and sys.argv[1:]in (['--available'],['--export'])
final=sys.argv[1]=='--export'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def obj(p):return json.loads(p.read_text())
primary=('T_i_keV','T_e_keV','n_e_m3')
all_rows=[];summary=[]
for p in range(17,24):
    f=root/f'{p}MW'
    if not (f/'SHA256SUMS').is_file():
        assert not final
        continue
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=f,check=True)
    report=obj(f/'validation.json')
    assert report['end_s']==80 and report['complete']
    with np.load(f/'coarse_all_steps.npz')as c,np.load(f/'fine_all_steps.npz')as h:
        ct=c['t_s'];ht=h['t_s'];rho=c['rho']
        assert np.array_equal(rho,h['rho']) and len(rho)==25
        assert len(ht)==2*len(ct)-1 and np.allclose(ct,ht[::2],atol=1e-9,rtol=0)
        vols=c['volume_m3']; assert np.allclose(vols,h['volume_m3'][::2],rtol=1.e-12,atol=1.e-13)
        assert vols.shape==(len(ct),25)and np.min(vols)>0
        rows=np.flatnonzero(np.isin(ct,np.arange(0,81,2)))
        assert np.array_equal(ct[rows],np.arange(0,81,2))
        for region,mask in [('full',rho>0),('scoring',(rho>=.25)&(rho<.90))]:
            w=vols*mask[None,:];assert int(mask.sum())==(25 if region=='full' else 16)
            row=dict(MW=p,region=region,radial_cells=int(mask.sum()),paired_times=len(ct),reported_frames=41,base_steps=len(ct)-1,
                fine_steps=len(ht)-1,linear_residual=max(report[g]['max_discrete_residual']for g in ('base','half')),manifest=sha(f/'SHA256SUMS'))
            for m in primary:
                d=c[m];hh=h[m][::2]
                err=np.sqrt(np.sum(w*((d-hh)**2),axis=-1)/np.sum(w*(hh**2),axis=-1))
                assert np.all(np.isfinite(err)) and err[0]==0
                i=int(np.argmax(err));j=rows[np.argmax(err[rows])]
                if region=='full':
                    assert float(err[i])<.01 and abs(float(err[i])-report['grid_comparison'][m]['max_ratio'])<1.e-11
                row[m]=dict(max_pct=float(100*err[i]),t_at_max=float(ct[i]),frame_max_pct=float(100*err[j]),frame_t_at_max=float(ct[j]),
                    matching_instants_at_or_above_1pct=int((err>=.01).sum()),frames_at_or_above_1pct=int((err[rows]>=.01).sum()))
                for a in rows:all_rows.append(dict(mw=p,region=region,variable=m,t=float(ct[a]),coarse_vs_fine_pct=float(err[a]*100)))
            summary.append(row)
            print('CHECK_REGION',p,region,len(ct)-1,*[round(row[m]['max_pct'],6)for m in primary],'frames',*[round(row[m]['frame_max_pct'],6)for m in primary],flush=True)
if final:
    assert len(summary)==14 and len(all_rows)==7*2*3*41
    dst=root/'diagnostics/scoring_domain'
    dst.mkdir(exist_ok=True)
    (dst/'summary.json').write_text(json.dumps(dict(code=sha(Path(__file__)),regions=summary,
        scope='Full volume is the original criterion. The interior scoring region is an additional sensitivity diagnostic only. The reference norm in each region is its fine volume norm at the same time. No temporal interpolation.'),indent=2,allow_nan=False)+'\n')
    with (dst/'frames.csv').open('w',newline='')as fp:
        w=csv.DictWriter(fp,fieldnames=list(all_rows[0]))
        w.writeheader();w.writerows(all_rows)
    (dst/'SHA256SUMS').write_text(''.join(sha(dst/n)+'  '+n+'\n'for n in ['summary.json','frames.csv']))
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=dst,check=True)
    print('ALL_REGIONS',len(summary),len(all_rows),sha(dst/'SHA256SUMS'))
