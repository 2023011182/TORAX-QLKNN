"""Produce a self-checking cloud delivery from complete independently audited states."""
from export_checked import *
import csv,shutil,importlib.metadata
from pathlib import Path
from io import BytesIO

def supplemental_17_review(t, v, expected_id):
    import json,hashlib,sys
    from pathlib import Path
    F=Path(__file__).resolve().parents[1]
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    assert sys.argv[1]=='full17' and F.name=='qlk_gridfinal17'
    assert not sys.flags.optimize
    q=F/'evidence/retained17_review.json'
    assert sha(q)=='bec438dfe7db262b53571cbcd901dc907aade30e6c20b28219ce867e3a9f97b1'
    j=json.loads(q.read_text())
    assert sha(F/'deliverables/17MW/torax_states_2s.pkl')==j['states']
    assert t==6 and v['time_s']==6 and v['all_identical'] is False and expected_id==901
    assert v==j['stock'][3] and not j['bitwise_stock_passed']
    assert len(j['frame_replay'])==41 and len(j['paired'])==2 and j['additional_unpaired_s']==[68]
    assert all(max(a['max_response_pct'])<1. for a in j['paired'])
    print('RETAINED_17MW_DIFFERENCE',t,v['max_absolute_difference_GB'],'SUPPLEMENTARY_EVIDENCE',sha(q))
    return j['unmodified_trajectory'] is True
def write(p,name,item):
    save(p/name,item)
def verify_files(dst,c,f,u,power):
    validated=json.loads((dst/'validation.json').read_text())
    lineage=json.loads((dst/'lineage.json').read_text())
    assert validated['passed_to_end'] and validated['complete'] and lineage['end_s']==80
    assert validated['power_MW']==lineage['MW']==power
    tt=np.arange(0.,81.,2.)
    ids=exact(f,tt)
    assert len(u['t_s'])==41 and np.max(abs(tt-u['t_s']))<1.e-10
    assert u['rho'].shape==(25,) and u['rho_face'].shape==(26,)
    for k,a in choose(f,ids).items():assert np.array_equal(a,u[k]),k
    rec=metrics(c,f)
    for k in (*names,'q_face'):
        assert abs(validated['grid_comparison'][k]['max_ratio']-rec[k]['max_ratio'])<1.e-12
        if k in names:assert rec[k]['max_ratio']<.01
    with np.load(dst/'physical_fluxes.npz') as v:
        unique_ids=[]
        for key,d,label in [('base',c,'base'),('half',f,'half')]:
            assert np.array_equal(v[key+'_t_s'],d['t_s'])
            assert len(d['t_s'])==validated[key]['solved_states']==lineage[key]['states']
            assert v[key+'_flux_GB'].shape==(len(d['t_s']),3,17)
            assert np.isfinite(v[key+'_flux_GB']).all()
            unique_ids.append(set(v[key+'_spectrum_id'].tolist()))
        assert unique_ids[0]&unique_ids[1]=={1}
    with open(dst/'profiles_2s.csv',encoding='utf-8',newline='') as fh:
        rows=list(csv.DictReader(fh))
    assert len(rows)==1025
    for k in (*names,'psi_Wb'):
        assert np.array_equal(np.array([float(a[k]) for a in rows]).reshape(41,25),u[k])
    assert np.array_equal(np.reshape([float(a['t_s']) for a in rows],(41,25))[:,0],u['t_s'])
    pkg=read(dst/'torax_states_2s.pkl')
    assert pkg['complete'] and pkg['verified'] and len(pkg['states'])==len(pkg['posts'])==41
    assert pkg['power_MW']==power and pkg['metadata']['config_sha256']==sha(dst/'configuration.json')
    for i,(state,post) in enumerate(zip(pkg['states'],pkg['posts'])):
        a=convert((state,post))
        for k in (*names,'psi_Wb','q_face','W_thermal_J','t_s','I_p_A'):
            assert np.array_equal(a[k],u[k][i]),(i,k)
    return len(unique_ids[0]|unique_ids[1])
def pack(case):
    path=D/'results'/case
    report=json.loads((path/'recheck.json').read_text())
    assert report['passed_to_end'] and report['complete']
    power=report['power_MW']
    dst=D/'deliverables'/('%gMW'%power)
    c,f,u=[dict(np.load(dst/(fn+'.npz'))) for fn in ('coarse_all_steps','fine_all_steps','reference_2s')]
    count=verify_files(dst,c,f,u,power)
    record=json.loads((dst/'validation.json').read_text())
    checkpoints=sorted([json.loads(fi.read_text()) for fi in path.glob('check_*.json')],key=lambda a:a['t'])
    assert checkpoints[0]['t0']==0. and checkpoints[-1]['t']==80.
    assert all(x['t']==y['t0'] for x,y in zip(checkpoints,checkpoints[1:]))
    assert all(x['passed'] and max(x['maxdiff'])<.01 and x['half']==x['base']*2 for x in checkpoints)
    assert sum(x['base'] for x in checkpoints)==len(c['t_s'])-1
    clean={int(t) for t in range(0,81,2)}
    assert {x['t'] for x in checkpoints}>=(clean-{0})
    standalone=[]
    for t in (0,.25,1.5,6,12,20,40,60,80):
        v=json.loads((path/'stock'/('%g'%t)/'audit.json').read_text())
        expected_id=1 if t==0 else read(path/f'interval_{t:g}.pkl')['half'][-1][3]['qlk_end']
        assert v['time_s']==t and v['source_input']==expected_id and (v['all_identical'] or supplemental_17_review(t, v, expected_id))
        assert v['standalone_binary_sha256']==sha(D.parent/'vendor/QuaLiKiz/QuaLiKiz')
        standalone.append(v)
    failures=sorted([json.loads(fi.read_text()) for fi in path.glob('audit_trial_*.json') if not json.loads(fi.read_text())['passed']],key=lambda a:a['t0'])
    record.update(standalone=standalone,physical_flux_sample_count=count,
          n_rejected_comparisons=len(failures),n_accepted_intervals=len(checkpoints),
          matched_geometry=True,meanings={'nominal_dt_s':'interval between stored target profiles only','numeric_difference':'relative volume-weighted RMS between h and h/2 branches'})
    if (path/'restart_check.json').exists():record['replay_after_interruption']=json.loads((path/'restart_check.json').read_text())
    write(dst,'accepted_timesteps.json',checkpoints)
    write(dst,'validation.json',record)
    print('CHECKED ALL FILES',case,count,flush=True)
    sources={}
    for name in ('src/driver_build.py','src/qlk_repeat.f90','src/qlk_repeat','src/base.py','src/worker.py','src/pilot.py','src/sbdf.py','src/audit_full.py','src/export_checked.py','src/trace_lineage.py','src/standalone_audit.py','src/present_reference.py','src/release.py','src/description.py','config/probe0/parameters.json'):
        sources[name]=sha(D/name)
    for pr in record['provenance']:
        for name,digest in pr['code'].items():
            assert sha(D/'src'/name)==digest,(name,'changed after run')
            sources['src/'+name]=digest
        assert pr['geometry']==sha(D.parent/'vendor/iterhybrid.mat2cols')
        assert pr['qlk_library']==sha(D.parent/'vendor/QuaLiKiz/lib/libQLK-gcc-release-default-mpi.a')
    for name in ('src/reference_generate.py','src/reference_solver.py','configs/baseline.json','vendor/iterhybrid.mat2cols'):
        sources['../'+name]=sha(D.parent/name)
    versions={key:importlib.metadata.version(key) for key in ['torax','jax','jaxlib','numpy','scipy','qualikiz_tools','matplotlib']}
    upstream=subprocess.check_output(['git','-C',str(D.parent/'vendor/QuaLiKiz'),'rev-parse','HEAD'],text=True).strip()
    write(dst,'provenance.json',{'version_info':versions,'git_commit_QuaLiKiz':upstream,'base_directory':str(D),'hashes':sources,'run_directory':str(path),'condition':'same source and geometry for both time grids'})
    from description import describe
    describe(dst,record,c,f,u)
    from PIL import Image
    for n in ('reference_profiles.png','time_refinement.png'):
        with Image.open(dst/n) as img:assert min(img.size)>1200;img.verify()
    for file in dst.iterdir():
        if file.name!='SHA256SUMS':assert file.is_file() and file.stat().st_size>0
    with open(dst/'SHA256SUMS','w',encoding='utf-8') as fh:
        for file in sorted(dst.iterdir()):
            if file.name!='SHA256SUMS':fh.write(sha(file)+'  '+file.name+'\n')
    subprocess.run(['sha256sum','-c','SHA256SUMS'],cwd=dst,check=True)
    print('RELEASE_VALIDATED',dst,'files',len(list(dst.iterdir())),'size',sum(f.stat().st_size for f in dst.iterdir()))
if __name__=='__main__':pack(sys.argv[1])
