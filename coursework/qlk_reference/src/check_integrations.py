"""Stress-test actual accepted spectra at power-specific peak differences.
Only direct standalone QuaLiKiz. Outputs are separate from production trajectories.
"""
from worker import *
from export_checked import sha,save,names
import sys,csv
base=D/'deliverables'
powers=(18,20,22,19,17,21,23)
def loadj(path):return json.loads(path.read_text())
def stock(p,idx):
    root=D/'results'/f'full{p}'
    cold=root/'integration_checks'/str(idx)
    cold.mkdir(exist_ok=True,parents=True)
    inp=root/('call%05d.npz'%idx)
    record=cold/'audit.json'
    if record.exists():
        a=loadj(record)
        assert a['input_sha']==sha(inp) and a['standalone_sha']==sha(QLK) and a['maxpts']==20000000
        assert all(sha(cold/n)==h for n,h in a['file_sha'].items())
        return a
    with np.load(inp) as d:
        assert int(d['mode'])==1
        q=QuaLiKizPlan.from_json(str(D/'config/probe0/parameters.json'))
        mask=(d['rho']>.25)&(d['rho']<=.95)
        assert int(mask.sum())==17
        for k in q['scan_dict']:q['scan_dict'][k]=d[k][mask].copy()
        q['xpoint_base']['meta'].update(simple_mpi_only=False,maxruns=1,verbose=False,maxpts=20000000.)
        with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
            run=rg.qrun.QuaLiKizRun(parent_dir=tmp,binaryrelpath=str(QLK),name='check',qualikiz_plan=q,verbose=False)
            run.prepare()
            run.generate_input()
            cwd=Path(tmp)/'check'
            shutil.copy2(cwd/'parameters.json',cold/'parameters.json')
            proc=subprocess.run(['mpirun','--bind-to','none','--mca','mpi_yield_when_idle','1','-np','14',str(QLK)],
                                 cwd=cwd,capture_output=True,timeout=330)
            raw=proc.stdout+proc.stderr
            (cold/'standalone.log').write_bytes(raw)
            proc.check_returncode()
            warnings=[k for k in ['exceeds maxeval','integral is still not converged','hcubature ifail_cub','error stop'] if k.encode() in raw.lower()]
            assert not warnings,(p,idx,warnings)
            delta={}
            for k in files:
                f=cwd/'output'/(k+'.dat')
                shutil.copy2(f,cold/f.name)
                a=np.loadtxt(f)
                b=d[k][mask]
                assert a.shape==b.shape and np.isfinite(a).all()
                delta[k]=float(np.max(abs(a-b)))
            audit={'power_MW':p,'spectrum':int(idx),'maxpts':20000000,'active_faces':17,'warnings':warnings,
                   'input_sha':sha(inp),'standalone_sha':sha(QLK),'max_abs_GB':delta,
                   'file_sha':{n:sha(cold/n) for n in ['parameters.json','standalone.log']+[f+'.dat' for f in files]}}
            save(record,audit)
            print('RECOMPUTED',p,idx,delta,flush=True)
            return audit

def review(p):
    dst=base/f'{p}MW'
    path=D/'results'/f'full{p}'
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],check=True,cwd=dst)
    v=loadj(dst/'validation.json')
    assert v['power_MW']==p and v['passed_to_end'] and v['complete']
    for u in v['standalone']:
        b=(path/'stock'/('%g'%u['time_s'])/'standalone.log').read_bytes().lower()
        assert u['all_identical'] and b'exceeds maxeval' not in b and b'integral is still not converged' not in b
    used={}
    with np.load(dst/'physical_fluxes.npz',allow_pickle=False) as g:
        for b in ('base','half'):
            t=g[b+'_t_s']
            s=g[b+'_spectrum_id']
            for k in names:
                tm=v['grid_comparison'][k]['time_of_max_s']
                ii=np.flatnonzero(abs(t-tm)<1.e-9)
                assert len(ii)==1
                idx=int(s[ii[0]])
                used.setdefault((b,idx,float(t[ii[0]])),[]).append(k)
            for file in sorted((path/'quadrature_retry').glob('*/audit.json')):
                a=loadj(file)
                idx=a['index']
                assert a['same_physical_input'] and a['successful_retry'] and a['maxpts']==20_000_000
                ii=np.flatnonzero(s==idx)
                if not len(ii):continue
                assert len(ii)==1
                old=loadj(file.parent/'input_before.json')
                new=loadj(file.parent/'input_retry.json')
                assert old['xpoint_base']['meta']['maxpts']==5000000.
                assert new['xpoint_base']['meta']['maxpts']==20000000.
                new['xpoint_base']['meta']['maxpts']=5000000.
                assert new==old
                with np.load(file.parent/'accepted_flux.npz') as q,np.load(path/('call%05d.npz'%idx)) as raw:
                    assert all(np.array_equal(q[k],raw[k][7:24]) for k in files)
                used.setdefault((b,idx,float(t[ii[0]])),[]).append('quadrature_retry')
        if p==19:
            for f in (path/'stock_recovery').glob('*/audit.json'):
                v2=loadj(f)
                ii=np.flatnonzero(abs(g['half_t_s']-v2['time_s'])<1.e-9)
                assert len(ii)==1 and g['half_spectrum_id'][ii[0]]==v2['source_input'] and v2['all_identical']
    rows=[]
    for (branch,i,t),reasons in used.items():
        a=stock(p,i)
        rows.append(dict(power_MW=p,branch=branch,t_s=t,spectrum_id=i,reason='+'.join(reasons),
                         maxpts=a['maxpts'],warnings=len(a['warnings']),**{'diff_'+k:a['max_abs_GB'][k] for k in files},
                         exact_flux_output=all(z==0 for z in a['max_abs_GB'].values()),
                         input_sha256=a['input_sha'],audit_sha256=sha(path/'integration_checks'/str(i)/'audit.json')))
    assert all(x['warnings']==0 for x in rows)
    print('QA',p,len(rows),'checks, exact',sum(x['exact_flux_output'] for x in rows),flush=True)
    return rows
def main():
    assert sys.argv[1:] in (['--available'],['--export'])
    partial=sys.argv[1]=='--available'
    result=[]
    for p in powers:
        lf=D/'logs'/f'qa{p}.log'
        if partial and (not lf.exists() or 'FINAL_QA_OK' not in lf.read_text()):continue
        result.extend(review(p))
    if partial:return
    assert {x['power_MW'] for x in result}==set(powers)
    root=base/'diagnostics'/'integration'
    root.mkdir(exist_ok=True,parents=True)
    with (root/'flux_checks.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)
    summary={'standalone_26_faces':63,'extra_19MW_recovery_26_faces':len(list((D/'results/full19/stock_recovery').glob('*/audit.json'))),
             'independent_17_face_recomputations':len(result),
             'peak_spectra_count':sum('keV' in q['reason'] or 'n_e_m3' in q['reason'] for q in result),
             'active_retried_spectra_count':sum('quadrature_retry' in q['reason'] for q in result),
             'all_flux_files_identical':all(q['exact_flux_output'] for q in result),
             'maximum_absolute_difference_GB':{k:max(q['diff_'+k] for q in result) for k in files},
             'integration_warnings_in_extra_recomputations':sum(q['warnings'] for q in result),
             'scope':'Additional sampling at peak norm differences, plus all accepted flagged retries. Not a claim about unlogged calls.'}
    save(root/'summary.json',summary)
    with open(root/'SHA256SUMS','w') as f:
        for name in ['flux_checks.csv','summary.json','../../SHA256SUMS','../../../src/check_integrations.py']:
            f.write(sha(root/name)+'  '+name+'\n')
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],check=True,cwd=root)
    print('EXTRA_CHECKS_COMPLETE',summary)
if __name__=='__main__':main()
