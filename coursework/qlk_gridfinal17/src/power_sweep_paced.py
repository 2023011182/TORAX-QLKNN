"""One finite, sequential parameter sweep on the already allocated 14 CPUs.

Only the last four fixed heating powers are included. The high-fidelity models,
initial state, independent h and h/2 histories and acceptance test are identical
to the first three powers. Separation by process also isolates JAX and MPI.
"""
from pathlib import Path
from export_checked import D,sha,save
import json,sys,os,subprocess,time,re,math,fcntl
# Distinct, user-provided cloud instances. The two stores are not shared.
site=sys.argv[1] if len(sys.argv)==2 else ''
assert site in ('--compute-sd','--compute-zw')
powers=(23,21) if site=='--compute-sd' else (19,17)
assert set(powers).isdisjoint({19,17} if site=='--compute-sd' else {23,21})
src=D/'src'
logs=D/'logs'
res=D/'results'
dest=D/'deliverables'
def readj(path):return json.loads(path.read_text())
def entry(p,label,**fields):
    data=dict(time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),MW=p,label=label,**fields)
    print(json.dumps(data,allow_nan=False),flush=True)
def verified(p):
    d=dest/f'{p}MW'
    q=logs/f'qa{p}.log'
    if not (q.exists() and q.read_text().strip().endswith('FINAL_QA_OK full%d'%p)):return False
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],check=True,cwd=d)
    v=readj(d/'validation.json')
    assert v['complete'] and v['passed_to_end'] and v['power_MW']==p and v['end_s']==80.
    assert len(v['standalone'])==9 and all(a['all_identical'] for a in v['standalone'])
    return True
def refine(previous,attempt,prior_count):
    # Recover inherited errors earlier in time. Small starting errors generally
    # call for smaller steps only within the failed interval.
    t0=previous['t']
    assert previous['passed'] and not attempt['passed'] and attempt['t0']==t0
    h=attempt['dt']
    peak=attempt['maxdiff']
    k=max(range(3),key=lambda i:peak[i])
    inherited=previous['endpoint'][k]
    failed_early=attempt['checked_through_s']-t0 < 3.1*h
    assert 0.<h and peak[k]>=.01 and max(previous['maxdiff'])<.01
    if prior_count>=2 or t0<=2.:raise RuntimeError('Inspect time refinement manually')
    if inherited>.0065 or failed_early or h<=.0025 or prior_count:
        start=previous['t0']
        dt=previous['dt']*(.45 if not prior_count else .3)
        if start<2.:raise RuntimeError('Manual startup review')
    else:
        start=t0
        dt=.55*h
    if not (0.00075<=dt<=.2):raise RuntimeError('Inspect small time increments manually')
    return dict(t=start,from_s=t0,h=dt,until=attempt['t'],criterion=['Ti','Te','ne'][k],
                rejected_h=h,rejected_peak=peak[k],start_error=inherited)
def run_case(p):
    assert p in powers
    root=res/f'full{p}'
    file=logs/f'full{p}.log'
    env=os.environ.copy()
    for name in ('FIRST_T','FIRST_DT','HOLD_UNTIL','CAP_DT','SCHEDULE','SCALE','TAPER','CHI','DE','DRIVER','MAXR'):
        env.pop(name,None)
    env.update(CASE='full%d'%p,MW=str(p),CORES='14',STOP='80',RUNS='1',TRIALS='4')
    if str(p)==os.environ.get('REDO_MW','none'):
        st,dt,bound=map(float,os.environ['REDO_WINDOW'].split(','))
        assert 2<=st<bound<=80 and .00075<=dt<=.15
        assert (root/('check_%g.json'%st)).exists()
        env.update(FIRST_T=str(st),FIRST_DT=str(dt),HOLD_UNTIL=str(bound),CAP_DT=str(dt))
        entry(p,'tighter_steps',start=st,h=dt,until=bound)
    recent=[]
    for restart in range(15):
        if root.exists():
            assert (root/'resume.pkl').exists()
            assert readj(root/'cfg.json')['sources']['generic_heat']['P_total']==p*1.e6
        entry(p,'integrating',attempt=restart+1)
        with file.open('ab') as log:
            rc=subprocess.run([sys.executable,'-u',str(src/'advance_paced.py')],
                 env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL).returncode
        last=file.read_text().strip().splitlines()[-1]
        if rc==0:
            assert last=='FINISHED 80.0'
            assert readj(root/'check_80.json')['passed']
            return
        match=re.fullmatch(r"RuntimeError: \('refinement required', ([\d.]+), ([\d.]+)\)",last)
        if not match:raise RuntimeError((p,'integration stopped',rc,last))
        t0,end=map(float,match.groups())
        attempts=sorted(root.glob('audit_trial_*.json'),key=lambda f:int(f.stem.split('_')[-1]))
        q=readj(attempts[-1])
        assert q['t0']==t0 and q['t']==end
        previous=readj(root/('check_%g.json'%t0))
        n=sum(1 for a in recent if abs(t0-a)<.51)
        spec=refine(previous,q,n)
        entry(p,'local_refinement',**spec)
        if spec['t']<t0:
            subprocess.run([sys.executable,'-u',str(src/'rollback.py'),'full%d'%p,str(spec['t']),str(t0)],check=True)
        recent.append(t0)
        env.update(FIRST_T=str(spec['t']),FIRST_DT=str(spec['h']),CAP_DT=str(spec['h']),HOLD_UNTIL=str(end))
    raise RuntimeError('Review accumulated refinement attempts')
def main():
    assert not sys.flags.optimize
    if site=='--compute-sd':
        assert readj(D/'config/performance/equivalence.json')['all_equal']
        assert not (res/'full17').exists() and not (res/'full19').exists()
    else:
        assert all(verified(p) for p in [18,20,22])
    for name in ('qlk_repeat','qlk_yield','QuaLiKiz'):
        assert subprocess.run(['pgrep','-x',name],capture_output=True).returncode==1
    assert subprocess.run(['pgrep','-f',r'[/]advance_(series|guard|retry|paced)\.py'],capture_output=True).returncode==1
    if site=='--compute-zw' or any(verified(p) for p in powers):
        subprocess.run([sys.executable,str(src/'cross_power_paced.py'),'--available'],check=True)
    files=['base.py','worker.py','sbdf.py','advance_paced.py','compare_verified.py','qlk_repeat','power_sweep_paced.py','retry_cubature.py','guard_cubature.py','advance_series.py',
           'rollback.py','finish_case.py','cross_power_paced.py','series_report.py']
    entry(0,'sweep',powers=powers,hashes={n:sha(src/n) for n in files})
    for p in powers:
        if verified(p):
            entry(p,'already_verified')
            continue
        root=res/f'full{p}'
        if not (root/'check_80.json').exists():
            run_case(p)
        entry(p,'verifying')
        with (logs/f'qa{p}.log').open('ab') as out:
            subprocess.run([sys.executable,'-u',str(src/'finish_case.py'),'full%d'%p],
                           stdout=out,stderr=subprocess.STDOUT,check=True)
        assert verified(p)
        subprocess.run([sys.executable,str(src/'cross_power_paced.py'),'--available'],check=True)
        entry(p,'complete',manifest=sha(dest/f'{p}MW'/'SHA256SUMS'))
    assert all(verified(n) for n in powers)
    entry(0,'site_verified',site=site,powers=powers)
if __name__=='__main__':
    with (logs/'power_sweep.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
