"""A further temporal refinement at 69--71 s exposed a Te response over one percent. Recompute.
Only the verified foreground owner of the same 17 MW experiment may be stopped."""
from export_checked import D,read,sha,save
from pathlib import Path
import os,sys,json,subprocess,signal,select,time,shutil,fcntl,numpy as np
assert not sys.flags.optimize
r=D/'results/full17'
s=D/'src'
l=D/'logs'
pid=77769
manager=77763
start=69
def load(p):return json.loads(p.read_text())
def proc(i):return Path('/proc')/str(i)
def ready(fd,msec):
    poll=select.poll()
    poll.register(fd,select.POLLIN)
    return bool(poll.poll(msec))
def inspect():
    assert (proc(pid)/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')[1:]==['-u',str(s/'advance_fresh17.py')]
    assert int((proc(pid)/'stat').read_text().split()[3])==manager
    assert (proc(pid)/'fd/1').resolve()==l/'full17.log'
    assert b'CASE=full17' in (proc(pid)/'environ').read_bytes().split(b'\0')
    assert (proc(manager)/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')[1:]==['-u',str(s/'single_fresh17.py'),'17']
    assert (proc(manager)/'fd/1').resolve()==l/'sweep17.log'
    last=float(read(r/'resume.pkl')['t'])
    data=load(r/'check_69.json')
    assert data['passed'] and max(data['endpoint'])<.005
    assert last>=72 and last<=74
    assert max(float(x.stem[6:])for x in r.glob('check_*.json'))==last
    check=load(r/f'check_{last:g}.json')
    assert check['passed']
    folder=D/'results/independent_replay/cloud_evidence_4'
    proof=load(folder/'results/sensitivity_third1701/third_grid.json')
    assert sha(folder/'SHA256SUMS')=='3062b2bbb680325d4a84b2008367f9810022577a82245a5cd542fe61c9ba52d6'
    assert proof['initial_state_sha']==sha(r/'interval_69.pkl')
    assert proof['start']==69 and proof['end']==71 and proof['max_pct'][1]>1.38
    assert all(sha(r/f'interval_{t}.pkl')==sha(D/f'results/independent_replay/thirdgrid17/interval_{t}.pkl')for t in [69,70,71])
    assert 'FRESH_VALIDATED 2' in (l/'fresh17test2.log').read_text()
    assert all(float(v[-1][0].t)==start for v in read(r/'interval_69.pkl').values())
    assert not (D/'config/performance/use_peer_for_17.json').exists()
    for n in ('single_fresh17','advance_fresh17','power_sweep_fresh17','fresh17','rollback'):
        z=s/(n+'.py')
        compile(z.read_text(),str(z),'exec')
    return last
assert sys.argv[1:]in (['inspect'],['resume'])
with (l/'move17_refine69.lock').open('a')as locker:
    fcntl.flock(locker,fcntl.LOCK_EX|fcntl.LOCK_NB)
    fd=os.pidfd_open(pid)
    waiter=os.pidfd_open(manager)
    last=inspect()
    print('VERIFIED_SENSITIVITY_69_71',last,start,flush=True)
    if sys.argv[1]=='inspect':sys.exit(0)
    backup=r/'window_change'/f'rerun69_after_{last:g}_{time.time_ns()}'
    backup.mkdir(exist_ok=False,parents=True)
    for name in ['resume.pkl','interval_69.pkl','check_69.json',f'check_{last:g}.json','check_70.json','check_71.json']:
        target=backup/Path(name).name
        shutil.copy2(r/name,target)
        assert sha(target)==sha(r/name)
    save(backup/'decision.json',dict(at=last,from_t=start,source=sha(Path(__file__)),reason='The third-grid electron temperature profile comparison exceeded 1 percent. Archived evidence in cloud_evidence_4. Both time grids are restarted from 69 seconds with a smaller step.'))
    assert inspect()==last and not ready(fd,0) and not ready(waiter,0)
    signal.pidfd_send_signal(fd,signal.SIGTERM)
    assert ready(fd,25000) and ready(waiter,50000)
    for _ in range(45):
        if subprocess.run(['pgrep','-x','qlk_yield|qlk_repeat|QuaLiKiz'],capture_output=True).returncode==1:break
        time.sleep(1)
    else:raise RuntimeError('Waiting for preceding MPI to exit')
    assert sha(backup/'resume.pkl')==sha(r/'resume.pkl')
    subprocess.run([sys.executable,'-u',str(s/'rollback.py'),'full17',str(start),f'{last:g}'],check=True)
    assert read(r/'resume.pkl')['t']==start
    os.environ.update(REDO_MW='17',REDO_WINDOW='69,0.015625,71.5')
    print('FRESH_REPLAY_FROM_BOTH_HISTORIES',start,flush=True)
    with (l/'sweep17.log').open('ab') as out:
        child=subprocess.Popen([sys.executable,'-u',str(s/'single_fresh17.py'),'17'],stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    print('RUN',child.pid,flush=True)
