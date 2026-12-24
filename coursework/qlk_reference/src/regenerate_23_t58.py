"""Conserve both accepted histories on a restart preceding a sustained growth of Te differences. 23 MW only."""
from export_checked import D,read,sha,save
from pathlib import Path
import signal,os,select,fcntl,sys,json,subprocess,shutil,time
assert not sys.flags.optimize
r=D/'results/full23'
s=D/'src'
l=D/'logs'
pid=15538
manager=15536
start=56.75
last=58.375
until=59.125
h=1./128
def load(p):return json.loads(p.read_text())
def proc(i):return Path('/proc')/str(i)
def ready(fd,msec):
    poll=select.poll()
    poll.register(fd,select.POLLIN)
    return bool(poll.poll(msec))
def inspect():
    assert (proc(pid)/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')[1:]==['-u',str(s/'advance_plateau_sd.py')]
    assert int((proc(pid)/'stat').read_text().split()[3])==manager
    assert (proc(pid)/'fd/1').resolve()==l/'full23.log'
    assert b'CASE=full23' in (proc(pid)/'environ').read_bytes().split(b'\0')
    assert (proc(manager)/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')[1:]==['-u',str(s/'single_plateau_sd.py'),'23']
    assert (proc(manager)/'fd/1').resolve()==l/'sweep23.log'
    assert read(r/'resume.pkl')['t']==last
    ck=load(r/'check_58.375.json')
    assert ck['endpoint'][1]>.00965 and load(r/'check_58.25.json')['endpoint'][1]>.009
    ok=load(r/'check_56.75.json')
    assert ok['passed'] and max(ok['endpoint'])<.005 and 0<h<ok['dt']/2
    prev=read(r/'interval_56.75.pkl')
    assert all(float(prev[k][-1][0].t)==start for k in ['base','half'])
    failures=[load(f) for f in r.glob('audit_trial_58.4375_*.json') if not load(f)['passed'] and load(f)['t0']==last]
    assert len(failures)>=3 and all(q['maxdiff'][1]>=.01 for q in failures)
    assert all(q['t0']==last and q['checked_through_s']<=58.4375 for q in failures)
    assert min(q['dt'] for q in failures)<.0011 and len({q['dt'] for q in failures})>=2
    assert (l/'full23.log').read_text().strip().splitlines()[-1].startswith('PAIR 58.4375_')
    assert (s/'rollback.py').is_file()
    return failures
assert sys.argv[1:] in (['inspect'],['restart'])
with (l/'recompute_before_sensitivity_late23.lock').open('a') as lf:
    fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
    fd=os.pidfd_open(pid)
    waiter=os.pidfd_open(manager)
    f=inspect()
    print('SAME_THRESHOLD_EXCEEDED',len(f),[round(a['checked_through_s'],6) for a in f],flush=True)
    if sys.argv[1]=='inspect':sys.exit(0)
    backup=r/'window_change'/'restart_58_375'
    backup.mkdir(exist_ok=False,parents=True)
    for name in ['resume.pkl','active_pair.pkl','interval_56.75.pkl','check_56.75.json','check_58.375.json']:
        shutil.copy2(r/name,backup/name)
        assert sha(backup/name)==sha(r/name)
    save(backup/'refinement.json',dict(rejected=f,start=start,h=h,until=until,anchor='accepted step before rollouts began to diverge',script=sha(Path(__file__))))
    inspect()
    assert not ready(fd,0) and not ready(waiter,0)
    signal.pidfd_send_signal(fd,signal.SIGTERM)
    assert ready(fd,20000) and ready(waiter,30000)
    for _ in range(45):
        if subprocess.run(['pgrep','-x','qlk_yield|qlk_repeat|QuaLiKiz'],capture_output=True).returncode==1:break
        time.sleep(1)
    else:raise RuntimeError('Waiting for preceding MPI to exit')
    assert sha(backup/'resume.pkl')==sha(r/'resume.pkl')
    subprocess.run([sys.executable,'-u',str(s/'rollback.py'),'full23',str(start),str(last)],check=True)
    assert read(r/'resume.pkl')['t']==start
    os.environ.update(REDO_MW='23',REDO_WINDOW=f'{start},{h},{until}')
    print('REPLAY_FROM_BOTH_HISTORIES',start,h,until,flush=True)
    with (l/'sweep23.log').open('ab') as out:
        child=subprocess.Popen([sys.executable,'-u',str(s/'single_plateau_sd.py'),'23'],stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    print('RUN',child.pid,flush=True)
