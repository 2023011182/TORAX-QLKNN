"""Quarantine every interval downstream of the discordant 10324 and resume before it.
Only the verified foreground owner of the same 17 MW experiment may be stopped."""
from export_checked import D,read,sha,save
from pathlib import Path
import os,sys,json,subprocess,signal,select,time,shutil,fcntl,numpy as np
assert not sys.flags.optimize
r=D/'results/full17'
s=D/'src'
l=D/'logs'
pid=71818
manager=71812
start=63.875
def load(p):return json.loads(p.read_text())
def proc(i):return Path('/proc')/str(i)
def ready(fd,msec):
    poll=select.poll()
    poll.register(fd,select.POLLIN)
    return bool(poll.poll(msec))
def inspect():
    assert (proc(pid)/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')[1:]==['-u',str(s/'advance_plateau17.py')]
    assert int((proc(pid)/'stat').read_text().split()[3])==manager
    assert (proc(pid)/'fd/1').resolve()==l/'full17.log'
    assert b'CASE=full17' in (proc(pid)/'environ').read_bytes().split(b'\0')
    assert (proc(manager)/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')[1:]==['-u',str(s/'single_plateau17.py'),'17']
    assert (proc(manager)/'fd/1').resolve()==l/'sweep17.log'
    last=float(read(r/'resume.pkl')['t'])
    data=load(r/'check_63.875.json')
    assert data['passed'] and max(data['endpoint'])<.004
    assert last>=64 and last<66
    assert max(float(x.stem[6:])for x in r.glob('check_*.json'))==last
    check=load(r/f'check_{last:g}.json')
    assert check['passed']
    proof=load(r/'independent_sensitivity/10324/proof.json')
    assert all(max(x['same_as_check'])==0 and max(x['same_as_trajectory'])>1. for x in proof['runs'])
    assert 'FRESH_VALIDATED 2' in (l/'fresh17test2.log').read_text()
    assert all(float(v[-1][0].t)==start for v in read(r/'interval_63.875.pkl').values())
    assert not (D/'config/performance/use_peer_for_17.json').exists()
    for n in ('single_fresh17','advance_fresh17','power_sweep_fresh17','fresh17','rollback'):
        z=s/(n+'.py')
        compile(z.read_text(),str(z),'exec')
    return last
assert sys.argv[1:]in (['inspect'],['resume'])
with (l/'move17_cli.lock').open('a')as locker:
    fcntl.flock(locker,fcntl.LOCK_EX|fcntl.LOCK_NB)
    fd=os.pidfd_open(pid)
    waiter=os.pidfd_open(manager)
    last=inspect()
    print('VERIFIED_DISCORDANT_RETRY',last,start,flush=True)
    if sys.argv[1]=='inspect':sys.exit(0)
    backup=r/'window_change'/f'stock_after_{last:g}_{time.time_ns()}'
    backup.mkdir(exist_ok=False,parents=True)
    for name in ['resume.pkl','interval_63.875.pkl','check_63.875.json',f'check_{last:g}.json','independent_sensitivity/10324/proof.json']:
        target=backup/Path(name).name
        shutil.copy2(r/name,target)
        assert sha(target)==sha(r/name)
    save(backup/'decision.json',dict(at=last,from_t=start,source=sha(Path(__file__)),reason='Review of call 10324: three independent CLI evaluations agree against the previous in-process solution. Restore both histories and enforce a fresh CLI from the preceding unaffected checkpoint.'))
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
    os.environ.update(REDO_MW='17',REDO_WINDOW='63.875,0.015625,64.25')
    print('FRESH_REPLAY_FROM_BOTH_HISTORIES',start,flush=True)
    with (l/'sweep17.log').open('ab') as out:
        child=subprocess.Popen([sys.executable,'-u',str(s/'single_fresh17.py'),'17'],stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    print('RUN',child.pid,flush=True)
