"""Only restart the specific ongoing experiment if local bisection repeatedly failed to remove the inherited discrepancy."""
from export_checked import D,read,sha
from pathlib import Path
import os,sys,json,subprocess,signal,select,time,shutil,fcntl
assert not sys.flags.optimize and sys.argv[1:] in (['inspect'],['resume'])
r=D/'results/full23'
s=D/'src'
l=D/'logs'
pid=22882
manager=18848
start=75
last=75.8125
def load(p):return json.loads(p.read_text())
def proc(i):return Path('/proc')/str(i)
def dead(fd,msec=0):
    poll=select.poll()
    poll.register(fd,select.POLLIN)
    return bool(poll.poll(msec))
def identify():
    for i,program,log,argv in [(manager,'single_plateau_sd','sweep23',['23']),(pid,'advance_plateau_sd','full23',[])]:
        assert (proc(i)/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')[1:]==['-u',str(s/(program+'.py')),*argv]
        assert (proc(i)/'fd/1').resolve()==l/(log+'.log')
    assert int((proc(pid)/'stat').read_text().split()[3])==manager
    assert b'CASE=full23' in (proc(pid)/'environ').read_bytes().split(b'\0')
    assert float(read(r/'resume.pkl')['t'])==last
    assert max(float(z.stem[6:]) for z in r.glob('check_*.json'))==last
    assert all(load(r/f'check_{v:g}.json')['passed']for v in (start,last))
    assert max(load(r/'check_75.json')['endpoint'])<.004
    assert load(r/'check_75.8125.json')['endpoint'][1]>.0095
    assert not (D/'config/performance/use_peer_for_23.json').exists()
    for n in ('single_plateau_sd','advance_plateau_sd','rollback'):
        z=s/(n+'.py')
        compile(z.read_text(),str(z),'exec')
    trials=[load(f)for f in sorted(r.glob('audit_trial_75.875_*.json'))]
    recent=[v for v in trials if int(v['trial'].split('_')[-1])>=14717]
    assert all(v['t0']==last and v['passed']==False and v['maxdiff'][1]>=.01 for v in trials)
    print('REPEATED_TE_ERROR',len(trials),len(recent),max(load(r/'check_75.json')['endpoint'])*100,flush=True)
    return len(trials)>=6 and len(recent)>=2
with (l/'backtrack23_75.lock').open('a')as f:
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    fd=os.pidfd_open(pid)
    boss=os.pidfd_open(manager)
    ready=identify()
    print('REPLAY_SAFE',ready,flush=True)
    if sys.argv[1]=='inspect':sys.exit(0)
    assert ready and not dead(fd) and not dead(boss)
    backup=r/'window_change'/f'reconsider75_{time.time_ns()}'
    backup.mkdir(parents=True,exist_ok=False)
    files=[r/'resume.pkl',*r.glob('audit_trial_75.875_*.json')]
    for z in r.glob('check_*.json'):
        if start<=float(z.stem[6:])<=last:files.extend([z,r/f'interval_{z.stem[6:]}.pkl'])
    for z in files:
        shutil.copy2(z,backup/z.name)
        assert sha(z)==sha(backup/z.name)
    (backup/'decision.json').write_text(json.dumps(dict(start=start,previous=last,reason='Repeated 1 percent Te excess near 75.84 s on both sets of local retries. Keep the threshold. Recompute both resolutions from the more accurate paired history at 75 s.',program=sha(Path(__file__))),indent=2))
    (backup/'SHA256SUMS').write_text(''.join(sha(z)+'  '+z.name+'\n'for z in sorted(backup.iterdir())))
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=backup,check=True)
    assert identify() and not dead(fd)and not dead(boss)
    children=[int(i)for i in (proc(pid)/'task'/str(pid)/'children').read_text().split()if (proc(int(i))/'comm').read_text().strip()=='mpirun']
    assert len(children)==1
    mpi=os.pidfd_open(children[0])
    assert int((proc(children[0])/'stat').read_text().split()[3])==pid
    signal.pidfd_send_signal(boss,signal.SIGTERM)
    assert dead(boss,15000)
    if not dead(fd):signal.pidfd_send_signal(fd,signal.SIGTERM)
    assert dead(fd,30000)
    if not dead(mpi,6000):signal.pidfd_send_signal(mpi,signal.SIGTERM)
    assert dead(mpi,30000)
    for _ in range(45):
        if subprocess.run(['pgrep','-x','qlk_yield|qlk_repeat|QuaLiKiz'],capture_output=True).returncode==1:break
        time.sleep(1)
    else:raise RuntimeError('Earlier MPI not finished')
    assert sha(r/'resume.pkl')==sha(backup/'resume.pkl')
    subprocess.run([sys.executable,'-u',str(s/'rollback.py'),'full23','75','75.8125'],check=True)
    assert read(r/'resume.pkl')['t']==75
    os.environ.update(REDO_MW='23',REDO_WINDOW='75,0.005,76.5')
    with (l/'sweep23.log').open('ab') as out:
        child=subprocess.Popen([sys.executable,'-u',str(s/'single_plateau_sd.py'),'23'],stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    print('NEW_PAIRED_ATTEMPT',child.pid,flush=True)
