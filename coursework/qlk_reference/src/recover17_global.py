"""Only restart the specific ongoing experiment if local bisection repeatedly failed to remove the inherited discrepancy."""
from export_checked import D,read,sha
from pathlib import Path
import os,sys,json,subprocess,signal,select,time,shutil,fcntl
assert not sys.flags.optimize and len(sys.argv)==3 and sys.argv[2]in ('inspect','resume')
r=D/'results/full17'
ec_lock=D/'config/performance/relief_proposal17.json'
s=D/'src'
l=D/'logs'
pid=268585
manager=268579
start=66
last=int(sys.argv[1])/10000 if len(sys.argv)==3 else 71.4375
assert 71.4375<=last<73 and last*16==int(last*16)
def load(p):return json.loads(p.read_text())
def proc(i):return Path('/proc')/str(i)
def dead(fd,msec=0):
    poll=select.poll()
    poll.register(fd,select.POLLIN)
    return bool(poll.poll(msec))
def identify():
    for i,program,log,argv in [(manager,'single_relief17','sweep17',['17']),(pid,'advance_relief17','full17',[])]:
        assert (proc(i)/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')[1:]==['-u',str(s/(program+'.py')),*argv]
        assert (proc(i)/'fd/1').resolve()==l/(log+'.log')
    assert int((proc(pid)/'stat').read_text().split()[3])==manager
    assert b'CASE=full17' in (proc(pid)/'environ').read_bytes().split(b'\0')
    assert float(read(r/'resume.pkl')['t'])==last
    assert max(float(z.stem[6:]) for z in r.glob('check_*.json'))==last
    assert all(load(r/f'check_{v:g}.json')['passed']for v in (start,last))
    assert sha(ec_lock)=='d91d453c489265339254b44e3d5d84ead59d7241368b24393d3e9946fec24d1e'
    for name,digest in load(ec_lock)['compiled'].items():assert sha(s/name)==digest
    assert max(load(r/'check_66.json')['endpoint'])<.00085
    assert max(load(r/f'check_{last:g}.json')['endpoint'])>.0095 and int(load(r/f'check_{last:g}.json')['trial'].split('_')[-1])>=14001
    assert not (D/'config/performance/use_peer_for_17.json').exists()
    for n in ('single_relief17','advance_relief17','rollback'):
        z=s/(n+'.py')
        compile(z.read_text(),str(z),'exec')
    trials=[load(f)for f in sorted(r.glob(f'audit_trial_{(last+.0625):g}_*.json'))]
    recent=[v for v in trials if int(v['trial'].split('_')[-1]) >=14222]
    assert all(v['t0']==last and v['passed']==False and max(v['maxdiff'])>=.01 for v in recent)
    print('REPEATED_TIME_ERROR',len(trials),len(recent),max(load(r/'check_66.json')['endpoint'])*100,flush=True)
    return len(recent)>=2 and min(v['dt']for v in recent)<.0009 and all(max(z['maxdiff'])>=.01 for z in recent)
with (l/'backtrack17_6600.lock').open('a')as f:
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    fd=os.pidfd_open(pid)
    boss=os.pidfd_open(manager)
    ready=identify()
    print('REPLAY_SAFE',ready,flush=True)
    if sys.argv[2]=='inspect':sys.exit(0)
    assert ready and not dead(fd) and not dead(boss)
    backup=r/'window_change'/f'reconsider6600_{time.time_ns()}'
    backup.mkdir(parents=True,exist_ok=False)
    files=[r/'resume.pkl',*r.glob(f'audit_trial_{(last+.0625):g}_*.json')]
    for z in r.glob('check_*.json'):
        if start<=float(z.stem[6:])<=last:files.extend([z,r/f'interval_{z.stem[6:]}.pkl'])
    for z in files:
        shutil.copy2(z,backup/z.name)
        assert sha(z)==sha(backup/z.name)
    spec=D/'deliverables/diagnostics/local_grid_17'
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=spec,check=True)
    for z in spec.iterdir():
        if z.is_file():
            dst=backup/('previous_local_grid_'+z.name)
            shutil.copy2(z,dst)
            assert sha(dst)==sha(z)
    (backup/'decision.json').write_text(json.dumps(dict(start=start,previous=last,reason='The local and 70.25 s retries both encountered the global time-accuracy barrier, even with a sub-millisecond proposal. Start from 66 s with max inherited discrepancy below 0.085%, a 1/128 s proposal cap until 73.5 s and paired full and half time grids. No change to the acceptance threshold.',program=sha(Path(__file__))),indent=2))
    (backup/'SHA256SUMS').write_text(''.join(sha(z)+'  '+z.name+'\n'for z in sorted(backup.iterdir())))
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=backup,check=True)
    assert identify() and not dead(fd)and not dead(boss)
    signal.pidfd_send_signal(boss,signal.SIGTERM)
    assert dead(boss,15000)
    if not dead(fd):signal.pidfd_send_signal(fd,signal.SIGTERM)
    assert dead(fd,30000)
    for _ in range(45):
        if subprocess.run(['pgrep','-x','qlk_yield|qlk_repeat|QuaLiKiz'],capture_output=True).returncode==1:break
        time.sleep(1)
    else:raise RuntimeError('Earlier MPI not finished')
    assert sha(r/'resume.pkl')==sha(backup/'resume.pkl')
    subprocess.run([sys.executable,'-u',str(s/'rollback.py'),'full17','66',f'{last:g}'],check=True)
    assert read(r/'resume.pkl')['t']==66
    spec.rename(backup/'previous_grid_evidence')
    os.environ.update(REDO_MW='17',REDO_WINDOW='66,0.0078125,73.5')
    with (l/'sweep17.log').open('ab') as out:
        child=subprocess.Popen([sys.executable,'-u',str(s/'single_relief17.py'),'17'],stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    print('NEW_PAIRED_ATTEMPT',child.pid,flush=True)
