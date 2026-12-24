"""Change only the future step proposal once a slow interval has been safely saved. Never modify either saved trajectory."""
import os,sys,json,signal,hashlib,time,subprocess,select,fcntl,shutil
from pathlib import Path
D=Path(os.environ['D']);S=D/'src';L=D/'logs';r=D/'results/full17'
boss=256833;worker=256839
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def obj(p):return json.loads(p.read_text())
manifest=D/'config/performance/relief_proposal17.json'
assert not sys.flags.optimize and sha(manifest)=='d91d453c489265339254b44e3d5d84ead59d7241368b24393d3e9946fec24d1e'
spec=obj(manifest)
for f,h in spec['sources'].items():assert sha(S/(f+'.py'))==h
for f,h in spec['compiled'].items():assert sha(S/f)==h
def alive(pid):
    p=Path('/proc')/str(pid)
    return p.is_dir() and not (p/'stat').read_text().split()[2]=='Z'
def own():
 for pid,name,log,args in [(boss,'single_bounded17','sweep17',['17']),(worker,'advance_bounded17','full17',[])]:
    p=Path('/proc')/str(pid)
    assert alive(pid)
    assert (p/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')[1:]==['-u',str(S/(name+'.py')),*args]
    assert (p/'fd/1').resolve()==L/(log+'.log')
 assert int(Path(f'/proc/{worker}/stat').read_text().split()[3])==boss
 assert b'CASE=full17'in Path(f'/proc/{worker}/environ').read_bytes().split(b'\0')
 assert not (D/'config/performance/use_peer_for_17.json').exists()
def timestamp():
 return max(float(f.stem[6:])for f in r.glob('check_*.json'))
def wait(fd,msec):
    poll=select.poll()
    poll.register(fd,select.POLLIN)
    return bool(poll.poll(msec))
assert len(sys.argv)==2
when=int(sys.argv[1])/10000
assert 71.3125<=when<=72.1875
own()
f=r/('check_%g.json'%when)
start=time.monotonic()
print('AWAIT_BOUNDARY',when,flush=True)
while not f.is_file():
    assert time.monotonic()-start<3300 and alive(worker) and alive(boss)
    time.sleep(2)
time.sleep(1.)
v=obj(f)
assert timestamp()==when and v['passed']and v['t']==when and max(v['maxdiff'])<.01 and v['dt']<=.00275
assert int(v['trial'].split('_')[-1])>=14001
if not (v['dt']<.001 and max(v['maxdiff'])<.0099 and max(v['endpoint'])<=.0095 and max(v['endpoint'])+.00025<max(v['maxdiff'])):
    print('STILL_ACCEPTING',when,v['dt'],max(v['endpoint']),flush=True)
    sys.exit(0)
with (L/'adjust_proposal_17.lock').open('a')as z:
 fcntl.flock(z,fcntl.LOCK_EX|fcntl.LOCK_NB)
 own()
 a=os.pidfd_open(boss);b=os.pidfd_open(worker)
 dest=r/'window_change'/('proposal_'+str(time.time_ns()))
 dest.mkdir(exist_ok=False)
 for p in (f,r/'resume.pkl',r/('interval_%g.pkl'%when),manifest):
    shutil.copy2(p,dest/p.name);assert sha(p)==sha(dest/p.name)
 assert timestamp()==when
 assert not wait(a,0) and not wait(b,0)
 own()
 signal.pidfd_send_signal(a,signal.SIGTERM)
 assert wait(a,15000)
 if not wait(b,0):signal.pidfd_send_signal(b,signal.SIGTERM)
 assert wait(b,30000)
 for _ in range(70):
    if subprocess.run(['pgrep','-x','qlk_yield|qlk_repeat|QuaLiKiz|mpirun'],capture_output=True).returncode==1:break
    time.sleep(1)
 else:raise RuntimeError('Prior MPI job has not finished.')
 assert sha(r/'resume.pkl')==sha(dest/'resume.pkl')and timestamp()==when
 from export_checked import read
 state=read(r/'resume.pkl')
 assert float(state['t'])==when and 'coarse'in state and 'fine'in state
 meta=dict(accepted_boundary=when,prior_step=v['dt'],max_pct=100*max(v['maxdiff']),resume_hash=sha(r/'resume.pkl'),
    description='No change to the solver or 1% hard checks. Controller may propose a modest step increase on flat discrepancies below an internal threshold while all steps remain compared to their independent two half steps.',manifest=sha(manifest))
 (dest/'reason.json').write_text(json.dumps(meta,indent=2))
 (dest/'SHA256SUMS').write_text(''.join(sha(u)+'  '+u.name+'\n'for u in sorted(dest.iterdir())))
 os.environ.update(REDO_MW='17',REDO_WINDOW='70.25,0.00625,73.25')
 with (L/'sweep17.log').open('ab')as fout:
    p=subprocess.Popen([sys.executable,'-u',str(S/'single_relief17.py'),'17'],stdin=subprocess.DEVNULL,stdout=fout,stderr=subprocess.STDOUT,start_new_session=True)
 print('RESUME_UNCHANGED',p.pid,when,meta['resume_hash'],flush=True)
