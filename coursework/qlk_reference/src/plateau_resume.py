"""Resume a committed paired checkpoint with bounded step recovery after verification of a small-step plateau."""
import os,signal,sys,json,fcntl,time,select,subprocess,shutil
from pathlib import Path
from export_checked import D,read,sha,save
s=D/'src'
l=D/'logs'
assert len(sys.argv)==6 and not sys.flags.optimize
p,pid,owner=map(int,sys.argv[1:4])
t=float(sys.argv[4])
act=sys.argv[5]
assert p in (21,23) and act in ('check','apply') and 20<t<79
r=D/'results'/f'full{p}'
log=l/f'full{p}.log'
sweep=l/f'sweep{p}.log'
def proc(i):return Path('/proc')/str(i)
def cmd(i):return (proc(i)/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
def check(i):return json.loads((r/f'check_{i:g}.json').read_text())
def ended(fd,ms):
    poll=select.poll()
    poll.register(fd,select.POLLIN)
    return bool(poll.poll(ms))
def validate():
    assert cmd(pid)[1:]==['-u',str(s/'advance_paced_sd2.py')]
    assert int((proc(pid)/'stat').read_text().split()[3])==owner
    assert cmd(owner)[1:]==['-u',str(s/'single_paced_sd2.py'),str(p)]
    assert f'CASE=full{p}'.encode() in (proc(pid)/'environ').read_bytes().split(b'\0')
    assert (proc(pid)/'fd/1').resolve()==log and (proc(owner)/'fd/1').resolve()==sweep
    c=check(t)
    a=check(c['t0'])
    assert c['passed'] and a['passed'] and max(c['maxdiff'])<.00865
    assert max(c['endpoint'])<=.0081 and max(c['endpoint'])<=1.01*max(a['endpoint'])
    assert .0004<c['dt']<=.002 and a['dt']<=.002 and abs(a['dt']/c['dt']-1.)<.05
    old=read(r/'resume.pkl')
    assert old['t']==t==float(old['coarse'][0].t)==float(old['fine'][0].t)
    hist=read(r/f'interval_{t:g}.pkl')
    assert len(hist['base'])==c['base']==len(hist['half'])//2
    assert all(hist[v][-1][3]['qlk_end']==old[w][3]['qlk_end'] for v,w in [('base','coarse'),('half','fine')])
    line=next(q for q in reversed(log.read_text().splitlines()) if q.startswith('PLAN '))
    assert float(line.split()[1])==t and float(line.split()[-1])<=c['dt']*1.03
    assert sha(s/'advance_plateau_sd.py')=='1729d6f282e15e685a257ace50fc493725b051bd868f2c37bab2584112ecba5f'
    return c
with (l/f'resume_verified_{p}.lock').open('a') as f:
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    fd=os.pidfd_open(pid)
    of=os.pidfd_open(owner)
    c=validate()
    print('VERIFIED_PLATEAU',p,t,c['dt'],c['endpoint'],flush=True)
    if act=='check':sys.exit()
    folder=r/'window_change'/f'plateau_at_{t:g}'
    folder.mkdir(exist_ok=False,parents=True)
    for nm in ['resume.pkl',f'interval_{t:g}.pkl',f'check_{t:g}.json','active_pair.pkl']:
        shutil.copy2(r/nm,folder/nm)
        if nm!='active_pair.pkl':assert sha(folder/nm)==sha(r/nm)
    validate()
    assert not ended(fd,0) and not ended(of,0)
    signal.pidfd_send_signal(fd,signal.SIGTERM)
    assert ended(fd,20000) and ended(of,30000)
    for _ in range(45):
        if subprocess.run(['pgrep','-x','qlk_yield|qlk_repeat|QuaLiKiz'],capture_output=True).returncode==1:break
        time.sleep(1)
    else:raise RuntimeError('Waiting for previous MPI')
    assert sha(folder/'resume.pkl')==sha(r/'resume.pkl')
    with sweep.open('a') as out:
        print(json.dumps(dict(label='resume_at_verified_small_step',MW=p,t=t,same_history=True,sha256=sha(r/'resume.pkl'))),file=out)
    for k in ['REDO_MW','REDO_WINDOW']:os.environ.pop(k,None)
    with sweep.open('ab') as out:
        ch=subprocess.Popen([sys.executable,'-u',str(s/'single_plateau_sd.py'),str(p)],stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    print('RUN',p,ch.pid,flush=True)
