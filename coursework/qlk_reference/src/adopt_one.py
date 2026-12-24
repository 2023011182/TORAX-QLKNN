"""Transfer a waiting multi-case queue to one dedicated power owner.
The already running simulation and all MPI workers stay untouched.
"""
import sys,os,signal,select,re,subprocess,time
from pathlib import Path
power,manager,integrator=map(int,sys.argv[1:4])
action=sys.argv[4]
assert len(sys.argv)==5 and action in ('inspect','transfer')
assert power in (19,23)
from single_case import b,check,complete,last_line,lock
def proc(i):return Path('/proc')/str(i)
def argv(i):return (proc(i)/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
def verify():
    check(power)
    driver,mode,solver,logfile=(
        ('power_sweep_paced.py','--compute-sd','advance_paced.py','power_sweep_sd.log') if power==23
        else ('power_sweep_retry.py','--compute','advance_retry.py','power_sweep.log'))
    assert argv(manager)[1:]==['-u',str(b.src/driver),mode]
    assert argv(integrator)[1:]==['-u',str(b.src/solver)]
    assert (proc(manager)/'fd/1').resolve()==b.logs/logfile
    assert (proc(integrator)/'fd/1').resolve()==b.logs/f'full{power}.log'
    assert (proc(manager)/'wchan').read_text().strip()=='do_wait'
    assert (proc(manager)/'task'/str(manager)/'children').read_text().split()==[str(integrator)]
    assert f'CASE=full{power}'.encode() in (proc(integrator)/'environ').read_bytes().split(b'\0')
    root=b.res/f'full{power}'
    assert (root/'resume.pkl').is_file()
    ck=max(root.glob('check_*.json'),key=lambda f:float(f.stem[6:]))
    info=b.readj(ck)
    assert info['passed'] and 0<info['t']<78 and max(info['maxdiff'])<.01
    print('CHECKED_WAITING_QUEUE',manager,'active solver',integrator,'last checkpoint',info['t'],flush=True)
def wait_for(fd,deadline):
    poll=select.poll()
    poll.register(fd,select.POLLIN)
    return bool(poll.poll(deadline))
def handle():
    last=last_line(b.logs/f'full{power}.log')
    b.entry(power,'prior_child_finished',status=last[:125])
    if last!='FINISHED 80.0':
        m=re.fullmatch(r"RuntimeError: \('refinement required', ([\d.]+), ([\d.]+)\)",last)
        if not m:raise RuntimeError(last)
        t0,end=map(float,m.groups())
        r=b.res/f'full{power}'
        a=b.readj(max(r.glob('audit_trial_*.json'),key=lambda f:int(f.stem.split('_')[-1])))
        assert a['t0']==t0 and a['t']==end
        s=b.refine(b.readj(r/('check_%g.json'%t0)),a,0)
        b.entry(power,'refinement_on_transfer',**s)
        if s['t']<t0:
            subprocess.run([sys.executable,'-u',str(b.src/'rollback.py'),f'full{power}',str(s['t']),str(t0)],check=True)
        os.environ.update(REDO_MW=str(power),REDO_WINDOW=f"{s['t']},{s['h']},{end}")
    complete(power)
    b.entry(power,'single_verified')
with lock(power):
    mfd=os.pidfd_open(manager)
    cfd=os.pidfd_open(integrator)
    verify()
    if action=='transfer':
        assert not wait_for(cfd,0)
        # Only retire the old, blocked queue runner. Never signal a process group.
        signal.pidfd_send_signal(mfd,signal.SIGTERM)
        assert wait_for(mfd,8000) and not wait_for(cfd,0)
        b.entry(power,'current_worker_retained',pid=integrator,retired_queue=manager)
        assert wait_for(cfd,None)
        handle()
