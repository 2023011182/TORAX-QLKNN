"""Continue from already solved and verified pairs using shorter checks. Archive both complete original histories and the live prefix first."""
from validate_completed_pairs import *
import signal,subprocess,fcntl
assert action=='checkpoint'
def continue_work():
    with (logs/f'change_window_{mw}.lock').open('a') as exclusive:
        fcntl.flock(exclusive,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fd=os.pidfd_open(pid)
        parentfd=os.pidfd_open(manager)
        checkprocess()
        buf,rec,pairs,rst=verify()
        checkprocess()
        assert not ended(fd) and not ended(parentfd)
        assert rec['passed'] and max(rec['maxdiff'])<.01
        t=rec['t']
        store=stage(buf,rec,pairs,rst)
        checkprocess()
        # Guard the individual process and checkpoint. Only this managed job can be replaced.
        live=read(active)
        assert live['base'][-1][3]['trial']==tag
        assert len(live['base'])-rec['base']<=10
        atomic_pickle(store/'last_snapshot.pkl',live)
        assert sha(prior)==sha(store/'previous_resume.pkl')
        print('BACKED_UP',store,flush=True)
        checkprocess()
        signal.pidfd_send_signal(fd,signal.SIGTERM)
        assert ended(fd,20000) and ended(parentfd,30000)
        assert sha(prior)==sha(store/'previous_resume.pkl')
        for _ in range(45):
            if subprocess.run(['pgrep','-x','qlk_yield|qlk_repeat|QuaLiKiz'],capture_output=True).returncode==1:break
            time.sleep(1)
        else:raise RuntimeError('Previous MPI group still active')
        for name,dst in [('accepted.pkl',root/f'interval_{t:g}.pkl'),('accepted.json',root/f'audit_trial_{tag}.json'),('accepted.json',root/f'check_{t:g}.json'),('resume.pkl',prior)]:
            assert dst==prior or not dst.exists()
            pending=dst.with_suffix(dst.suffix+'.staged')
            shutil.copy2(store/name,pending)
            assert sha(pending)==sha(store/name)
            pending.replace(dst)
        with log.open('a') as f:
            print('SHORTENED_BATCH_SAME_SOLVED_TIMES',tag,'from',t0,'through',repr(t),'retained',rec['base'],'paired steps',file=f)
        with parent.open('a') as f:
            print(json.dumps(dict(MW=mw,label='checkpoint_retained_and_batch_shortened',t=t,sha256=rec['source_sha256'])),file=f)
        assert read(prior)['t']==t
        print('INDEPENDENT_HISTORIES_READY',mw,t,flush=True)
        env=os.environ.copy()
        for k in ('REDO_MW','REDO_WINDOW'):env.pop(k,None)
        with parent.open('ab') as f:
            child=subprocess.Popen([sys.executable,'-u',str(src/'single_paced_sd2.py'),str(mw)],stdin=subprocess.DEVNULL,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        print('CONTINUING',mw,child.pid,flush=True)

continue_work()
