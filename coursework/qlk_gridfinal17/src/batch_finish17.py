"""Final stage of this finite compute batch. Block only on the already running primary verification process."""
from pathlib import Path
import os,sys,fcntl,select,json,time
D=Path(__file__).resolve().parents[1]
src=D/'src'
logs=D/'logs'
assert not sys.flags.optimize and __name__=='__main__'
assert len(sys.argv)==2
owner=int(sys.argv[1])
proc=Path('/proc')/str(owner)
with (logs/'batch_19_then_17.lock').open('a') as batch:
    fcntl.flock(batch,fcntl.LOCK_EX|fcntl.LOCK_NB)
    fd=os.pidfd_open(owner)
    av=(proc/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
    assert av[1:]==['-u',str(src/'adopt_one.py'),'19','45956','45967','transfer']
    assert (proc/'fd/1').resolve()==logs/'sweep19.log'
    assert not (D/'results/full17').exists()
    print('NEXT 17 MW after full19 and validation',owner,time.time(),flush=True)
    poll=select.poll()
    poll.register(fd,select.POLLIN)
    assert poll.poll(None)
    os.close(fd)
    msg=json.loads((logs/'sweep19.log').read_text().strip().splitlines()[-1])
    assert msg['MW']==19 and msg['label']=='single_verified',msg
    assert (logs/'qa19.log').read_text().strip().endswith('FINAL_QA_OK full19')
    assert not (D/'results/full17').exists()
    print('PRIMARY_QA_DONE_START_17',time.time(),flush=True)
    for k in ['REDO_MW','REDO_WINDOW']:os.environ.pop(k,None)
    os.execv(sys.executable,[sys.executable,'-u',str(src/'single17.py'),'17'])
