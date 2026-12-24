"""Finish primary 19 and 17 MW as two sequential, independently checked cases."""
from pathlib import Path
import fcntl,os,sys,time,subprocess,json
D=Path(__file__).resolve().parents[1]
assert not sys.flags.optimize and len(sys.argv)==4
start,h,until=map(float,sys.argv[1:])
assert .00075<=h<=.15 and 2<=start<until<=80
with (D/'logs/batch_19_then_17.lock').open('a') as seq:
    fcntl.flock(seq,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for power in (19,17):
        env=os.environ.copy()
        env.pop('REDO_MW',None)
        env.pop('REDO_WINDOW',None)
        if power==19:
            ck=json.loads((D/f'results/full19/check_{start:g}.json').read_text())
            assert ck['t']==start and ck['passed']
            assert start==max(float(f.stem[6:]) for f in (D/'results/full19').glob('check_*.json'))
            env.update(REDO_MW='19',REDO_WINDOW=f'{start},{h},{until}')
            runner=D/'src/single_case.py'
        else:
            assert not (D/'results/full17').exists()
            runner=D/'src/single17.py'
        log=D/'logs'/f'sweep{power}.log'
        print('RUN',power,time.time(),flush=True)
        with log.open('ab') as fp:
            subprocess.run([sys.executable,'-u',str(runner),str(power)],env=env,stdout=fp,stderr=subprocess.STDOUT,check=True)
        assert json.loads(log.read_text().strip().splitlines()[-1])['label']=='single_verified'
        assert (D/'logs'/f'qa{power}.log').read_text().strip().endswith('FINAL_QA_OK full%d'%power)
        print('VERIFIED',power,time.time(),flush=True)
