"""Read-only progress and convergence checks for the seven-power calculation."""
from pathlib import Path
import json,sys,re,time
D=Path(__file__).resolve().parents[1]
powers=(20,18,22,19,17,21,23)
def summary(p):
    r=D/'results'/('full%d'%p)
    log=D/'logs'/('full%d.log'%p)
    qa=D/'logs'/('qa%d.log'%p)
    blocks=sorted((json.loads(b.read_text()) for b in r.glob('check_*.json')),key=lambda a:a['t'])
    state=blocks[-1]['t'] if blocks else 0.
    assert all(b['passed'] and max(b['maxdiff'])<.01 and b['base']*2==b['half'] for b in blocks)
    assert all(a['t']==b['t0'] for a,b in zip(blocks,blocks[1:]))
    errs=[max((b['maxdiff'][i] for b in blocks),default=0.)*100 for i in range(3)]
    line=''
    path=qa if qa.exists() and state==80. else log
    if path.exists():
        buf=tail(path)
        line=buf[-1] if buf else ''
    ok=qa.exists() and 'FINAL_QA_OK' in line
    if ok:assert (D/'deliverables'/('%dMW'%p)/'SHA256SUMS').is_file() and state==80.
    if state or line:
        print(p,'MW','OK' if ok else 'progress',state,'accepted intervals',len(blocks),'max %',*[round(x,5) for x in errs])
        if not ok:
            print(line[:160])
            if state:print('h=%g, last max%%'%(blocks[-1]['dt']),*[round(x*100,5) for x in blocks[-1]['maxdiff']])
    else:print(p,'pending')
def tail(path):
    with path.open('rb') as f:
        f.seek(max(0,path.stat().st_size-4096))
        return f.read().decode(errors='replace').strip().splitlines()
def monitor(p,t,seconds,stop_reject=False):
    assert p in powers and 0<=t<=80 and 0<seconds<=5400
    end=time.monotonic()+seconds
    log=D/'logs'/('full%d.log'%p)
    root=D/'results'/('full%d'%p)
    prev=max((float(a.stem[6:]) for a in root.glob('check_*.json')),default=0.)
    rejected=[]
    with log.open() as f:
        f.seek(0,2)
        lines=tail(log)
        latest=lines[-1] if lines else ''
        while time.monotonic()<end:
            for line in f:
                latest=line.strip()
                if line.startswith('AUDIT') and "'passed': False" in line:
                    rejected.append(line.split("'trial': ")[-1][:25])
                if line.startswith('AUDIT') and "'passed': True" in line:
                    prev=float(re.search("'t': ([^,]+)",line)[1])
            if stop_reject and rejected:break
            if prev>=t-1e-10 or re.search('Traceback|Error:|FAILED|FINISHED|ERROR STOP|Killed|refinement required',latest):break
            if time.time()-log.stat().st_mtime>80:
                writers=0
                for fd in Path('/proc').glob('[0-9]*/fd/1'):
                    try:
                        if fd.resolve()==log:
                            writers+=1
                    except (PermissionError,FileNotFoundError,ProcessLookupError):
                        pass
                if not writers:
                    print('No live solver writing this log. Inspect process and checkpoint')
                    break
            if time.time()-log.stat().st_mtime>440:
                print('No recent input, recheck process')
                break
            time.sleep(5)
    if rejected:print('rejected',len(rejected),rejected[-3:])
    time.sleep(1)
    summary(p)
if __name__=='__main__':
    if len(sys.argv)==1:
        for p in powers:summary(p)
    else:monitor(int(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]),len(sys.argv)>4)
    print('STATUS_READ_DONE',flush=True)
