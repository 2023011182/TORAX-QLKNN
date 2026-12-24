"""Reversible CPU placement test for one live TORAX compute process only.
Never changes the CPU quota, equations, solver settings or binary.
"""
from pathlib import Path
import os,time,sys,json
d=Path(os.environ['D'])
dir=Path(__file__).parent
def loadtime():
    a=[list(map(int,ln.split()[1:9])) for ln in Path('/proc/stat').read_text().splitlines() if ln.startswith('cpu')][1:]
    return [sum(q)-q[3]-q[4] for q in a]
def workers(pid):
    proc=Path('/proc')/str(pid)
    assert (str(d/'src/advance_retry.py').encode() in (proc/'cmdline').read_bytes().split(b'\0'))
    def children(p):return set(int(n) for f in p.glob('task/*/children') for n in f.read_text().split())
    mp=[Path('/proc')/str(n) for n in children(proc) if (Path('/proc')/str(n)/'comm').read_text().strip()=='mpirun']
    assert len(mp)==1
    pp={n:(Path('/proc')/str(n)) for n in children(mp[0])}
    assert len(pp)==14 and all((u/'exe').resolve()==(d/'src/qlk_repeat').resolve() for u in pp.values())
    grp=sorted(pp)
    members=[]
    for n in grp:
        leader=pp[n]
        members.append(n)
        for p in (leader/'task').iterdir():
            if int(p.name)!=n and (p/'comm').read_text().strip()=='qlk_repeat':
                u=(p/'stat').read_text().split()
                if int(u[13])+int(u[14])>300 and int(u[2] in ['R','S','D']):members.append(int(p.name))
    assert len(members)==15,members
    return members
pid=int(sys.argv[1])
threads=workers(pid)
path=dir/('binding_%d.json'%threads[0])
if sys.argv[2]=='restore':
    obj=json.loads(path.read_text())
    assert threads==obj['tids'] and obj['pid']==pid
    for n,old in zip(threads,obj['allowed']):os.sched_setaffinity(n,set(old))
    print('Restored for',pid)
elif sys.argv[2]=='set':
    a=loadtime()
    time.sleep(4)
    b=loadtime()
    assert len(a)==len(b)==128
    busy=[round((y-x)/4,1) for x,y in zip(a,b)]
    old=[sorted(os.sched_getaffinity(n)) for n in threads]
    allowed=set.intersection(*map(set,old))
    assert len(allowed)==128
    costs=[(busy[i]+busy[i+64],min(busy[i],busy[i+64]),i if busy[i]<=busy[i+64] else i+64) for i in range(64)]
    targets=[z[-1] for z in sorted(costs)[:len(threads)]]
    assert set(targets)<=allowed and len(set(q%64 for q in targets))==15
    assert threads==workers(pid)
    p=next(k.split(b'=')[1].decode() for k in Path(f'/proc/{pid}/environ').read_bytes().split(b'\0') if k.startswith(b'CASE='))
    latest=max(int(f.stem[4:]) for f in (d/'results'/p).glob('call*.npz'))
    info=dict(pid=pid,case=p,tids=threads,allowed=old,busy=busy,targets=targets,last=latest,utc=time.time())
    with path.open('x') as f:json.dump(info,f)
    try:
        for n,c in zip(threads,targets):os.sched_setaffinity(n,{c})
    except Exception:
        for n,o in zip(threads,old):os.sched_setaffinity(n,set(o))
        raise
    print('Bound active threads only',threads,'to',targets,'for',p,'after call',latest)
else:raise ValueError(sys.argv)
