"""Partition independent radial inputs only. No spatial or temporal reconstruction.
For every accepted call, all 17 faces and all 16 wavenumbers are evaluated.
"""
from worker import *
from export_checked import sha
import sys,json,hashlib,copy,fcntl
from pathlib import Path
cfg=D/'config/performance'
template=D/'config/probe0/parameters.json'
exe=cfg/'qlk_yield'
def meta():
    return {k:sha(p) for k,p in [('spectrum_driver',exe),('qlk',QLK),('library',QLK.parent/'lib/libQLK-gcc-release-default-mpi.a'),('parameters',template),('script',Path(__file__))]}
def encoded(x):
    return json.dumps(x,allow_nan=False,sort_keys=True,separators=(',',':'),default=lambda v:np.asarray(v).tolist()).encode('ascii')
def sig(x):return hashlib.sha256(encoded(x)).hexdigest()
def build(a,j):
    q=QuaLiKizPlan.from_json(str(template))
    assert set(q['scan_dict'])==set(a)
    for k in q['scan_dict']:
        v=np.asarray(a[k],dtype=float)
        assert v.shape==(j,) and np.isfinite(v).all()
        q['scan_dict'][k]=v.copy()
    q['xpoint_base']['meta'].update(simple_mpi_only=False,maxruns=1,verbose=False)
    return q
def split(q,n):
    assert n in [2,3]
    b=copy.deepcopy(q)
    b['xpoint_base']['meta'].update(simple_mpi_only=False,maxruns=1,verbose=False)
    a=b['scan_dict']
    ref=build(a,17)
    assert sig(ref)==sig(b)
    assert np.allclose(a['rho'],np.arange(7,24)/25,rtol=0,atol=1.e-10)
    return [{k:np.asarray(v)[i::n] for k,v in a.items()} for i in range(n)]
def evaluate(w,plan):
    z=w.evaluate(plan,maxruns=1)
    assert w.mode==1
    flags=[t for t in ['exceeds maxeval','integral is still not converged','hcubature ifail_cub','error stop','error','warning!','maxm'] if t.encode() in w.output.lower()]
    return z,flags
def merge(parts):
    o={}
    n=len(parts)
    assert n in (2,3)
    assert all(set(a)==set(files) for a in parts)
    for k in files:
        v=np.full((17,*np.asarray(parts[0][k]).shape[1:]),np.nan)
        for i,r in enumerate(parts):
            u=np.asarray(r[k],dtype=float)
            assert u.shape==v[i::n].shape
            v[i::n]=u
        assert np.isfinite(v).all()
        o[k]=v
    return o
def emit(x):
    sys.stdout.buffer.write(encoded(x)+b'\n')
    sys.stdout.flush()
def compute():
    assert len(sys.argv)==5 and sys.argv[1] in ('--test-inputs','--support-17')
    n,rank,site=map(int,sys.argv[2:])
    assert n in (2,3) and 1<=rank<n and site in (21,23)
    if sys.argv[1]=='--support-17':
        assert (D/'logs'/f'qa{site}.log').read_text().strip().endswith(f'FINAL_QA_OK full{site}')
        assert subprocess.run(['pgrep','-x','qlk_repeat|qlk_yield|QuaLiKiz'],capture_output=True).returncode==1
    os.environ['DRIVER']=str(exe)
    w=Worker(14)
    try:
        emit(dict(ready=meta()))
        prev=-1
        while True:
            raw=sys.stdin.buffer.readline(20000)
            if not raw:break
            r=json.loads(raw)
            assert r['i']>prev and r['sig']==sig(r['scan'])
            q=build(r['scan'],len(range(rank,17,n)))
            assert np.allclose(q['scan_dict']['rho'],np.arange(7+rank,24,n)/25,atol=1.e-10,rtol=0.)
            t,flags=evaluate(w,q)
            emit(dict(i=r['i'],sig=r['sig'],flux=t,quality=flags,elapsed=w.elapsed,hash=sig(t)))
            prev=r['i']
    finally:w.close()
if __name__=='__main__':
    with open(D/'logs'/f'helper17_{int(sys.argv[-1])}.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        compute()
