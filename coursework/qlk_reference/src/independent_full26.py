"""Disjoint diagnostic task for an otherwise free compute node.
Fresh 26-radius worker for each input. Compares the active-domain fluxes.
These values never feed the time advance.
"""
import subprocess,json,sys,os,time,fcntl
from pathlib import Path
from partner17 import Worker,files,sig,build,evaluate,exe,D,sha,meta,np
assert not sys.flags.optimize
folder=D/'results/independent_replay'
lock=(folder/'review.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert subprocess.run(['pgrep','-x','qlk_repeat|qlk_yield|QuaLiKiz'],capture_output=True).returncode==1
os.environ['DRIVER']=str(exe)
def run(name,h):
    assert name.isalnum()
    root=folder/name
    assert sha(root/'SHA256SUMS')==h
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=root,check=True)
    records=json.loads('[]')
    for f in sorted(root.glob('*MW/map.json')):
        records.extend(json.loads(f.read_text()))
    target=root/'comparison.jsonl'
    done=[json.loads(row) for row in target.open()] if target.is_file() else []
    for n,row in enumerate(done):
        assert row['selection']==records[n] and row['worker']==meta() and row['review']==sha(Path(__file__))
    for row in records[len(done):]:
        p=row['MW']
        t=row['t']
        src=root/f'{p}MW'/row['file']
        assert sha(src)==row['sha']
        with np.load(src,allow_pickle=False) as z:
            v={k:z[k] for k in z.files if k not in [*files,'mode','elapsed']}
            o={k:z[k][7:24] for k in files}
        assert np.allclose(v['rho'][7:24],np.arange(7,24)/25,atol=1.e-10,rtol=0)
        w=Worker(14)
        try:
            out,warning=evaluate(w,build(v,26))
            dt=w.elapsed
        finally:w.close()
        u={k:z[7:24]for k,z in out.items()}
        assert all(u[k].shape==o[k].shape for k in files)
        dv=np.stack([np.max(np.abs(u[k]-o[k]).reshape(17,-1),axis=1) for k in files])
        assert dv.shape==(3,17) and np.isfinite(dv).all()
        idx=np.where(dv.max(axis=0)>0)[0]
        r=dict(selection=row,input=sig(v),retained=sig(o),cold26=sig(u),
               diff={k:float(np.max(abs(u[k]-o[k]))) for k in files},worker=meta(),
               changed_face=(idx+7).tolist(),warning=warning,dt=dt,at=time.time(),review=sha(Path(__file__)))
        with target.open('a')as f:
            f.write(json.dumps(r,allow_nan=False)+'\n')
            f.flush()
            os.fsync(f.fileno())
        done.append(r)
        if len(idx) or warning:print('INVESTIGATE',p,t,r['changed_face'],warning,r['diff'],flush=True)
        if len(done)%10==0 or t in (0,80):print('REPLAY',p,t,len(done),len(records),flush=True)
    assert len(done)==len(records)
    cand=[(q['selection']['MW'],q['selection']['t'])for q in done if q['changed_face'] or q['warning']]
    print('CHECKED',name,len(done),'flagged',len(cand),cand,flush=True)
    print('COMPARISON_SHA',sha(target),flush=True)
for a in sys.argv[1:]:
    run(*a.split('='))
print('INDEPENDENT_FINISHED',len(sys.argv)-1,flush=True)
