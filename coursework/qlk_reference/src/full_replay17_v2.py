"""Quarantined input comparison, never contributes to time integration or training data."""
import sys,os,subprocess,json,time
from pathlib import Path
import numpy as np
from partner17 import Worker,files,sig,build,evaluate,exe,D,sha,meta
assert not sys.flags.optimize
j=int(sys.argv[1])
assert j in (1,2,3,4)
path=D/f'results/review17_63125/batch{j}'
assert sha(path/'SHA256SUMS')==sys.argv[2]
subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=path,check=True)
assert subprocess.run(['pgrep','-x','qlk_repeat|qlk_yield|QuaLiKiz'],capture_output=True).returncode==1
os.environ['DRIVER']=str(exe)
w=Worker(14)
try:
    n=0
    bad=[]
    flags=[]
    with (path/'full_replay_v2.jsonl').open('x') as f:
        for p in sorted(path.glob('call*.npz')):
            i=int(p.stem[4:])
            with np.load(p,allow_pickle=False) as z:
                v={k:z[k][7:24] for k in z.files if k not in [*files,'mode','elapsed']}
                o={k:z[k][7:24] for k in files}
            assert np.allclose(v['rho'],np.arange(7,24)/25,atol=1.e-10,rtol=0)
            u,warning=evaluate(w,build(v,17))
            assert all(u[k].shape==o[k].shape for k in files)
            dv=np.stack([np.max(np.abs(u[k]-o[k]).reshape(17,-1),axis=1) for k in files])
            assert dv.shape==(3,17) and np.isfinite(dv).all()
            idx=np.where(dv.max(axis=0)>0)[0]
            r=dict(i=i,input=sig(v),prior=sig(o),complete=sig(u),change=np.max(dv,axis=1).tolist(),
                   changed_face=(idx+7).tolist(),warning=warning,dt=w.elapsed,at=time.time())
            f.write(json.dumps(r,allow_nan=False)+'\n')
            f.flush()
            if len(idx):
                bad.append(i)
                print('DELTA',i,r['change'],r['changed_face'],flush=True)
            if warning:
                flags.append(i)
                print('FLAG',i,warning,flush=True)
            n+=1
            if n%10==0 or n==1:print('PROGRESS',n,i,flush=True)
    audit=dict(sha=sha(path/'SHA256SUMS'),n=n,differences=bad,flags=flags,
               rows_sha256=sha(path/'full_replay_v2.jsonl'),versions=meta(),tool=sha(Path(__file__)))
    with (path/'audit.json').open('x') as f:json.dump(audit,f,indent=2)
    print('AUDIT_COMPLETE',n,len(bad),len(flags))
finally:w.close()
