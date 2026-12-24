"""Compare isolated 17- and 26-face calls and consecutive calls on identical archived inputs."""
from partner17 import Worker,files,sig,build,evaluate,exe,D,sha,meta,np
import os,sys,subprocess,json,time
from pathlib import Path
assert not sys.flags.optimize
os.environ['DRIVER']=str(exe)
p=int(sys.argv[1])
assert p in range(17,24)
src=D/f'results/full{p}'
inputs=list(map(int,sys.argv[2:]))
assert inputs and all(10<i<50000 for i in inputs)
path=D/'results/reprobes'/f'power{p}'
path.mkdir(exist_ok=True,parents=True)
def load(i):
    with np.load(src/f'call{i:05d}.npz',allow_pickle=False) as z:
        v={k:z[k] for k in z.files if k not in [*files,'mode','elapsed']}
        o={k:z[k][7:24] for k in files}
    assert np.allclose(v['rho'][7:24],np.arange(7,24)/25,atol=1.e-10,rtol=0)
    return v,o
def go(i,n,pre):
    w=Worker(14)
    warnings=[]
    try:
        for j in range(i-pre,i+1):
            a,b=load(j)
            s=slice(7,24) if n==17 else slice(None)
            plan=build({k:v[s]for k,v in a.items()},n)
            y,flags=evaluate(w,plan)
            if flags:warnings.append((j,flags))
        u={k:q[7:24]for k,q in y.items()} if n==26 else y
        assert all(u[k].shape==b[k].shape for k in files)
        delta={k:float(np.max(abs(u[k]-b[k])))for k in files}
        idx=sorted({l+7 for k in files for l in np.where(np.abs(u[k]-b[k]).reshape(17,-1).max(axis=1)>0)[0].tolist()})
        return dict(case=p,i=i,n=n,pre=pre,fullinput=sig(a),saved=sig(b),result=sig(u),
                    diff=delta,idx=idx,warnings=warnings,worker=meta(),src=sha(Path(__file__)))
    finally:w.close()
for n,pre in [(17,0),(26,0),(17,1),(17,3)]:
    for i in inputs:
        dst=path/f'{i}_n{n}_pre{pre}.json'
        if dst.is_file():
            z=json.loads(dst.read_text())
            assert z['src']==sha(Path(__file__))
        else:
            z=go(i,n,pre)
            with dst.open('x')as f:json.dump(z,f,allow_nan=False,indent=2)
        print('SENSITIVITY',i,n,pre,z['idx'],[round(v,8) for v in z['diff'].values()],len(z['warnings']),flush=True)
print('SENSITIVITY_DONE',p,len(inputs),flush=True)
