"""Independent replay of rejected call 9992. No write access to accepted results."""
import sys,os,subprocess,json,time
from pathlib import Path
import numpy as np
from partner17 import Worker,files,sig,build,evaluate,exe,D,sha,meta
assert not sys.flags.optimize
path=D/'results/review17_63125/batch1'
assert sha(path/'SHA256SUMS')=='a9f09689ac21b25870582c9ccd18aaa18cdd4f669e012e649f146a77beccdc07'
subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=path,check=True)
assert subprocess.run(['pgrep','-x','qlk_repeat|qlk_yield|QuaLiKiz'],capture_output=True).returncode==1
a=json.loads((path/'audit.json').read_text())
assert a['differences']==[9992] and not a['flags']
records=[json.loads(q) for q in (path/'full_replay_v2.jsonl').open()]
assert a['rows_sha256']==sha(path/'full_replay_v2.jsonl')
rec=next(x for x in records if x['i']==9992)
with np.load(path/'call09992.npz',allow_pickle=False) as z:
    inputs={k:z[k] for k in z.files if k not in [*files,'mode','elapsed']}
    o={k:z[k][7:24] for k in files}
assert sig({k:t[7:24] for k,t in inputs.items()})==rec['input']
assert sig(o)==rec['prior']
os.environ['DRIVER']=str(exe)
summary=[]
def calc(ident,indices):
    v={k:t[indices] for k,t in inputs.items()}
    w=Worker(14)
    try:
        out,flags=evaluate(w,build(v,len(indices)))
        assert not flags
        order=np.flatnonzero((indices>=7)&(indices<24))
        if len(indices)==26:out={k:v[order] for k,v in out.items()}
        return out
    finally:w.close()
def add(mode,x):
    dv=np.stack([np.max(np.abs(x[k]-o[k]).reshape(17,-1),axis=1) for k in files])
    assert np.isfinite(dv).all()
    idx=np.where(dv.max(axis=0)>0)[0]
    r=dict(geometry=mode,output=sig(x),same_as_original_split=sig(x)==rec['prior'],
           same_as_unsplit=sig(x)==rec['complete'],differing_face_from_split=(idx+7).tolist())
    summary.append(r)
    print('CHECK',mode,'same as rejected',r['same_as_original_split'],'same as full',r['same_as_unsplit'],'delta faces',r['differing_face_from_split'],flush=True)
from partner17 import merge
for repeat in range(2):
    add('all26',calc('all26',np.arange(26)))
    add('active17',calc('active17',np.arange(7,24)))
    add('even_odd',merge([calc('part',np.arange(7+i,24,2))for i in (0,1)]))
with (path/'order_review.json').open('x') as f:json.dump(dict(id=9992,results=summary,source=sha(Path(__file__)),version=meta()),f,indent=2)
print('ORDER_COMPLETE',len(summary))
