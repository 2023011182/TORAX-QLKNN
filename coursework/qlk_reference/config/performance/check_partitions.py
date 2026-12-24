"""Compare exact radial partitions to earlier full QuaLiKiz spectra, without editing any run."""
from worker import *
from export_checked import sha
from pathlib import Path
import os,sys,json
cfg=D/'config/performance'
os.environ['DRIVER']=str(cfg/'qlk_yield')
mode=sys.argv[1]
assert mode in ['alternating','contiguous']
rows=[]
calls=[(20,1),(20,545),(20,7273),(19,7350)]
for block in (0,1):
    indices=(np.arange(17)[block::2] if mode=='alternating' else np.array_split(np.arange(17),2)[block])
    w=Worker(14)
    try:
        for p,i in calls:
            src=cfg/f'compare{p}'/('call%05d.npz'%i)
            plan=QuaLiKizPlan.from_json(str(D/'config/probe0/parameters.json'))
            with np.load(src) as inp:
                for k in plan['scan_dict']:plan['scan_dict'][k]=inp[k][7+indices].copy()
                out=w.evaluate(plan,1)
                fail=any(k in w.output.lower() for k in (b'exceeds maxeval',b'integral is still not converged',b'hcubature ifail_cub',b'error stop'))
                assert not fail and w.mode==1
                dx={k:float(abs(out[k]-inp[k][7+indices]).max()) for k in files}
                rows.append(dict(MW=p,id=i,block=block,indices=indices.tolist(),max_difference=dx,elapsed=w.elapsed,source_sha=sha(src)))
                print(block,p,i,round(w.elapsed,3),[dx[k] for k in files],flush=True)
                assert max(dx.values())==0.
    finally:w.close()
full=json.loads((cfg/'equivalence.json').read_text())
expected=sum(i['seconds'] for i in full['tests'])
parallel=sum(max(i['elapsed'],j['elapsed']) for i,j in zip(rows[:4],rows[4:]))
print('EXACT_PARTITION_OK',mode,'max time sum',parallel,'original',expected)
with open(cfg/f'split_{mode}.json','x') as f:json.dump(rows,f,indent=1)
