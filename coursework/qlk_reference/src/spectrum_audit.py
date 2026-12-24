"""Cross-check the actual terminal-iteration flux with an independent contour search."""
from worker import *
import sys
case=os.environ.get('CHECK','direct01')
path=D/'results'/case
lines=list(map(json.loads,(path/'audit.jsonl').read_text().strip().splitlines()))
R=[]
for line in lines:
    if line['accepted'] and line['branch']=='base' and (not R or line['t']>=R[-1]['t']*1.7):R.append(line)
R=R[-int(os.getenv('PTS','4')):]
w=Worker(7)
def err(d,e):
    return [round(float(np.linalg.norm(d[key]-e[key])/max(1.e-18,np.linalg.norm(e[key]))),7) for key in files]
for rec in R:
    idx=rec['calls'][0]+rec['best'][0]
    di=np.load(path/f'call{idx:05}.npz')
    direct={key:di[key][7:24] for key in files}
    comparisons={}
    for driver in ['qlk_repeat','qlk_tight']:
        if os.getenv('DRIVER')!=driver:
            w.close()
            w=Worker(7)
        os.environ['DRIVER']=driver
        plan=QuaLiKizPlan.from_json(str(D/'config'/'probe0'/'parameters.json'))
        for key in plan['scan_dict']:plan['scan_dict'][key]=di[key][7:24]
        full=w.evaluate(plan,1)
        repeat=w.evaluate(plan,16)
        again=w.evaluate(plan,16)
        checks=dict(used_vs_cold=err(direct,full),repeat_vs_cold=err(repeat,full),third_vs_second=err(again,repeat))
        comparisons[driver]=checks
        print(rec['t'],idx,driver,checks,flush=True)
    with open(path/'spectrum_checks.jsonl','a') as f:
        f.write(json.dumps(dict(t=rec['t'],inputs=idx,errors=comparisons))+'\n')
w.close()

