from worker import *
import sys
d=D/'results/full20'
tag=sys.argv[1]
cores=int(os.environ.get('CORES','5'))
w=Worker(cores)
os.environ['DRIVER']=tag
scores=[]
for i in (1,545,1228,2317,4297,7273,8455):
    plan=QuaLiKizPlan.from_json(str(D/'config/probe0/parameters.json'))
    with np.load(d/('call%05d.npz'%i)) as x:
        for k in plan['scan_dict']:plan['scan_dict'][k]=x[k][7:24].copy()
        out=w.evaluate(plan,1)
        assert w.mode==1
        err=[float(abs(out[k]-x[k][7:24]).max()) for k in files]
        rec={'id':i,'sec':w.elapsed,'diff':err,'cores':cores,'ratio':w.elapsed*cores/(float(x['elapsed'])*14)}
    print(rec,flush=True)
    scores.append(rec)
    if max(err)>1.e-9:break
w.close()
(D/'config'/('speed_'+tag+'.json')).write_text(json.dumps(scores,indent=1))
print('DONE',len(scores),np.mean([q['ratio'] for q in scores]),flush=True)
