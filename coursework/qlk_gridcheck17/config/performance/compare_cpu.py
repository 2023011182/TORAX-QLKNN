"""Compare on frozen physical states, separate tmpfs work dirs. No writes to existing results."""
from worker import *
import sys,resource
here=D/'config/performance'
normal=D/'src/qlk_repeat'
alt=here/sys.argv[1]
assert alt.resolve().parent==here.resolve() and alt.is_file()
dest=here/('timing_'+alt.name+'.json')
assert not dest.exists()
def cpu():
    s=resource.getrusage(resource.RUSAGE_CHILDREN)
    return s.ru_utime+s.ru_stime
def run(exe,inputs):
    os.environ['DRIVER']=str(exe)
    w=Worker(14)
    sec=[]
    prev=cpu()
    tic=time.monotonic()
    try:
        for p,i in inputs:
            plan=QuaLiKizPlan.from_json(str(D/'config/probe0/parameters.json'))
            with np.load(D/'results'/f'full{p}'/('call%05d.npz'%i)) as data:
                for k in plan['scan_dict']:plan['scan_dict'][k]=data[k][7:24].copy()
                out=w.evaluate(plan,1)
                assert w.mode==1 and not any(err in w.output.lower() for err in (b'error stop',b'exceeds maxeval',b'integral is still not converged'))
                err=[float(np.max(abs(out[k]-data[k][7:24]))) for k in files]
                print(exe.name,p,i,round(w.elapsed,3),err,flush=True)
                assert max(err)==0.
                sec.append(w.elapsed)
    finally:w.close()
    ret=dict(exe=exe.name,cpu=cpu()-prev,wall=time.monotonic()-tic,inputs=inputs,elapsed=sec,all_fluxes_exact=True)
    print('Group',exe.name,round(ret['cpu'],2),round(ret['wall'],2),flush=True)
    return ret
rows=[]
for pair in [([normal,alt],[(20,1),(20,545),(19,7350)]),([alt,normal],[(20,1228),(20,4297),(20,7273)])]:
 for task in pair[0]:rows.append(run(task,pair[1]))
def ratio(k):return (rows[1][k]+rows[2][k])/(rows[0][k]+rows[3][k])
result={'cpu_ratio':ratio('cpu'),'wall_ratio':ratio('wall'),'measurements':rows}
dest.write_text(json.dumps(result,indent=1))
print('BENCH_DONE',ratio('cpu'),ratio('wall'))
