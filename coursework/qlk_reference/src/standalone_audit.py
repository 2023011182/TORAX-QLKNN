"""Run unmodified standalone on all 26 faces and compare exactly the 17 used by TORAX."""
from worker import *
import sys
from export_checked import read
path=D/'results'/sys.argv[1]
def committed_id(t):
    if t==0:return 1
    fp=path/f'interval_{t:g}.pkl'
    assert json.loads((path/f'check_{t:g}.json').read_text())['passed']
    item=read(fp)['half'][-1]
    assert abs(float(item[0].t)-t)<1.e-9
    return int(item[3]['qlk_end'])
for t in map(float,sys.argv[2:]):
    idx=committed_id(t)
    rec=path/'stock'/('%g'%t)/'audit.json'
    if rec.exists():
        check=json.loads(rec.read_text())
        if check['source_input']==idx and check['all_identical'] and check['standalone_binary_sha256']==hashlib.sha256(QLK.read_bytes()).hexdigest():
            print('STOCK_PREVIOUSLY_CHECKED',t,idx,flush=True)
            continue
    inp=np.load(path/('call%05d.npz'%idx))
    if int(inp['mode'])!=1:raise ValueError('Not a fresh spectrum')
    q=QuaLiKizPlan.from_json(str(D/'config/probe0/parameters.json'))
    for key in q['scan_dict']:q['scan_dict'][key]=inp[key].copy()
    q['xpoint_base']['meta'].update(maxruns=1,verbose=False,simple_mpi_only=True)
    mask=(inp['rho']>.25)&(inp['rho']<=.95)
    result=path/'stock'/('%g'%t)
    result.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir='/dev/shm') as temp:
        run=rg.qrun.QuaLiKizRun(parent_dir=temp,binaryrelpath=str(QLK),name='verify',qualikiz_plan=q,verbose=False)
        run.prepare()
        run.generate_input()
        cwd=Path(temp)/'verify'
        shutil.copy2(cwd/'parameters.json',result/'parameters.json')
        p=subprocess.run(['mpirun','--bind-to','none','-np','12',str(QLK)],cwd=cwd,capture_output=True,timeout=240)
        (result/'standalone.log').write_bytes(p.stdout+p.stderr)
        p.check_returncode()
        errors={}
        for key in files:
            fn=cwd/'output'/(key+'.dat')
            shutil.copy2(fn,result/fn.name)
            v=np.loadtxt(fn)
            assert len(v)==26 and np.isfinite(v[mask]).all()
            errors[key]=float(abs(v[mask]-inp[key][mask]).max())
        record=dict(time_s=t,source_input=idx,standalone_binary_sha256=hashlib.sha256(QLK.read_bytes()).hexdigest(),
            max_absolute_difference_GB=errors,all_identical=all(x==0. for x in errors.values()))
        (result/'audit.json').write_text(json.dumps(record,indent=2))
        print('COLD_STANDALONE',t,idx,errors,flush=True)
        if not record['all_identical']:raise ArithmeticError(record)

