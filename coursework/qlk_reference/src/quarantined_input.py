"""Directly re-evaluate a quarantined input. No trajectory files are used as outputs."""
from worker import *
from export_checked import sha,save
import sys
case=sys.argv[1]
which=sys.argv[2]
assert case in ('full19','full17','full21','full23') and which.isdigit()
dir0=D/'results'/case/'failed_calls'
plans=list(dir0.glob(which+'_*/parameters.json'))
assert len(plans)==1
inp=plans[0]
dst=inp.parent/'replay'
dst.mkdir(exist_ok=True)
raw=json.loads(inp.read_text())
base=int(raw['xpoint_base']['meta']['maxpts'])
record={'input_sha':sha(inp),'stock_sha':sha(QLK),'calls':[]}
values=[]
for factor in (1,4):
    q=QuaLiKizPlan.from_json(str(inp))
    q['xpoint_base']['meta']['maxpts']=float(base*factor)
    out=dst/('maxpts_%d'%(base*factor))
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir='/dev/shm') as temp:
        run=rg.qrun.QuaLiKizRun(parent_dir=temp,binaryrelpath=str(QLK),name='repeat',qualikiz_plan=q,verbose=False)
        run.prepare()
        run.generate_input()
        cwd=Path(temp)/'repeat'
        shutil.copy2(cwd/'parameters.json',out/'parameters.json')
        replay=json.loads((out/'parameters.json').read_text())
        replay['xpoint_base']['meta']['maxpts']=float(base)
        assert raw==replay
        t=time.monotonic()
        proc=subprocess.run(['mpirun','--bind-to','none','-np','14',str(QLK)],cwd=cwd,capture_output=True,timeout=300)
        buf=proc.stdout+proc.stderr
        (out/'standalone.log').write_bytes(buf)
        info={'maxpts':base*factor,'returncode':proc.returncode,
              'cubature_warnings':buf.lower().count(b'exceeds maxeval'),
              'time_s':time.monotonic()-t}
        if proc.returncode==0:
            vals=[]
            for name in files:
                f=cwd/'output'/(name+'.dat')
                shutil.copy2(f,out/f.name)
                v=np.loadtxt(f)
                assert len(v)==17 and np.all(np.isfinite(v))
                vals.append(v.reshape(-1))
            values.append(np.hstack(vals))
        record['calls'].append(info)
        print(info,flush=True)
        save(dst/'diagnosis.json',record)
if len(values)==2:
    dif=values[1]-values[0]
    record['max_abs_flux_difference_GB']=float(np.max(np.abs(dif)))
    record['fluxes_identical_in_output_files']=bool(np.array_equal(*values))
    print('max_abs_flux_difference_GB',record['max_abs_flux_difference_GB'])
save(dst/'diagnosis.json',record)
print('REPLAY_CHECKED',case,which)
