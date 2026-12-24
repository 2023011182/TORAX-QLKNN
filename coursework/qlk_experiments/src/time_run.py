"""Record process and device resource usage of a single exclusive run. No power operations."""
import datetime,resource,sys,time,subprocess,hashlib,json,os
from pathlib import Path
X=Path(__file__).resolve().parents[1]
tag=sys.argv[1]
source=sys.argv[2]
assert tag==Path(tag).name and source in ('train_offline','paired_training','heldout','recompute_metrics','article_figures','check_torax_forward','validation_cap')
assert Path.cwd()==X and (X/'checks/training_gate.json').is_file()
if source in ('heldout','recompute_metrics','article_figures'):
 assert (X/'checks/ready_for_training.json').is_file()and (X/'checks/locked_models.json').is_file()
log=X/f'logs/{tag}_resources.json'
assert not log.exists()
path=X/f'src/{source}.py'
t0=time.monotonic();wall=datetime.datetime.now(datetime.timezone.utc).isoformat()
p=subprocess.Popen([sys.executable,'-u',str(path)],stdin=subprocess.DEVNULL)
peak=0;records=[];miss=0
while p.poll()is None:
 try:
    result=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],timeout=3,text=True,capture_output=True,check=True)
    gpu=sum(int(s.split(',')[1].strip())for s in result.stdout.splitlines()if s.strip())
    peak=max(peak,gpu)
    records.append([round(time.monotonic()-t0,2),gpu])
 except Exception:miss+=1
 try:p.wait(timeout=2)
 except subprocess.TimeoutExpired:pass
dt=time.monotonic()-t0
val=dict(start_utc=wall,elapsed_s=dt,maxrss_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,exit=p.returncode,
    worker=p.pid,source=source,sha=hashlib.sha256(path.read_bytes()).hexdigest(),gpu_peak_sampled_MiB=peak,errors=miss,gpu_samples=records,
    note='Device-wide memory of compute applications sampled every 2 s. Container and host PIDs differ. Instantaneous peak may be higher. CPU RSS uses the maximum across the worker and sampling processes.')
with log.open('x')as f:json.dump(val,f,indent=2,allow_nan=False)
print('RESOURCES',p.pid,'wall',round(dt,3),'gpu_measured_MiB',peak,'exit',p.returncode,flush=True)
sys.exit(p.returncode if p.returncode>=0 else 128-p.returncode)
