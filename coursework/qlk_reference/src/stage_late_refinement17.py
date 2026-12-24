"""Copy only immutable reference data into a separate numerical study. Never alter or signal the ongoing calculation. No solver is launched here."""
from pathlib import Path
import hashlib,sys,pickle,json,os,shutil,stat
from export_checked import D,read
assert not sys.flags.optimize and D.name=='qlk_reference'
assert sys.argv[1:]==['--stage']
W=D
D=W.parent/'qlk_gridcheck17'
B=D.parent/'qlk_gridfinal17'
assert not D.is_symlink() and D.is_dir() and D!=B and W!=B
assert not (W/'deliverables/17MW').exists()
assert B!=D and not B.is_symlink() and D.parent.name=='coursework'
B.mkdir(mode=0o700,exist_ok=True)
guard=B/'staging_17.json'
parent=D/'results/full17'
if not guard.exists():
    assert not list(B.iterdir())
    with guard.open('x')as f:json.dump(dict(origin=str(parent),stage_only=True,tag='Independent time-grid evidence, immutable prefix 0 to 73.5 s'),f)
assert json.loads(guard.read_text())['origin']==str(parent)
assert not (B/'logs/full17.log').exists()
assert not (D/'config/performance/use_peer_for_17.json').exists()
assert shutil.disk_usage(B).free>6*2**30
for name in ['logs','config','src','deliverables','results/full17','evidence']:(B/name).mkdir(exist_ok=True,parents=True,mode=0o700)
r=B/'results/full17'
a=parent
def dig(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def obj(f):return json.loads(f.read_text())
proof={}
def cp(p):
    z=B/p.relative_to(D)
    assert not p.is_symlink() and p.is_file() and not z.is_symlink() and B in z.resolve().parents
    z.parent.mkdir(exist_ok=True,parents=True)
    h=dig(p)
    if not z.exists():
        with p.open('rb')as src,z.open('xb')as dest:shutil.copyfileobj(src,dest)
        if p.stat().st_mode & 0o111:z.chmod(0o700)
    assert dig(z)==h and z.stat().st_ino!=p.stat().st_ino
    proof[str(p.relative_to(D))]=h
def payload(p,data):
    assert B in p.resolve().parents and not p.is_symlink()
    if not p.exists():
        with p.open('xb')as g:g.write(data)
    assert dig(p)==hashlib.sha256(data).hexdigest()
seen=[]
for f in sorted((D/'src').iterdir()):
    if f.is_file() and f.name not in ('recover17_global.py','rollback.py','stage_independent17.py')and f.suffix in ('.py','','.f90'):cp(f)
for f in sorted((D/'config').rglob('*')):
    if f.is_file()and '__pycache__'not in f.parts and f.suffix in ('.json','.pkl','.mat2cols','.py','.dat','.txt'):cp(f)
for f in sorted((D/'config/performance').glob('*.json')):
    assert dig(f)==dig(B/f.relative_to(D))
assert dig(D/'evidence/immutable_prefix.json')=='0680b74d469c0cea40cdb6c655d173d7ceb7d7feb705e0d7845e923623358d2f'
assert dig(D/'evidence/exact_time_repetition/summary.json')=='ae15079567074d0a4df67f5d8bf2b44237d8ae4b9e791644520e9e079fd8bee6'
assert dig(D/'config/performance/qlk_yield')==dig(W/'config/performance/qlk_yield')
cp(D/'config/performance/qlk_yield')
for pwr in (18,19,20,22):
    verify=D/f'deliverables/{pwr}MW'
    assert dig(verify/'SHA256SUMS')==dig(W/f'deliverables/{pwr}MW/SHA256SUMS')
    for data in sorted(verify.iterdir()):
        if data.is_file():cp(data)
    cp(D/f'logs/qa{pwr}.log')
for name in ('cfg.json','initial.pkl'):cp(a/name)
for f in sorted(a.glob('check_*.json'),key=lambda u:float(u.stem[6:])):
    t=float(f.stem[6:])
    if t>73.5:break
    rec=obj(f)
    assert rec['checked_through_s']==rec['t']==t and rec['passed'] and max(rec['maxdiff'])<.01 and rec['maxres']<=1.e-8
    assert rec['t0']==(seen[-1]['t']if seen else 0.)
    cp(f);cp(a/f'interval_{f.stem[6:]}.pkl')
    seen.append(rec)
assert seen[-1]['t']==73.5 and len(seen)==321 and max(seen[-1]['endpoint'])<.0020
state=read(r/'interval_73.5.pkl')
last=state['half'][-1][3]['qlk_end']
assert last==12806 and all(state[k][-1][3]['t']==73.5 for k in ('base','half'))
print('IMMUTABLE_PREFIX',len(seen),seen[-1]['t'],last,flush=True)
for name in ('step_data','radial_work','reuse'):
    key={'step_data':'qlk_end','radial_work':'i','reuse':'source'}[name]
    rows=[]
    with (a/f'{name}.jsonl').open('rb')as f:
        for line in f:
            doc=json.loads(line)
            if doc.get(key) is None:
                assert name=='radial_work'
            elif int(doc[key])>last:break
            rows.append(line)
    assert len(rows)>10000
    if name=='step_data':assert int(json.loads(rows[-1])[key])==last
    payload(r/f'{name}.jsonl',b''.join(rows))
    print('LOG_PREFIX',name,len(rows),flush=True)
for f in a.glob('protocol_*.json'):
    if int(f.stem.split('_')[-1])<last:cp(f)
for f in a.glob('audit_trial_*.json'):
    if int(f.stem.split('_')[-1])<last:cp(f)
for f in a.glob('diagnostic_*.pkl'):
    if int(f.stem.split('_')[-1])<last:cp(f)
for folder in ('direct_integration_review','independent_sensitivity','integration_checks','quadrature_retry','stock_recovery','failed_calls'):
    for f in (a/folder).rglob('*'):
        if f.is_file():cp(f)
for i in range(1,last+1):
    cp(a/f'call{i:05}.npz')
    if i%2000==0:print('CHECKED_SPECTRA',i,flush=True)
start=dict(t=73.5,coarse=state['base'][-1],fine=state['half'][-1])
assert float(start['coarse'][0].t)==float(start['fine'][0].t)==start['t']
if not (r/'resume.pkl').exists():payload(r/'resume.pkl',pickle.dumps(start,protocol=5))
staged=read(r/'resume.pkl')
assert staged['t']==73.5 and staged['fine'][3]['qlk_end']==last
meta=dict(origin='qlk_gridcheck17',kind='Unmodified independent prefix from 0 to 73.5 s. The active 17 MW calculation remains in its original location. The numerical continuation, if any, uses its own directory.',last_call=last,last_time=73.5,n_checks=len(seen),records=proof,
        generated={name:dig(r/name)for name in ('resume.pkl','radial_work.jsonl','step_data.jsonl','reuse.jsonl')},driver=dig(Path(__file__)))
payload(B/'evidence/immutable_prefix.json',(json.dumps(meta,sort_keys=True,indent=2)+'\n').encode())
print('PREFIX_STAGE_COMPLETE',len(proof),dig(B/'evidence/immutable_prefix.json'),flush=True)
