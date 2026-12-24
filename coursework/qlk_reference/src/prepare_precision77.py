"""Version an independent high-cubature continuation driver after a failed 80 M integration at 77.13 s.
Only the fallback and comparison evaluation budgets and corresponding driver paths/descriptions change.
Same tolerances, quadrature, solver, MPI, state history, nominal step and trajectory tests. Original programs are preserved.
"""
from pathlib import Path
import os,sys,re,json,ast,hashlib,subprocess,shutil
C=Path(os.environ['D']).parent;F=C/'qlk_gridfinal17';S=F/'src';r=F/'results/full17';pr=F/'evidence/cubature14208'
def obj(f):return json.loads(f.read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def unique(f,b):
    assert not f.is_symlink() and F in f.resolve().parents
    if not f.exists():
        with f.open('xb') as d:d.write(b)
    assert f.read_bytes()==b
assert not sys.flags.optimize and sys.argv[1:]==['--prepare'] and not F.is_symlink()
assert not Path('/proc/468119').exists()and not Path('/proc/468125').exists()
assert not (S/'rollback.py').exists() and not (C/'qlk_reference/deliverables/17MW').exists()
assert sha(r/'resume.pkl')=='e43334e3fb373eca0d256e96ff78f7aee25398bd21162f68ec5b59077f315da6'
assert max(float(v.stem[6:]) for v in r.glob('check_*.json'))==77.125 and not (r/'call14208.npz').exists()
assert sha(F/'evidence/immutable_prefix.json')=='8450caf55a3e1923a9f494ae9527a45abc62178bf958c78f3ccc490cce6fbbb5'
assert obj(pr/'compare_160_320.json')['identical']
for value in (160,320):
    proof=obj(pr/f'check_{value}.json')
    assert proof['ok'] and proof['maxpts']==value*10**6 and proof['original']=='7cd12595ada10d837d2625223e960cef8f311954123905d051511866e1723f86'
    assert proof['exe']==sha(C/'vendor/QuaLiKiz/QuaLiKiz') and proof['log']==sha(pr/f'run_{value}/replay.log')
    for k,v in proof['channels'].items():assert sha(pr/f'run_{value}/output/{k}.dat')==v['sha']
sources={
'fresh17':'04b02ab33551f80dea1efc0b3bfff21dc40485178e861a5fc24603793513522e',
'advance_relief17':'4d91354d225ab4ee0b917afc9b5a676f833118dc265e757e8e97d216200cda3a',
'power_sweep_relief17':'ebaaa13751677c4ed77a9e42bbcc0d6818ee05d91e512ec08d817ba9ad698375',
'single_relief17':'e3048ceef5f2bfe96a291024f1b9fca5d9eff351af11f9387d34b815b4c27579'}
names={k:k.replace('relief17','precise17').replace('fresh17','fresh_precise17') for k in sources}
dest={}
for k,h in sources.items():
    old=S/(k+'.py');assert sha(old)==h
    s=old.read_text()
    if k=='fresh17':
        t=ast.parse(s)
        high=[n for n in ast.walk(t) if isinstance(n,ast.Constant) and isinstance(n.value,(int,float))and n.value>=20_000_000]
        assert sorted((n.lineno,n.value)for n in high)==[(62,20000000),(67,80000000),(71,160000000),(72,160000000)]
        lines=s.splitlines(keepends=True)
        for n in sorted(high,key=lambda v:(v.lineno,v.col_offset),reverse=True):
            if n.value==20_000_000:continue
            x=lines[n.lineno-1].encode()
            lines[n.lineno-1]=(x[:n.col_offset]+str(2*n.value).encode()+x[n.end_col_offset:]).decode()
        s=''.join(lines)
        assert sorted(n.value for n in ast.walk(ast.parse(s))if isinstance(n,ast.Constant)and isinstance(n.value,(int,float))and n.value>=20_000_000)==[20000000,160000000,320000000,320000000]
    if k in ('fresh17','advance_relief17'):
        s=s.replace('160M','320M').replace('80M','160M')
    for a,b in names.items():
        s=re.sub(r'\b'+a+r'\b',b,s)
    assert not any(re.search(r'\b'+a+r'\b',s) for a in names)
    p=S/(names[k]+'.py')
    compile(s,str(p),'exec')
    unique(p,s.encode())
    dest[p.name]=sha(p)
    print('VERSIONED',p.name,sha(p))
checks=sorted([obj(f)for f in r.glob('check_*.json')],key=lambda c:c['t'])
assert checks[-1]['t']==77.125 and all(a['t']==b['t0']for a,b in zip(checks,checks[1:]))
retained={f.name:sha(f)for f in list(r.glob('check_*.json'))+list(r.glob('interval_*.pkl'))}
info=dict(source=sources,versions=dest,budgets=[20_000_000,160_000_000,320_000_000],prefix_sha256=retained,previous_verified_time=77.125,previous_resume=sha(r/'resume.pkl'),proof=sha(pr/'compare_160_320.json'),driver=sha(Path(__file__)),scope='No numerical result taken from the isolated replay; recompute the entire failed interval from the last pair of accepted histories. Unresolved limit or mismatch remains a hard failure.')
unique(pr/'controller.json',(json.dumps(info,sort_keys=True,indent=2)+'\n').encode())
print('CONTINUATION_PREPARED',len(checks),len(retained),sha(pr/'controller.json'))
