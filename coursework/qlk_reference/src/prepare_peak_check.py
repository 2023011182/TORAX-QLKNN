"""Select each case's interval with the largest step-halving profile error.
Keep every archived fine state in this interval for a second, local refinement."""
from pathlib import Path
import sys,json,hashlib,os,shutil,subprocess
d=Path(os.environ['D'])
assert not sys.flags.optimize
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_text())
for text in sys.argv[1:]:
    p=int(text)
    assert 17<=p<=23
    r=d/'results'/f'full{p}'
    b=sorted([read(q)for q in r.glob('check_*.json')],key=lambda x:x['t'])
    assert all(q['passed']for q in b)
    z=max(b,key=lambda x:max(x['maxdiff']))
    first=z['t0']
    end=z['t']
    assert first>0 and end>first and 0<max(z['maxdiff'])<.01
    path=d/'results/independent_replay'/f'peak{p}'
    path.mkdir(parents=True,exist_ok=False)
    names=['cfg.json',f'interval_{first:g}.pkl',f'interval_{end:g}.pkl',f'check_{end:g}.json',f'check_{first:g}.json']
    for name in names:
        src=r/name
        assert src.is_file() and not src.is_symlink()
        shutil.copyfile(src,path/name)
        assert sha(path/name)==sha(src)
    (path/'selection.json').write_text(json.dumps(dict(MW=p,selected=z,as_of=b[-1]['t'],script=sha(Path(__file__))),indent=2))
    (path/'SHA256SUMS').write_text(''.join(sha(f)+'  '+f.name+'\n'for f in sorted(path.iterdir())if f.name!='SHA256SUMS'))
    print('INTERVAL',p,first,end,z['half'],b[-1]['t'],flush=True)
    print(sha(path/'SHA256SUMS'),flush=True)
