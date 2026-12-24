"""Roll back a paired computation only after the previous process exits.
Archive prior accepted segments; no state averaging or cross-branch replacement.
"""
from export_checked import *
import shutil
path=D/'results'/sys.argv[1]
when=float(sys.argv[2])
expected=float(sys.argv[3])
def idle():
    for p in Path('/proc').glob('[0-9]*/fd/1'):
        try:
            if p.resolve()==D/'logs'/(path.name+'.log'):raise RuntimeError(f'still running: {p}')
        except (PermissionError,FileNotFoundError,ProcessLookupError):pass
idle()
rst=read(path/'resume.pkl')
assert rst['t']==expected and when<expected
a=read(path/f'interval_{when:g}.pkl')
chk=json.loads((path/f'check_{when:g}.json').read_text())
assert chk['passed'] and chk['t']==when
new=dict(coarse=a['base'][-1],fine=a['half'][-1],t=when)
assert all(abs(float(new[k][0].t)-when)<1.e-9 for k in ['coarse','fine'])
prior=path/'superseded'/('%g_to_%g_%d'%(expected,when,time.time()))
files=[f for pattern in ['check_*.json','interval_*.pkl'] for f in path.glob(pattern) if float(f.stem.split('_')[-1])>when]
assert len(files)>=2 and len(files)%2==0
idle()
prior.mkdir(exist_ok=False,parents=True)
for f in [path/'resume.pkl',*files]:
    shutil.copy2(f,prior/f.name)
    assert sha(f)==sha(prior/f.name)
tmp=prior/'prior_state_for_restart.pkl'
with tmp.open('wb') as fp:pickle.dump(new,fp,protocol=5)
tmp.replace(path/'resume.pkl')
for f in files:
    f.replace(prior/f.name)
print('BOTH HISTORIES RESTORED',read(path/'resume.pkl')['t'],'archived',prior)

