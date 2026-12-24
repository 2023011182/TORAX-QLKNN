"""Pin the 17 MW integrator and validate its independent radial scheduling support."""
from pathlib import Path
import ast,hashlib,json,os,sys,subprocess
D=Path(os.environ['D'])
src=D/'src'
cfg=D/'config/performance'
assert not sys.flags.optimize
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def original(p,c):
    assert sha(src/p)==c,p
    return (src/p).read_text()
def replace(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
def store(n,s):
    compile(s,n,'exec')
    p=src/n
    if p.exists():assert p.read_text()==s,p
    else:
        with p.open('x') as f:f.write(s)
    print(n,sha(p))
def code(s,name):
    return ast.dump(next(i for i in ast.parse(s).body if isinstance(i,ast.FunctionDef) and i.name==name))
def load(name):return json.loads((cfg/name).read_text())
assert all(sha(Path(k))==v for k,v in load('build.json')['sha256'].items())
pr=load('partition17_test.json')
assert len(pr['test'])==8 and all(max(x['difference'])==0 and not any(x['flags']) for x in pr['test'])
assert pr['client']==sha(src/'links17.py') and pr['version']['script']==sha(src/'partner17.py')
ctrl=load('test_switch17.json')
assert ctrl['ok'] and ctrl['source']==sha(src/'shared17.py')
assert not (cfg/'use_peer_for_17.json').exists()
orig=original('advance_paced.py','23b2be3ff802ddb512b9ebf563c163eff02e8eded4453b72821513abcc1a1b7e')
s=replace(orig,'from retry_cubature import RetryChecked as CubatureChecked','from shared17 import SharedFlux as CubatureChecked')
s=replace(s,"    assert int(power) in [17,18,19,20,21,22,23] and float(int(power))==power","    assert power==17.0")
s=replace(s,"              mpi_dispatch=", """              radial_parallelism='Same 17 active faces and 16 wavenumbers. Optional interleaved partition over idle cloud workers, recompute full on communication error, flags, first partition and each 64th partition. See radial_work.jsonl.',
              mpi_dispatch=""")
s=replace(s,"'advance_paced.py','power_sweep_paced.py'", """'advance_paced.py','power_sweep_paced.py','advance17.py','power_sweep17.py','single17.py','shared17.py','links17.py','partner17.py',
              '../config/performance/partition17_test.json','../config/performance/test_switch17.json','../config/performance/validate_17.py','../config/performance/test_switch17.py','../config/performance/freeze17.py'""")
assert all(code(orig,k)==code(s,k) for k in ['one','run','evolve','record'])
store('advance17.py',s)
b=original('power_sweep_paced.py','b4aa768cd4ee750e5fbf5c6578b74265dac18ffe746bb175b74e228f523ece7e')
v=b[:b.index('def main():')]
v='"""Exclusive 17 MW case with optional distribution of independent radial inputs."""\n'+v[v.index('from pathlib import'):]
v=replace(v,"powers=(23,21) if site=='--compute-sd' else (19,17)","assert site=='--compute-zw'\npowers=(17,)")
v=replace(v,'advance_paced.py','advance17.py')
assert code(v,'refine')==code(b,'refine')
assert code(v.replace('advance17.py','advance_paced.py'),'run_case')==code(b,'run_case')
store('power_sweep17.py',v)
f=original('single_case.py','fa0e8120e38a80f914aad99af225f5059cbadfeac21fea715682b05e9ae1257a')
t=replace(f,'import power_sweep_paced as b','import power_sweep17 as b')
t=replace(t,'p in (17,19,21,23)','p==17')
t=t[:t.index('def check(p):')]+"""def check(p):
    assert p==17 and p in b.powers
    assert all(b.verified(i) for i in [18,20,22,19])
    path=b.D/'config/performance'
    q=b.readj(path/'partition17_test.json')
    assert q['client']==b.sha(b.src/'links17.py') and q['version']['script']==b.sha(b.src/'partner17.py')
    assert b.readj(path/'test_switch17.json')['source']==b.sha(b.src/'shared17.py')
    if not (b.res/'full17').exists():assert not (path/'use_peer_for_17.json').exists()
""" + t[t.index('def complete(p):'):]
assert all(code(f,k)==code(t,k) for k in ['complete','lock'])
store('single17.py',t)
print('PINNED_17_NO_CHANGE_TO_INTEGRATION')
