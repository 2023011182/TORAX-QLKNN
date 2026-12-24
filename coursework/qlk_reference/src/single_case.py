"""One independent power on a dedicated instance. Per-power lock on shared storage."""
import json,os,sys,fcntl,subprocess,select
from pathlib import Path
p=int(sys.argv[1])
assert p in (17,19,21,23) and not sys.flags.optimize
site='--compute-sd' if p in (21,23) else '--compute-zw'
sys.argv[:]=[sys.argv[0],site]
import power_sweep_paced as b
def last_line(path):
    return path.read_text().strip().splitlines()[-1]
def check(p):
    if p in (21,23):
        path=b.D/'config/performance'/('equivalence21.json' if p==21 else 'equivalence.json')
        v=b.readj(path)
        assert v['all_equal'] and len(v['tests'])>=4 and v['driver']==b.sha(b.D/'config/performance/qlk_yield')
        assert v['library']==b.sha(b.D.parent/'vendor/QuaLiKiz/QuaLiKiz')
    else:assert all(b.verified(i) for i in [18,20,22])
    assert p in b.powers
def complete(p):
    check(p)
    r=b.res/f'full{p}'
    if b.verified(p):
        b.entry(p,'already_verified')
        return
    if not (r/'check_80.json').exists():
        assert subprocess.run(['pgrep','-x','qlk_repeat|qlk_yield|QuaLiKiz'],capture_output=True).returncode==1
        b.run_case(p)
    assert b.readj(r/'check_80.json')['passed']
    assert last_line(b.logs/f'full{p}.log')=='FINISHED 80.0'
    b.entry(p,'verifying')
    with (b.logs/f'qa{p}.log').open('ab') as out:
        subprocess.run([sys.executable,'-u',str(b.src/'finish_case.py'),f'full{p}'],stdout=out,stderr=subprocess.STDOUT,check=True)
    assert b.verified(p)
    b.entry(p,'complete',manifest=b.sha(b.dest/f'{p}MW'/'SHA256SUMS'))
def lock(p):
    f=(b.logs/f'owner_{p}.lock').open('a')
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return f
if __name__=='__main__':
    with lock(p):
        b.entry(p,'acquired_exclusive_case',controller=b.sha(Path(__file__)))
        complete(p)
        b.entry(p,'single_verified')
