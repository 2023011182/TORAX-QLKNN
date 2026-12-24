"""Single pass over seven disjoint local refinement checks on the independent node."""
import os,sys,subprocess,hashlib,json
from pathlib import Path
d=Path(os.environ['D'])
source=d/'src/peak_resolution.py'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
pinned='3e4d11815903268ef7d0d6eb15f5bac05743d8e8ec5d727938925818947c0233'
assert sha(source)==pinned and not sys.flags.optimize
hashes=["07a5b3a35c378e8a353759802fd4b74f4a764266240279a577881d8d8da5daa3","06e033e062ee29e784b4c571bf8fdce1dc47bb37b2bc9e3fe9d3d43286379bca","ef491acdb243054d7f710df8d57eb700b61a69994f26589852dbd209d7ecc873","b5eae215348268f3dc2e7f0a73e0307feb5db1c646f32279940ee2ba777c5b74","c9db43c04cf986219e1b768d7b13420f57936a83368366851fd1d35603c59831","ddb977150ff92dad13ad387146db5455eedeb555c3b8cdf9c87c54acdb96ad62","7ec19c23e9a977cfb6e92abd34135fdd5fb1c3b9338fe11200fcce8c5ca17ecf"]
assert len(hashes)==7
assert 'FINE_RUN_DONE' in (d/'logs/sensitivity_fine1701.log').read_text()
for power,h in enumerate(hashes,17):
    folder=d/f'results/independent_replay/peak{power}'
    assert h==sha(folder/'SHA256SUMS')
    subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=folder,check=True)
    assert not (d/f'results/sensitivity_peak_A_{power}').exists()
fail=[]
for power,h in enumerate(hashes,17):
    label=f'sensitivity_peak_A_{power}'
    assert sha(source)==pinned
    env=os.environ.copy()
    env.update(CASE=label,MW=str(power),CORES='14',STOP='80',RUNS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='true')
    print('PEAK_STARTING',power,flush=True)
    proc=subprocess.run([sys.executable,'-u',str(source),h],env=env)
    if proc.returncode!=0:
        print('PEAK_FAILURE',power,proc.returncode,flush=True)
        fail.append(power)
    else:
        m=json.loads((d/'results'/label/'third_grid.json').read_text())
        print('PEAK_RECORDED',power,m['max_pct'],flush=True)
print('PEAK_LIST_DONE','failures',fail,flush=True)
