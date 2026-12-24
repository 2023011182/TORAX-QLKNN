"""Use the same bounded recovery of small-step proposals on 17 MW as on 23 MW.
Only used at a verified restart. No alterations to prior drivers."""
from pathlib import Path
import sys,os,hashlib
assert not sys.flags.optimize
P=Path(__file__).resolve().parent
src=P/'restore_growth.py'
assert hashlib.sha256(src.read_bytes()).hexdigest()=='4e1c1179dc6a9d3f40509cdfade4e89ffb5f2f898e6536db65e9a51df1b4d4d7'
txt=src.read_text()
assert "a=pinned(" in txt and 'base="            proposal=' in txt
base=txt[txt.index('base="            proposal='):]
head=txt[:txt.index('a=pinned(')]
head+="""
a=pinned('advance17.py','cba6943680cfefedd7b89c56aabe82e31bb9c745d21c3dbfc6d1d2459361efd8')
b=pinned('power_sweep17.py','5e62b8de4c7c31f193b8bd7af8d20271526ab485a74d47118d401528e03906e0')
c=pinned('single17.py','7fbbf653afe7c3c96992fb5f7ce92c729e106ece1a89882ceb007b59d3b898be')
"""
for k,v in [('plateau_sd','plateau17'),('_paced_sd2','17'),('sd_dyadic_bounds.py','bound_intervals.py'),("'../config/performance/restore_growth.py'", "'../config/performance/restore_growth.py','../config/performance/restore17.py'")]:
    assert k in base
    base=base.replace(k,v)
assert "import power_sweep17 as b" in base
exec(compile(head+base,'build_17','exec'))
assert 'restore17.py' in v and 'from shared17 import' in v
assert func(v.replace(extra,"            proposal=min(.20,prev*gain)"),'run')==func(a,'run')
print('OPTIONAL_RESTART_17_READY')
