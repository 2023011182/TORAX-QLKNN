"""Create separate optional time-step proposal code for sustained small-step plateaus in the Shandong cases.
Accept/reject tests, physical inputs, targets and integrator are immutable.
"""
from pathlib import Path
import os,hashlib,ast
D=Path(os.environ['D'])
S=D/'src'
assert not __import__('sys').flags.optimize
def pinned(name,code):
    p=S/name
    assert hashlib.sha256(p.read_bytes()).hexdigest()==code
    return p.read_text()
def write(name,txt):
    p=S/name
    if p.exists():assert p.read_text()==txt
    else:
        compile(txt,str(p),'exec')
        with p.open('x') as f:f.write(txt)
    print(name,hashlib.sha256(p.read_bytes()).hexdigest())
def func(txt,fn):
    return ast.dump(next(n for n in ast.parse(txt).body if isinstance(n,ast.FunctionDef) and n.name==fn))
a=pinned('advance_paced_sd2.py','ac99f0d75ca0ca900a576be17a673ae133985eb63b179ebdd6e8e265f5006aba')
b=pinned('power_sweep_paced_sd2.py','deba90eb4df7424ce7e52a21d365f2de38f76d516eef74031979e7ee1ea22592')
c=pinned('single_paced_sd2.py','1b73a75e3e2386d880c5e62307a0129de73e83ea8ac27f3b0af94a5d386f8972')
base="            proposal=min(.20,prev*gain)"
extra="""            # A small, persistent propagated h vs h/2 offset can freeze a PI controller.
            # Permit provisional, bounded growth only when the last error is flat or declining.
            if prev<.0053 and err<.00865 and end<=.0081 and end<=1.01*old_err:
                gain=max(gain,1.25)
            proposal=min(.20,prev*gain)"""
assert a.count(base)==1
v=a.replace(base,extra)
v=v.replace("driver='qlk_yield',all_spectra_from_scratch=True,", "driver='qlk_yield',all_spectra_from_scratch=True,\n              adaptive_plateau='For small steps below 5.3 ms with flat or decreasing terminal error <=0.81% and last peak <0.865%, permit a 1.25x proposal. Same 1% hard limit and half-step check at each pair.',")
v=v.replace("'../config/performance/sd_dyadic_bounds.py'", "'../config/performance/sd_dyadic_bounds.py','advance_plateau_sd.py','power_sweep_plateau_sd.py','single_plateau_sd.py','../config/performance/restore_growth.py'")
assert 'adaptive_plateau' in v and 'restore_growth.py' in v
assert func(v.replace(extra,base),'run')==func(a,'run')
for n in ['one','evolve','record']:assert func(a,n)==func(v,n)
# Exercise code actually inserted in the integrator.
f=compile('\n'.join(t[12:] for t in extra.splitlines()),'proposal','exec')
for h in [.00075,.001157,.002,.004,.005208,.0053,.01,.03,.1]:
    for peak in [.004,.007,.008,.00865,.009,.0098]:
        for end in [.002,.007,.0079,.0082,.009]:
            for prev_err in [.003,.007,.008,.009]:
                inputs=dict(prev=h,err=peak,end=end,old_err=prev_err,gain=1.)
                exec(f,inputs)
                y=inputs['proposal']
                assert h<=y<=1.33*h
                if h>=.0053 or peak>=.00865 or end>.0081 or end>prev_err*1.01:assert y==h
                else:assert y==h*1.25
print('PHYSICS_AND_THRESHOLD_UNCHANGED')
write('advance_plateau_sd.py',v)
assert b.count('advance_paced_sd2.py')==1
write('power_sweep_plateau_sd.py',b.replace('advance_paced_sd2.py','advance_plateau_sd.py'))
assert c.count('import power_sweep_paced_sd2 as b')==1
write('single_plateau_sd.py',c.replace('import power_sweep_paced_sd2 as b','import power_sweep_plateau_sd as b'))
