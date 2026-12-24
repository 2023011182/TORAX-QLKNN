from pathlib import Path
import hashlib,os,sys
assert not sys.flags.optimize
S=Path(os.environ['D'])/'src'
for name,h in [('plateau_resume','f9ae39dc2424f4dad37ffa886abee62b6ea0a94bf7de0b41713ef94d88555e41'),
               ('advance_plateau17','b1a61990512a999dc46393490a217da0aa662e4720e4b29dc9775d683ceebf22'),
               ('single_plateau17','9523d14a0f1b793c55007b9551f18930ff7791be7a97bc78f453b6f7f8b2b7bc'),
               ('power_sweep_plateau17','a82aedb1b32de46e1efd22b0991038087694045abd760e8ee734b7f9ea3c4ace')]:
    assert hashlib.sha256((S/(name+'.py')).read_bytes()).hexdigest()==h
txt=(S/'plateau_resume.py').read_text()
for k,v in [
('p in (21,23)','p==17 and pid==62040 and owner==61192'),
('20<t<79','12.375<t<=13.5'),
('_paced_sd2.py','17.py'),
('_plateau_sd.py','_plateau17.py'),
('1729d6f282e15e685a257ace50fc493725b051bd868f2c37bab2584112ecba5f','b1a61990512a999dc46393490a217da0aa662e4720e4b29dc9775d683ceebf22'),
("abs(a['dt']/c['dt']-1.)<.05","0.98<=a['dt']/c['dt']<=1.34 and c['dt']<=.00125")]:
    assert k in txt,k
    txt=txt.replace(k,v)
assert 'assert sha(folder/' in txt and 'signal.pidfd_send_signal(fd,signal.SIGTERM)' in txt
out=S/'plateau17_resume.py'
compile(txt,str(out),'exec')
with out.open('x') as f:f.write(txt)
print('PREPARED_FOR_VERIFIED_17_PLATEAU_ONLY')
