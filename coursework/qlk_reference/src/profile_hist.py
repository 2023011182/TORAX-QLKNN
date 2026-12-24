from export_checked import *
import struct
d=D/'config/cpu_profile'
fn=d/'profile_engine'
symbols=[ln.split() for ln in subprocess.check_output(['nm','-n',str(fn)],text=True).splitlines() if len(ln.split())==3 and ln.split()[1] in ['t','T','W']]
starts=np.array([int(ss[0],16) for ss in symbols])
hist=np.zeros(len(starts))
for p in d.glob('gmon.*'):
    b=p.read_bytes()
    assert b[:4]==b'gmon'
    lo,hi,N,fr=struct.unpack_from('<QQII',b,21)
    x=np.frombuffer(b,dtype='<u2',offset=61,count=N)
    ids=np.searchsorted(starts,np.linspace(lo,hi,N,endpoint=False),side='right')-1
    hist+=np.bincount(np.maximum(ids,0),weights=x,minlength=len(starts))
for i in np.argsort(-hist)[:17]:print(round(100*hist[i]/sum(hist),2),symbols[i][-1])
