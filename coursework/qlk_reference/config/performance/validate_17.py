"""Finite cloud comparison on known, fully evaluated states with zero profile changes."""
from links17 import *
import json
bridge=Path(sys.argv[1])
peers=[dict(site=23,socket=str(bridge/'sd')),dict(site=21,socket=str(bridge/'sd2'))]
os.environ['DRIVER']=str(exe)
records=[]
for k in (1,2):
    link=Links(peers[:k],test=True)
    try:
        for n,(p,i) in enumerate([(20,545),(20,7273),(19,7350),(19,7700)],1):
            path=D/'results'/f'full{p}'/('call%05d.npz'%i)
            with np.load(path) as data:
                q=build({key:data[key][7:24] for key in json.loads(template.read_text())['scan_dict']},17)
                out,rec=link.work(q,n)
                diff=[float(np.max(abs(out[f]-data[f][7:24]))) for f in files]
                rec.update(p=p,idx=i,difference=diff,file_sha=sha(path))
                print('HOSTS',k+1,p,i,'elapsed',round(rec['wall'],3),'delta',diff,'warnings',rec['flags'],flush=True)
                assert max(diff)==0. and not any(rec['flags'])
                records.append(rec)
    finally:link.close()
with open(cfg/'partition17_test.json','x') as f:json.dump(dict(test=records,version=meta(),client=sha(D/'src'/'links17.py')),f,indent=1)
print('PARTITION_COMPARE_OK')
