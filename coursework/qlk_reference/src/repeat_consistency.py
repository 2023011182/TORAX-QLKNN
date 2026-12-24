from worker import *
import sys,hashlib
d=D/'results/full20'
tag=sys.argv[1]
os.environ['DRIVER']=tag
co=int(os.environ.get('CORES','5'))
outdir=D/'config'/('repeat_'+tag+'_'+str(co))
outdir.mkdir(exist_ok=True)
w=Worker(co)
for j,i in enumerate(map(int,sys.argv[2:])):
    plan=QuaLiKizPlan.from_json(str(D/'config/probe0/parameters.json'))
    with np.load(d/('call%05d.npz'%i)) as x:
        for k in plan['scan_dict']:plan['scan_dict'][k]=x[k][7:24].copy()
        out=w.evaluate(plan,1)
        assert w.mode==1
        rec={'id':i,'sec':round(w.elapsed,3),'sum':{}}
        (outdir/(str(j)+'.log')).write_bytes(w.output)
        np.savez(outdir/('%d_%d.npz'%(j,i)),**out)
        for k in files:
            delta=out[k]-x[k][7:24]
            err=np.max(abs(delta))
            rec['sum'][k]=[float(err),float(np.linalg.norm(delta)/max(1.e-12,np.linalg.norm(x[k][7:24])))]
            if err>1.e-4:print(k,list(zip(np.flatnonzero(abs(delta.ravel())>1.e-6).tolist(),delta.ravel()[abs(delta.ravel())>1.e-6].round(6).tolist()))[:8])
        print(rec,'maxM',w.output.count(b'maxM'),'warnings',w.output.count(b'Warning'),flush=True)
w.close()
