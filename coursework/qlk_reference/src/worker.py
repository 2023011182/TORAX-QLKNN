"""Isolated persistent MPI worker. Only reuse the official Newton root seeds on demand."""
from base import *
import tempfile,atexit,select
from qualikiz_tools.qualikiz_io.inputfiles import QuaLiKizPlan
files=['efi_GB','efe_GB','pfe_GB']
class Worker:
    def __init__(self,cores=14):
        self.cores=cores
        self.proc=None
        self.tmp=tempfile.TemporaryDirectory(dir='/dev/shm')
        self.root=Path(self.tmp.name)/'qlk'
        self.count=0
        self.busy=0.
        atexit.register(self.close)
    def close(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.write(b'0\n')
                self.proc.stdin.flush()
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.terminate()
        self.proc=None
        self.tmp.cleanup()
    def evaluate(self,plan,maxruns=1):
        tic=time.monotonic()
        plan['xpoint_base']['meta'].update(simple_mpi_only=False,maxruns=int(maxruns),verbose=False)
        run=rg.qrun.QuaLiKizRun(parent_dir=self.tmp.name,binaryrelpath=str(QLK),name='qlk',qualikiz_plan=plan,verbose=False)
        root=self.root
        if not root.exists():
            run.prepare()
        else:
            plan.to_json(str(root/'parameters.json'))
        run.generate_input()
        for key in files:
            (root/'output'/(key+'.dat')).unlink(missing_ok=True)
        if self.proc is None:
            self.proc=subprocess.Popen(['mpirun','--bind-to','none','--mca','mpi_yield_when_idle','1','-np',str(self.cores),str(D/'src'/os.environ.get('DRIVER','qlk_repeat'))],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,bufsize=0,cwd=root)
        self.count+=1
        pid=self.count
        self.proc.stdin.write(('%s\n'%pid).encode())
        self.proc.stdin.flush()
        lines=[]
        while True:
            if not select.select([self.proc.stdout],[],[],120)[0]:
                raise TimeoutError('QuaLiKiz MPI loop did not return')
            line=self.proc.stdout.readline()
            if not line:
                raise RuntimeError('Fortran halted: '+b''.join(lines).decode(errors='replace')[-2600:])
            if ('QLK_FINISHED_%d'%pid).encode() in line:break
            lines.append(line)
        self.output=b''.join(lines)
        self.mode=int((root/'runcounter.dat').read_text())
        out={key:np.loadtxt(root/'output'/(key+'.dat')) for key in files}
        for key,v in out.items():
            if len(v)!=len(plan['scan_dict']['x']) or not np.isfinite(v).all():raise ArithmeticError(key)
        self.elapsed=time.monotonic()-tic
        self.busy+=self.elapsed
        return out

if __name__=='__main__':
    w=Worker()
    for n in [1,1,1,5,5,5,5,1,1]:
        j=w.count
        i=[0,2,3,3,2,0,0,3,0][j]
        p=QuaLiKizPlan.from_json(str(D/'config'/f'probe{i}'/'parameters.json'))
        out=w.evaluate(p,n)
        data=np.load(D/'config'/f'probe{i}'/'results.npz')
        errors=[round(float(np.linalg.norm(out[key]-data[key][7:24])/np.linalg.norm(data[key][7:24])),7) for key in files]
        print(i,n,w.mode,round(w.elapsed,3),errors,w.output.count(b'maxM'),flush=True)
    w.close()

