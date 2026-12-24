"""Optional exact independent QuaLiKiz partitions via existing, authenticated cloud SSH channels."""
from partner17 import *
import select
class Links:
    def __init__(self,peers,test=False):
        assert len(peers) in (1,2) and len(set(p['site'] for p in peers))==len(peers)
        self.sites=[]
        self.children=[]
        self.n=len(peers)+1
        try:
            for i,p in enumerate(peers,1):
                site=int(p['site'])
                s=Path(p['socket'])
                assert site in (21,23) and s.is_socket() and s.parent.stat().st_mode & 0o077==0
                job='--test-inputs' if test else '--support-17'
                cmd=['ssh','-T','-S',str(s),'-o','ControlMaster=no','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',
                 '-o','UpdateHostKeys=no','-o','UserKnownHostsFile='+str(cfg/'sdhost'),
                 '-o','ConnectTimeout=7','-o','PubkeyAuthentication=no','-o','GSSAPIAuthentication=no',
                 '-p','2233','ssh.bj8.bz1.paratera.com',
                 "cd /root/shared-nvme/coursework && export D=$PWD/qlk_reference PYTHONPATH=$PWD/qlk_reference/src:$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=true OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 && ulimit -c 0 && exec .venv/bin/python -u qlk_reference/src/partner17.py "+job+f' {self.n} {i} {site}']
                self.children.append(subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,bufsize=0))
                self.sites.append(site)
            for child in self.children:
                assert self.get(child,70)['ready']==meta()
            self.local=Worker(14)
        except BaseException:
            self.close()
            raise
    def get(self,child,timeout=130):
        if not select.select([child.stdout],[],[],timeout)[0]:raise TimeoutError('No partner output')
        s=child.stdout.readline(25000)
        if not s:raise EOFError('Partner closed')
        return json.loads(s)
    def work(self,plan,index):
        a=split(plan,self.n)
        tic=time.monotonic()
        for child,v in zip(self.children,a[1:]):
            data=encoded(dict(i=index,sig=sig(v),scan=v))+b'\n'
            assert child.stdin.write(data)==len(data)
            child.stdin.flush()
        x,f=evaluate(self.local,build(a[0],len(a[0]['rho'])))
        parts,flags,secs=[x],[f],[self.local.elapsed]
        for child,v in zip(self.children,a[1:]):
            b=self.get(child)
            assert b['i']==index and b['sig']==sig(v) and b['hash']==sig(b['flux'])
            parts.append(b['flux'])
            flags.append(b['quality'])
            secs.append(b['elapsed'])
        result=merge(parts)
        status=dict(i=index,peer_cases=self.sites,seconds=secs,wall=time.monotonic()-tic,flags=flags,
                    input_all=sig(plan['scan_dict']),outputs=sig(result),input_parts=list(map(sig,a)),
                    output_parts=list(map(sig,parts)))
        return result,status
    def close(self):
        if hasattr(self,'local'):self.local.close()
        for child in self.children:
            try:child.stdin.close()
            except BrokenPipeError:pass
        for child in self.children:
            try:child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.terminate()
                child.wait(timeout=5)
