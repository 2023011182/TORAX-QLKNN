"""Synchronous job over an existing SSH control channel between the two allocated machines."""
from partner_qlk import *
import select
class Link:
    def __init__(self,socket,role,bench=False):
        assert role in ('sd','zw') and Path(socket).is_socket()
        assert Path(socket).parent.stat().st_mode & 0o077==0
        host,port={'sd':('ssh.bj8.bz1.paratera.com','2233'),'zw':('ssh.zw1.paratera.com','2222')}[role]
        action='--test-inputs' if bench else '--support-21'
        assert bench or role=='zw'
        cmd=['ssh','-T','-S',str(socket),'-o','ControlMaster=no','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',
             '-o','UpdateHostKeys=no','-o','UserKnownHostsFile='+str(cfg/(role+'host')),
             '-o','ConnectTimeout=7','-o','PubkeyAuthentication=no','-o','GSSAPIAuthentication=no',
             '-p',port,host,
             "cd /root/shared-nvme/coursework && export D=$PWD/qlk_reference PYTHONPATH=$PWD/qlk_reference/src:$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=true OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 && ulimit -c 0 && exec .venv/bin/python -u qlk_reference/src/partner_qlk.py "+action]
        self.proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,bufsize=0)
        try:
            assert self.get(75)['ready']==meta()
            self.local=Worker(14)
        except BaseException:
            self.close()
            raise
    def get(self,timeout=130):
        if not select.select([self.proc.stdout],[],[],timeout)[0]:raise TimeoutError('No partner output')
        s=self.proc.stdout.readline(25000)
        if not s:raise EOFError('Partner closed')
        return json.loads(s)
    def work(self,plan,index):
        lh,rh=split(plan)
        request=dict(i=index,sig=sig(rh),scan=rh)
        tic=time.monotonic()
        self.proc.stdin.write(encoded(request)+b'\n')
        self.proc.stdin.flush()
        a,fa=evaluate(self.local,build(lh,9))
        b=self.get()
        assert b['i']==index and b['sig']==request['sig'] and b['hash']==sig(b['flux'])
        result=merge(a,b['flux'])
        status=dict(i=index,request=request['sig'],local_sec=self.local.elapsed,peer_sec=b['elapsed'],
                    wall=time.monotonic()-tic,flags_local=fa,flags_peer=b['quality'],
                    input_all=sig(plan['scan_dict']),outputs=sig(result),local=sig(a),peer=b['hash'])
        return result,status
    def close(self):
        if hasattr(self,'local'):self.local.close()
        try:self.proc.stdin.close()
        except BrokenPipeError:pass
        try:self.proc.wait(timeout=18)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait(timeout=5)
def bench():
    os.environ['DRIVER']=str(exe)
    role=sys.argv[1]
    path=cfg/('pair_speed_toward_'+role+'.json')
    assert not path.exists()
    link=Link(sys.argv[2],role,True)
    samples=[(20,1),(20,545),(20,7273),(19,7350)]
    rows=[]
    try:
        for n,(p,i) in enumerate(samples,1):
            src=D/'results'/f'full{p}'/('call%05d.npz'%i) if role=='sd' else cfg/f'compare{p}'/('call%05d.npz'%i)
            with np.load(src) as data:
                q=build({k:data[k][7:24] for k in json.loads(template.read_text())['scan_dict']},17)
                r,stat=link.work(q,n)
                err=[float(np.max(abs(data[k][7:24]-r[k]))) for k in files]
                stat.update(MW=p,spectrum=i,max_flux_diff=err)
                print('Split',n,'each, total',*[round(stat[k],3) for k in ['local_sec','peer_sec','wall']],err,stat['flags_local'],stat['flags_peer'],flush=True)
                assert max(err)==0 and not stat['flags_local'] and not stat['flags_peer']
                rows.append(stat)
    finally:link.close()
    path.write_text(json.dumps(dict(benchmark=rows,compiled=meta()),indent=1))
    print('BOTH_VERIFIED',len(rows),flush=True)
if __name__=='__main__':bench()
