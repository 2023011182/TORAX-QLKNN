"""Split independent radial inputs between the two Shandong nodes.
Only the 23 MW case may request work from the idle 21 MW node.
Both sides retain a complete, replayable record on the shared volume."""
from partner17 import *
import secrets,re,os,uuid
assert not sys.flags.optimize
def siteid():
    return hashlib.sha256(os.uname().nodename.encode()).hexdigest()
def folder(name):
    assert re.fullmatch('[a-f0-9]{24}',name)
    return D/'results/full23/node_pairs'/name
def submit(fn,data):
    payload=encoded(data)
    assert len(payload)<45000 and not fn.exists()
    temp=fn.with_name(fn.name+'.stage')
    with temp.open('xb') as h:h.write(payload)
    temp.replace(fn)
def receive(d,name,wait):
    until=time.monotonic()+wait
    path=d/name
    while time.monotonic()<until:
        if path.is_file():
            assert path.stat().st_size<45000
            return json.loads(path.read_bytes())
        if (d/'closed').exists() or (d/'failed').exists():raise EOFError('Peer finished')
        if (d/'stop').exists():return None
        time.sleep(.04)
    raise TimeoutError(name)
def initialize():
    tag=secrets.token_hex(12)
    d=folder(tag)
    d.mkdir(mode=0o700,parents=True,exist_ok=False)
    submit(d/'owner',dict(host=siteid(),parent=meta(),pair=sha(Path(__file__))))
    print('PAIR_CHANNEL',tag,flush=True)
class Links:
    def __init__(self,peers,test=False):
        assert len(peers)==1 and peers[0]['site']==21
        self.sites=[21]
        self.d=folder(peers[0]['channel'])
        assert json.loads((self.d/'owner').read_bytes())['host']==siteid()
        ready=receive(self.d,'ready',75)
        assert ready and ready['metadata']==meta() and ready['peer']!=siteid()
        assert ready['pair']==sha(Path(__file__)) and ready['test']==test
        self.local=Worker(14)
    def work(self,plan,index):
        a=split(plan,2)
        tic=time.monotonic()
        if not (self.d/'first').exists():submit(self.d/'first',dict(i=index))
        submit(self.d/f'request_{index}.json',dict(i=index,sig=sig(a[1]),scan=a[1]))
        x,f=evaluate(self.local,build(a[0],9))
        b=receive(self.d,f'answer_{index}.json',140)
        assert b and b['i']==index and b['sig']==sig(a[1]) and b['hash']==sig(b['flux'])
        parts=[x,b['flux']]
        result=merge(parts)
        return result,dict(i=index,peer_cases=[21],seconds=[self.local.elapsed,b['elapsed']],wall=time.monotonic()-tic,
            flags=[f,b['quality']],input_all=sig(plan['scan_dict']),outputs=sig(result),input_parts=list(map(sig,a)),
            output_parts=list(map(sig,parts)),channel=self.d.name)
    def close(self):
        if not (self.d/'stop').exists():submit(self.d/'stop',{})
        self.local.close()
def serve(tag,test):
    d=folder(tag)
    with (D/'logs/helper17_21.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (d/'ready').exists()
        owner=json.loads((d/'owner').read_bytes())
        assert owner['host']!=siteid() and owner['parent']==meta() and owner['pair']==sha(Path(__file__))
        if not test:
            assert (D/'logs/qa21.log').read_text().strip().endswith('FINAL_QA_OK full21')
            assert subprocess.run(['pgrep','-x','qlk_repeat|qlk_yield|QuaLiKiz'],capture_output=True).returncode==1
        os.environ['DRIVER']=str(exe)
        w=Worker(14)
        submit(d/'ready',dict(metadata=meta(),peer=siteid(),test=test,pair=sha(Path(__file__))))
        print('PEER_AVAILABLE',tag,test,flush=True)
        completed=0
        try:
            previous=-1
            # Exact request number is intentionally transmitted separately for the first task.
            ticket=receive(d,'first',240)
            if not ticket:return
            current=ticket['i']
            while True:
                packet=receive(d,f'request_{current}.json',240)
                if not packet:break
                assert packet['i']==current>previous and packet['sig']==sig(packet['scan'])
                plan=build(packet['scan'],8)
                assert np.allclose(plan['scan_dict']['rho'],np.arange(8,24,2)/25,rtol=0.,atol=1e-10)
                flux,marks=evaluate(w,plan)
                submit(d/f'answer_{current}.json',dict(i=current,sig=packet['sig'],hash=sig(flux),flux=flux,quality=marks,elapsed=w.elapsed))
                previous=current
                current+=1
                completed+=1
                if test and completed==4:break
        except Exception as ex:
            submit(d/'failed',dict(reason=type(ex).__name__,n=completed))
            raise
        finally:
            w.close()
            submit(d/'closed',dict(n=completed))
            print('PEER_RELEASED',completed,flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['--init']:initialize()
    else:
        assert len(sys.argv)==3 and sys.argv[1] in ('--test','--help-23')
        serve(sys.argv[2],sys.argv[1]=='--test')
