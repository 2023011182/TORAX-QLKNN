"""17 MW optional parallel work distribution. Ordinary unpartitioned solve until peer is available.
All time integration and all 17 active faces are kept. Network failures retry the
complete physical problem on the local host, never cached/interpolated profiles.
"""
from links17 import Links,cfg,Worker,sig,files,meta
from retry_cubature import RetryChecked
import os,json,time,sys,hashlib,numpy as np
from pathlib import Path
class SharedFlux:
    def __init__(self,cores):
        assert cores==14 and os.environ['CASE']=='full17' and not sys.flags.optimize
        self.gate=cfg/'use_peer_for_17.json'
        self.path=cfg.parents[1]/'results/full17'
        self.path.mkdir(exist_ok=True)
        self.fp=self.path/'radial_work.jsonl'
        self.link=None
        self.full=None
        self.attempt=''
        self.frames=0
        self.count=0
        self.mode=1
        self.output=b''
        self.busy=0.
    def event(self,ev,**fields):
        with self.fp.open('a') as f:
            f.write(json.dumps(dict(event=ev,utc=time.time(),**fields),allow_nan=False)+'\n')
    def close(self):
        if self.link:
            self.link.close()
            self.link=None
        if self.full:
            self.full.close()
            self.full=None
    def serial(self,plan,reason):
        if self.full is None:self.full=RetryChecked(14)
        w=self.full
        w.count=self.count
        v=w.evaluate(plan,1)
        assert w.mode==1 and w.count==self.count+1
        self.count=w.count
        self.elapsed=w.elapsed
        self.output=w.output
        self.busy+=self.elapsed
        self.event('complete_local',i=self.count,seconds=self.elapsed,reason=reason,outputs=sig(v))
        return v
    def maybe_start(self):
        if not self.gate.is_file():
            if self.link:
                self.close()
                self.attempt=''
                self.event('local_requested',after=self.count)
            return
        msg=self.gate.read_text()
        if msg==self.attempt:return
        self.attempt=msg
        start=json.loads(msg)
        assert start['power']==17 and len(start['peers']) in (1,2)
        self.close()
        self.link=Links(start['peers'])
        self.frames=0
        self.event('begin',after=self.count,sha=meta(),peer_cases=self.link.sites)
        print('PARTNER_READY after',self.count,flush=True)
    def evaluate(self,plan,maxruns=1):
        assert maxruns==1
        try:
            self.maybe_start()
            if self.link:out,record=self.link.work(plan,self.count+1)
        except Exception as exc:
            self.event('link_error',i=self.count+1,kind=type(exc).__name__,detail=str(exc)[:180])
            print('PARTNER_LOST; restarting entire flux calculation here',self.count+1,type(exc).__name__,flush=True)
            self.close()
            return self.serial(plan,'communication_or_input_check')
        if self.link is None:return self.serial(plan,'standard')
        self.frames+=1
        warning=any(record['flags'])
        verify=(self.frames==1 or self.frames%64==0)
        if warning or verify:
            self.link.local.close()
            local=self.serial(plan,'warn_retry' if warning else 'unpartitioned_control')
            self.full.close()
            self.full=None
            self.link.local=Worker(14)
            delta=[float(np.max(abs(out[k]-local[k]))) for k in files]
            self.event('control',comparison=delta,**record)
            print('PARTNER_CONTROL',self.count,'full result retained',delta,'had_warning',warning,flush=True)
            if not warning and max(delta)!=0:
                raise RuntimeError('Parallel and unsplit flux mismatch, inspect before release')
            return local
        self.count+=1
        self.elapsed=record['wall']
        self.output=b''
        self.busy+=self.elapsed
        assert record['i']==self.count
        self.event('split',**record)
        return out
