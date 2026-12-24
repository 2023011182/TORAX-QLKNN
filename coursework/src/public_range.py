"""Read-only HTTP range file with persistent cloud cache and integrity receipts."""
import io, os, json, time, hashlib, urllib.request, urllib.error, threading
from collections import OrderedDict
from pathlib import Path
class RangeFile(io.RawIOBase):
 def __init__(self,url,size,cache,blocksize=262144):
  self.url=url; self.size=int(size); self.pos=0; self.blocksize=blocksize
  self.cache=Path(cache);self.cache.mkdir(parents=True,exist_ok=True)
  self.downloaded=0;self.requests=0;self.request_lock=threading.Lock();self.last_request=0.0;self.memory=OrderedDict()
 def readable(self):return True
 def seekable(self):return True
 def tell(self):return self.pos
 def seek(self,offset,whence=0):
  self.pos=int(offset if whence==0 else self.pos+offset if whence==1 else self.size+offset)
  if self.pos<0:raise ValueError('negative seek')
  return self.pos
 def remember(self,i,b):
  self.memory[i]=b;self.memory.move_to_end(i)
  if len(self.memory)>2048:self.memory.popitem(last=False)
  return b
 def block(self,i):
  if i in self.memory:
   self.memory.move_to_end(i);return self.memory[i]
  p=self.cache/f'{i:08d}.bin'
  if p.exists():return self.remember(i,p.read_bytes())
  lo=i*self.blocksize;hi=min(lo+self.blocksize,self.size)-1
  req=urllib.request.Request(self.url,headers={'Range':f'bytes={lo}-{hi}','User-Agent':'TORAX-coursework-research/1.0'})
  for retry in range(8):
   try:
    with self.request_lock:
     pause=0.52-(time.monotonic()-self.last_request)
     if pause>0:time.sleep(pause)
     self.last_request=time.monotonic()
    with urllib.request.urlopen(req,timeout=90) as r:
     if r.status!=206:raise IOError(f'Expected HTTP206 got {r.status}')
     b=r.read()
    if len(b)!=hi-lo+1:raise IOError('Incomplete range')
    tmp=p.with_suffix('.tmp');tmp.write_bytes(b);os.replace(tmp,p)
    self.downloaded+=len(b);self.requests+=1
    return self.remember(i,b)
   except Exception:
    if retry==7:raise
    time.sleep(min(2**retry,40))
 def read(self,n=-1):
  if n<0:n=self.size-self.pos
  n=min(n,self.size-self.pos)
  if n<=0:return b''
  start=self.pos;end=start+n;parts=[]
  for i in range(start//self.blocksize,(end-1)//self.blocksize+1):
   b=self.block(i);lo=max(start-i*self.blocksize,0);hi=min(end-i*self.blocksize,len(b));parts.append(b[lo:hi])
  self.pos=end;return b''.join(parts)
 def readinto(self,b):
  data=self.read(len(b));b[:len(data)]=data;return len(data)
URL='https://zenodo.org/records/3497066/files/Zeffcombo_prepared.nc.1?download=1'
SIZE=12584525386

def open_public():
 import h5py
 from types import SimpleNamespace
 full=Path('data/public/Zeffcombo_prepared.nc.1')
 if full.exists() and Path('data/public/DOWNLOAD_COMPLETE.json').exists():
  return SimpleNamespace(downloaded=0,local=True,close=lambda:None),h5py.File(str(full),'r')
 rf=RangeFile(URL,SIZE,'data/public/range_cache')
 return rf,h5py.File(rf,'r')
if __name__=='__main__':
 import numpy as np
 rf,h=open_public()
 axes=['Zeff','Ati','Ate','An','q','smag','x','Ti_Te','Nustar']
 coord={k:h[k][:].tolist() for k in axes}
 print(json.dumps(coord,indent=2),flush=True)
 metadata={'url':URL,'size':SIZE,'coordinates':coord,'fields':{k:{'shape':v.shape,'chunks':v.chunks,'dtype':str(v.dtype),'fillvalue':str(v.fillvalue),'attrs':{a:str(b) for a,b in v.attrs.items() if a!='DIMENSION_LIST'}} for k,v in h.items()}}
 Path('data/public/metadata.json').write_text(json.dumps(metadata,indent=2))
 h.close();rf.close()
 print('Downloaded metadata bytes',rf.downloaded,flush=True)

# Merge nearby block requests to amortize network latency while respecting rate limits.
def _fetch_span(self, span):
 first,last=span;lo=first*self.blocksize;hi=min((last+1)*self.blocksize,self.size)-1
 request=urllib.request.Request(self.url,headers={'Range':f'bytes={lo}-{hi}','User-Agent':'TORAX-coursework-research/1.0'})
 for retry in range(8):
  try:
   with self.request_lock:
    pause=.52-(time.monotonic()-self.last_request)
    if pause>0:time.sleep(pause)
    self.last_request=time.monotonic()
   with urllib.request.urlopen(request,timeout=120) as r:
    if r.status!=206:raise IOError(f'Expected206, got{r.status}')
    data=r.read()
   if len(data)!=hi-lo+1:raise IOError('Incomplete range')
   for i in range(first,last+1):
    p=self.cache/f'{i:08d}.bin'
    if not p.exists():
     tmp=p.with_suffix(f'.{threading.get_ident()}.tmp');tmp.write_bytes(data[(i-first)*self.blocksize:(i-first+1)*self.blocksize]);os.replace(tmp,p)
   self.downloaded+=len(data);self.requests+=1
   return len(data)
  except Exception:
   if retry==7:raise
   time.sleep(min(2**retry,40))
def _prefetch(self,blocks):
 from concurrent.futures import ThreadPoolExecutor
 blocks=sorted(set(blocks));spans=[]
 for b in blocks:
  if not spans or b-spans[-1][1]>4 or b-spans[-1][0]>=16:spans.append([b,b])
  else:spans[-1][1]=b
 print('RANGE_SPANS',len(spans),'requested_blocks',len(blocks),flush=True)
 with ThreadPoolExecutor(max_workers=4) as pool:
  for i,n in enumerate(pool.map(lambda span:_fetch_span(self,span),spans),1):
   if i%20==0:print('RANGE_PROGRESS',i,len(spans),'download_MB',round(self.downloaded/1e6,1),flush=True)
RangeFile.prefetch=_prefetch
