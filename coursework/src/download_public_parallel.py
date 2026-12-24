"""Resumable parallel HTTP Range download, one cloud-only file, verified MD5."""
import os,json,time,hashlib,threading,urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from public_range import URL,SIZE
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT)
PART=64*1024*1024;DEST=Path('data/public/Zeffcombo_prepared.nc.1.downloading');DONE=Path('data/public/download_parts');DONE.mkdir(exist_ok=True)
fd=os.open(DEST,os.O_RDWR|os.O_CREAT,0o600);os.ftruncate(fd,SIZE);lock=threading.Lock();stats={'bytes':0,'last_request':0.};start=time.monotonic()
def fetch(i):
 lo=i*PART;hi=min(lo+PART,SIZE)-1;receipt=DONE/f'{i:04d}.json'
 if receipt.exists():return i
 for attempt in range(8):
  try:
   with lock:
    pause=.52-(time.monotonic()-stats['last_request'])
    if pause>0:time.sleep(pause)
    stats['last_request']=time.monotonic()
   req=urllib.request.Request(URL,headers={'Range':f'bytes={lo}-{hi}','User-Agent':'TORAX-coursework-research/1.0'})
   offset=lo;sha=hashlib.sha256()
   with urllib.request.urlopen(req,timeout=120) as response:
    if response.status!=206:raise RuntimeError('Range unsupported')
    while True:
     chunk=response.read(1024*1024)
     if not chunk:break
     if offset+len(chunk)>hi+1:raise IOError('Overrun')
     n=os.pwrite(fd,chunk,offset)
     if n!=len(chunk):raise IOError('Short pwrite')
     offset+=n;sha.update(chunk)
     with lock:stats['bytes']+=n
   if offset!=hi+1:raise IOError('Incomplete range')
   temp=receipt.with_suffix('.tmp');temp.write_text(json.dumps({'part':i,'start':lo,'end':hi,'sha256':sha.hexdigest()}));temp.replace(receipt);return i
  except Exception as exc:
   print('RETRY',i,attempt,str(exc),flush=True)
   if attempt==7:raise
   time.sleep(min(2**attempt,60))
def progress():
 while True:
  time.sleep(30)
  with lock:downloaded=stats['bytes']
  print('DOWNLOAD_PROGRESS',round(downloaded/1e9,3),'GB session',len(list(DONE.glob('*.json'))),'parts speed_MB_s',round(downloaded/(time.monotonic()-start)/1e6,2),flush=True)
threading.Thread(target=progress,daemon=True).start()
parts=list(range((SIZE+PART-1)//PART));print('BEGIN',len(parts),'parts',SIZE,'bytes',flush=True)
with ThreadPoolExecutor(max_workers=16) as pool:
 for f in as_completed([pool.submit(fetch,i) for i in parts]):print('PART_DONE',f.result(),flush=True)
os.fsync(fd);os.close(fd)
md5=hashlib.md5()
with DEST.open('rb') as f:
 while chunk:=f.read(8*1024*1024):md5.update(chunk)
actual=md5.hexdigest();expected='ad5b69e2e670f33c48b5e8242e4c0196'
if actual!=expected:raise RuntimeError('MD5 MISMATCH '+actual)
DEST.replace(DEST.with_name('Zeffcombo_prepared.nc.1'))
Path('data/public/DOWNLOAD_COMPLETE.json').write_text(json.dumps({'url':URL,'size':SIZE,'md5':actual,'expected_md5':expected,'seconds':time.monotonic()-start},indent=2))
print('PUBLIC_DOWNLOAD_COMPLETE',actual,flush=True)
