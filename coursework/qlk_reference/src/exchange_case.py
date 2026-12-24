"""One verified stream between the two user-provided storage sites. No archive on disk."""
import sys,os,hashlib,fcntl,subprocess,threading,json,time,tempfile,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).resolve().parents[1]
assert D==Path('/root/shared-nvme/coursework/qlk_reference') and not sys.flags.optimize
def digest(data):return hashlib.sha256(data).hexdigest()
def load(path):return json.loads(path.read_text())
def sourcehash():return digest(Path(__file__).read_bytes())
def files(p,short):
    q='equivalence21' if p==21 else 'equivalence'
    out=['config/performance/'+q+ext for ext in ('.py','.json')]
    if not short:
        out+=['results/full%d'%p,'deliverables/%dMW'%p]+[f'logs/{f}{p}.log' for f in ['full','sweep','qa']]
        out+=[f'logs/full{p}_review_{t}.log' for t in [20,40,60]]
    return out
def filelist(roots):
    for rel in roots:
        obj=D/rel
        assert obj.exists() and not obj.is_symlink()
        if obj.is_dir():
            for base,folders,names in os.walk(obj):
                assert not any((Path(base)/n).is_symlink() for n in folders)
                for n in sorted(names):
                    fp=Path(base)/n
                    assert not fp.is_symlink() and fp.is_file()
                    yield fp
        else:yield obj
def check(root,p,short):
    q='equivalence21' if p==21 else 'equivalence'
    eq=load(root/'config/performance'/(q+'.json'))
    assert eq['all_equal'] and len(eq['tests'])>=4
    assert eq['driver']==digest((D/'config/performance/qlk_yield').read_bytes())
    if short:return
    assert (root/'logs'/f'qa{p}.log').read_text().strip().endswith(f'FINAL_QA_OK full{p}')
    assert json.loads((root/'logs'/f'sweep{p}.log').read_text().strip().splitlines()[-1])['label']=='single_verified'
    for t in [20,40,60]:assert 'REVIEW_DONE' in (root/'logs'/f'full{p}_review_{t}.log').read_text()
    dst=root/'deliverables'/f'{p}MW'
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],check=True,cwd=dst,stdout=sys.stderr)
    a=load(dst/'validation.json')
    assert a['power_MW']==p and a['end_s']==80 and a['complete'] and a['passed_to_end']
    assert len(a['standalone'])==9 and all(v['all_identical'] for v in a['standalone'])
    assert load(root/'results'/f'full{p}'/'check_80.json')['passed']
def load_one(fp):
    src=fp.read_bytes()
    return str(fp.relative_to(D)),len(src),digest(src),src
def send(p,short):
    check(D,p,short)
    sink=sys.stdout.buffer
    sink.write((sourcehash()+'\n').encode())
    total=0
    record=hashlib.sha256()
    count=0
    it=iter(filelist(files(p,short)))
    with ThreadPoolExecutor(4) as pool:
        import itertools
        while group:=list(itertools.islice(it,48)):
            for rel,size,h,src in pool.map(load_one,group):
                head=(json.dumps([rel,size,h])+'\n').encode()
                record.update(head)
                sink.write(head)
                sink.write(src)
                total+=size
                count+=1
    sink.write((json.dumps([None,count,total,record.hexdigest()])+'\n').encode())
    sink.flush()
def read_stream(reader,target,p,short):
    assert reader.readline(90).decode().strip()==sourcehash()
    allowed=files(p,short)
    total=0
    record=hashlib.sha256()
    hashes={}
    while True:
        row=reader.readline(1536)
        info=json.loads(row)
        if info[0] is None:
            assert info==[None,len(hashes),total,record.hexdigest()]
            assert reader.read(1)==b''
            break
        rel,size,h=info
        assert any(rel==a or rel.startswith(a+'/') for a in allowed)
        assert rel==str(Path(rel)) and '..' not in Path(rel).parts and not Path(rel).is_absolute()
        assert rel not in hashes and 0<=size<512*1024**2 and total+size<6*1024**3
        data=reader.read(size)
        assert len(data)==size and digest(data)==h
        dest=target/rel
        dest.parent.mkdir(exist_ok=True,parents=True)
        with dest.open('xb') as f:f.write(data)
        record.update(row)
        hashes[rel]=h
        total+=size
        if len(hashes)%2000==0:print('CLOUD_BUFFER',p,len(hashes),total,flush=True)
    assert all((target/a).exists() for a in allowed)
    def verify(r):assert digest((target/r).read_bytes())==hashes[r],r
    with ThreadPoolExecutor(5) as pool:
        for _ in pool.map(verify,hashes):pass
    check(target,p,short)
    print('CLOUD_HASHES_OK',p,len(hashes),total,flush=True)
    return hashes
def fetch(p,socket,short):
    assert socket.is_socket() and socket.parent.stat().st_mode&0o077==0
    allowed=files(p,short)
    if not short:
        assert shutil.disk_usage(D).free>4*1024**3
        assert not any((D/name).exists() for name in allowed)
    stage=Path(tempfile.mkdtemp(prefix=f'.case_{p}_',dir=D))
    print('Receiving into',stage,flush=True)
    mode='preview' if short else 'completed'
    cmd=['ssh','-T','-S',str(socket),'-o','ControlMaster=no','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',
        '-o','UpdateHostKeys=no','-o','UserKnownHostsFile='+str(D/'config/performance/sdhost'),
        '-o','ConnectTimeout=10','-o','PubkeyAuthentication=no','-o','GSSAPIAuthentication=no',
        '-p','2233','ssh.bj8.bz1.paratera.com',
        f'set -eo pipefail; cd /root/shared-nvme/coursework && .venv/bin/python -u qlk_reference/src/exchange_case.py send {p} {mode} | zstd -T1 -1 -qc']
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as remote:
        with subprocess.Popen(['zstd','-dqc'],stdin=remote.stdout,stdout=subprocess.PIPE) as plain:
            remote.stdout.close()
            hashes=read_stream(plain.stdout,stage,p,short)
            assert plain.wait()==0 and remote.wait()==0
    if short:
        print('Verified remote equivalence file',hashes[allowed[1]])
        for a in allowed:(stage/a).unlink()
        (stage/'config/performance').rmdir()
        (stage/'config').rmdir()
        stage.rmdir()
        print('PREVIEW_CLOUD_LINK_OK')
        return
    assert not any((D/name).exists() for name in allowed)
    with (D/'logs'/f'source{p}_sha256.txt').open('x') as f:
        for name,h in hashes.items():f.write(h+'  '+name+'\n')
    for name in allowed:
        assert (stage/name).exists() and not (D/name).exists()
        (stage/name).rename(D/name)
    check(D,p,False)
    for path in sorted((q for q in stage.rglob('*') if q.is_dir()),key=lambda q:len(q.parts),reverse=True):
        if not any(path.iterdir()):path.rmdir()
    if not any(stage.iterdir()):stage.rmdir()
    print('RECEIVED_ON_PRIMARY',p,len(hashes))
if __name__=='__main__':
    kind=sys.argv[1]
    p=int(sys.argv[2])
    mode=sys.argv[3]
    assert p in (21,23) and mode in ('preview','completed')
    if kind=='send':
        send(p,mode=='preview')
    else:
        assert kind=='fetch' and len(sys.argv)==5
        with (D/'logs'/f'exchange_{p}.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            fetch(p,Path(sys.argv[4]),mode=='preview')
