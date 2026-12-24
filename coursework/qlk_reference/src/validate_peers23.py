"""Verify exact paired evaluation of four previously accepted 23 MW states."""
from sd_pair import *
from export_checked import read
assert not sys.flags.optimize
tag=sys.argv[1]
d=folder(tag)
r=D/'results/full23'
os.environ['DRIVER']=str(exe)
link=Links([dict(site=21,channel=tag)],test=True)
tests=[]
try:
    for i,t in enumerate([2.,6.,20.,26.5],1):
        tkey='%g'%t
        assert json.loads((r/f'check_{tkey}.json').read_text())['passed']
        rec=read(r/f'interval_{tkey}.pkl')['half'][-1]
        assert float(rec[0].t)==t
        idx=rec[3]['qlk_end']
        f=r/('call%05d.npz'%idx)
        with np.load(f) as a:
            assert int(a['mode'])==1
            scan=QuaLiKizPlan.from_json(str(template))['scan_dict']
            q=build({k:a[k][7:24] for k in scan},17)
            out,row=link.work(q,i)
            assert not any(row['flags'])
            diff=[float(np.max(abs(out[k]-a[k][7:24]))) for k in files]
            assert all(v==0 for v in diff)
            row.update(t=t,spectrum=idx,source=sha(f),comparison=diff)
            tests.append(row)
            print('PEER_EXACT',t,idx,diff,round(row['wall'],2),flush=True)
finally:
    link.close()
assert len(tests)==4
submit(d/'verification.json',dict(version=meta(),pair=sha(D/'src/sd_pair.py'),audit=sha(Path(__file__)),tests=tests))
print('PEER_VALIDATED',tag,flush=True)
