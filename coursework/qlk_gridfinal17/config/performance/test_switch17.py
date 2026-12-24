"""End-to-end comparison with archived unsplit spectra. Isolate the test completely from ongoing production state."""
from links17 import *
import shared17 as sh
import tempfile
from contextlib import closing
os.environ['CASE']='full17'
os.environ['DRIVER']=str(exe)
bridge=Path(sys.argv[1])
peers=[dict(site=23,socket=str(bridge/'sd')),dict(site=21,socket=str(bridge/'sd2'))]
raw=QuaLiKizPlan.from_json(str(next((D/'results/full19/failed_calls').glob('3169_*/parameters.json'))))
s=split(raw,2)
assert [len(a['rho']) for a in s]==[9,8]
print('MATCHED TORAX PLAN')
sh.Links=lambda peers:Links(peers,test=True)
with tempfile.TemporaryDirectory(dir='/dev/shm') as td:
    sh.cfg=Path(td)/'config/performance'
    sh.cfg.mkdir(parents=True)
    (Path(td)/'results').mkdir()
    with closing(sh.SharedFlux(14)) as w:
        w.count=210
        for j,(how,p,i) in enumerate([('solo',20,545),('triple',20,7273),('repeat_triple',19,7350),('dual',19,7700),('link_unavailable',20,545)],211):
            if how=='triple': w.gate.write_text(json.dumps(dict(power=17,peers=peers)))
            if how=='dual': w.gate.write_text(json.dumps(dict(power=17,peers=peers[:1])))
            if how=='link_unavailable':w.gate.write_text(json.dumps(dict(power=17,peers=[dict(site=21,socket=str(Path(td)/'socket_not_present'))])))
            with np.load(D/'results'/f'full{p}'/('call%05d.npz'%i)) as data:
                q=build({k:data[k][7:24] for k in json.loads(template.read_text())['scan_dict']},17)
                res=w.evaluate(q,1)
                diff=[float(np.max(abs(res[f]-data[f][7:24]))) for f in files]
                print("check",w.count,j,w.mode,diff,flush=True)
                assert w.count==j and w.mode==1 and max(diff)==0.
                print(j,how,diff)
        evid=[json.loads(x) for x in w.fp.read_text().splitlines()]
        print([e['event'] for e in evid])
        assert [e['event'] for e in evid]==['complete_local','begin','complete_local','control','split','begin','complete_local','control','link_error','complete_local']
        assert all((not any(e['flags']) and max(e.get('comparison',[0]))==0.) for e in evid if 'flags' in e)
        with (cfg/'test_switch17.json').open('x') as f:
            json.dump(dict(ok=True,source=sha(Path(sh.__file__)),tests=evid),f,indent=1)
print('SWITCH_VERIFIED')
