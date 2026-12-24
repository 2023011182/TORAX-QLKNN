"""Check all larger-budget replacements against independent fixed-tolerance outputs."""
from pathlib import Path
import hashlib,json,os,sys
import numpy as np
D=Path(os.environ['D'])
fields=['efi_GB','efe_GB','pfe_GB']
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
def load(x):return json.loads(x.read_bytes())
def review_high(p,i):
    r=D/f'results/full{p}'
    candidates=list((r/'quadrature_extended').glob(f'{i}_*/audit.json'))
    assert len(candidates)==1
    f=candidates[0]
    z=f.parent
    a=load(f)
    assert a['index']==i and a['mode']==1 and a['maxpts']==80000000 and a['verification_maxpts']==160000000
    assert a['successful_retry'] and a['same_physical_input'] and a['retained_tolerance'] and not any(a['max_abs_GB'].values())
    assert a['standalone_sha']==sha(D.parent/'vendor/QuaLiKiz/QuaLiKiz')
    for k,h in a['file_sha'].items():assert sha(z/k)==h and Path(k).name==k
    with np.load(r/('call%05d.npz'%i)) as orig,np.load(z/'accepted_flux.npz') as flux:
        assert int(orig['mode'])==1
        for k in fields:
            assert np.array_equal(orig[k][7:24],flux[k])
            assert np.array_equal(flux[k],np.loadtxt(z/(k+'.dat')))
        before=load(z/'input_before.json')
        for n,v in before['scan_dict'].items():assert np.array_equal(v,orig[n][7:24])
        for k,v in zip(('before','intermediate','retry','independent'),(5,20,80,160)):
            x=load(z/f'input_{k}.json')
            assert x['xpoint_base']['meta']['maxpts']==v*1e6
            x['xpoint_base']['meta']['maxpts']=5000000.
            assert x==before
        for k in ['retry','independent']:
            data=(z/(k+'.log')).read_bytes().lower()
            assert not any(w in data for w in [b'error stop',b'warning!',b'exceeds maxeval',b'integral is still not converged',b'hcubature ifail_cub'])
        for j,name in enumerate(a['source_attempts']):
            original=r/'failed_calls'/name/'parameters.json'
            ref=('input_before.json','input_intermediate.json')[j]
            assert sha(original)==sha(z/ref)
    return a['source_attempts'],sha(f)
if __name__=='__main__':
    assert not sys.flags.optimize
    p=int(sys.argv[1])
    assert p in (17,21,23)
    r=D/f'results/full{p}'
    good={load(f)['trial'] for f in r.glob('check_*.json')}
    recorded={load(f)['index'] for f in r.glob('quadrature_extended/*/audit.json')}
    count=0
    with (r/'step_data.jsonl').open() as fp:
        for v in map(json.loads,fp):
            i=v['qlk_end']
            if i in recorded and v['trial'] in good:
                names,h=review_high(p,i)
                print('EXTENDED_AUDIT',p,i,v['branch'],v['t'],'all fluxes exact, identical input other than integration budget',h[:12])
                count+=1
    print('VERIFIED_HIGH_BUDGET',p,count,'accepted,',len(recorded),'total calculated')
