"""Validate a completed prefix of an unnecessarily long fixed-step batch.
Only complete, independently solved h,h/2 pairs. The checkpoint retains both full histories.
"""
import os,sys,time,select,shutil,json,pickle,hashlib,math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from export_checked import D,save,read,sha
from trace_lineage import state_flux,xmat
from compare_verified import diff
from reference_generate import atomic_pickle
assert not sys.flags.optimize and len(sys.argv)==3
mw=int(sys.argv[1])
action=sys.argv[2]
assert mw in (21,23) and action in ('inspect','checkpoint')
manager,pid,t0,target,num,tag={
 23:(4160,5418,20.4375,22.,578,'22_578_2641'),
 21:(2746,4497,18.5625,20.,332,'20_332_2563')}[mw]
root=D/'results'/f'full{mw}'
src=D/'src'
logs=D/'logs'
log=logs/f'full{mw}.log'
parent=logs/f'sweep{mw}.log'
prior=root/'resume.pkl'
active=root/'active_pair.pkl'
def proc(i):return Path('/proc')/str(i)
def cmd(i):return (proc(i)/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
def checkprocess():
    assert cmd(pid)[1:]==['-u',str(src/'advance_paced.py')]
    assert int((proc(pid)/'stat').read_text().split()[3])==manager
    assert f'CASE=full{mw}'.encode() in (proc(pid)/'environ').read_bytes().split(b'\0')
    assert (proc(pid)/'fd/1').resolve()==log
    assert cmd(manager)[1:4]==['-u',str(src/('adopt_one.py' if mw==23 else 'single_case.py')),str(mw)]
    assert (proc(manager)/'fd/1').resolve()==parent
    assert read(prior)['t']==t0
    assert not (root/('audit_trial_'+tag+'.json')).exists()
    assert sha(src/'advance_paced_sd2.py')=='ac99f0d75ca0ca900a576be17a673ae133985eb63b179ebdd6e8e265f5006aba'
    txt=log.read_text().strip().splitlines()[-1]
    assert txt.startswith('PAIR '+tag+' '),txt
def ended(fd,ms=0):
    poll=select.poll()
    poll.register(fd,select.POLLIN)
    return bool(poll.poll(ms))
def verify():
    rst=read(prior)
    buf=active.read_bytes()
    v=pickle.loads(buf)
    a,b=v['base'],v['half']
    n=len(a)
    assert len(b)==2*n and 50<=n<num-14 and all(x[3]['trial']==tag for x in a+b)
    h=(target-t0)/num
    plan=np.linspace(t0,target,num+1)[1:]
    fine=np.linspace(t0,target,num*2+1)[1:]
    assert all(float(x[0].t)==t for x,t in zip(a,plan[:n]))
    assert all(float(x[0].t)==t for x,t in zip(b,fine[:2*n]))
    z=np.stack([diff(x[0],y[0]) for x,y in zip(a,b[1::2])])
    assert z.shape==(n,3) and np.isfinite(z).all() and np.max(z)<.01
    # Keep the default file-key convention. The archived double-precision time, never its label, is used.
    m=next(j for j in range(n,n-10,-1) if float('%g'%plan[j-1])<=plan[j-1] and
        math.ceil(float(plan[j-1])*16)/16-float(plan[j-1])>0.001)
    t=float(plan[m-1])
    assert t==float(b[2*m-1][0].t)
    assert not (root/f'interval_{t:g}.pkl').exists() and not (root/f'check_{t:g}.json').exists()
    xs,ys=a[:m],b[:2*m]
    jobs=[]
    for branch,w,previous,dt in [('base',xs,rst['coarse'],h),('half',ys,rst['fine'],h/2)]:
        for x in w:
            r=x[3]
            assert r['branch']==branch and r['positive'] and r['trial']==tag
            assert abs(float(x[0].t)-float(previous[0].t)-dt)<1e-11
            assert abs(float(x[0].dt)-dt)<1e-11 and abs(float(x[2][-1])-dt)<1e-11
            assert np.max(abs(np.asarray(x[2][0])-xmat(previous[0])))<1e-10
            assert r['qlk_end']>r['qlk_begin'] and max(r['res'])<=1.e-8 and max(r['max_relative_increment'])<=.25
            jobs.append((root,r['qlk_end'],x[0]))
            previous=x
    assert len(set(k for r,k,state in jobs))==3*m
    with ThreadPoolExecutor(4) as pool:
        for delta,flux in pool.map(state_flux,jobs):
            assert np.isfinite(flux).all() and np.max(delta)<1e-10
    q=z[:m]
    rec=dict(t0=t0,t=t,dt=(t-t0)/m,base=m,half=2*m,maxdiff=q.max(axis=0).tolist(),endpoint=q[-1].tolist(),
      checked_through_s=t,maxres=max(max(x[3]['res']) for x in xs+ys),passed=True,trial=tag,
      planned_target_s=target,planned_coarse_steps=num,verified_original_pairs=n,
      completed_prefix=True,all_inputs_checked=True,source_sha256=hashlib.sha256(buf).hexdigest(),
      verified_by=sha(Path(__file__)))
    assert abs(rec['dt']-h)<1e-12 and rec['t']<target
    print('AUDITED',mw,'checked',n,'retained',m,'solved t',t,'error %',np.round(q.max(axis=0)*100,5),'rhs matches',len(jobs),'res',rec['maxres'],flush=True)
    return buf,rec,dict(base=xs,half=ys),dict(t=t,coarse=xs[-1],fine=ys[-1])
def stage(buf,rec,pairs,rst):
    t=rec['t']
    store=root/'window_change'/tag
    store.mkdir(exist_ok=False,parents=True)
    (store/'original_active.pkl').write_bytes(buf)
    shutil.copy2(prior,store/'previous_resume.pkl')
    assert sha(store/'previous_resume.pkl')==sha(prior)
    save(store/'accepted.json',rec)
    atomic_pickle(store/'accepted.pkl',pairs)
    atomic_pickle(store/'resume.pkl',rst)
    assert sha(store/'original_active.pkl')==rec['source_sha256']
    z=read(store/'resume.pkl')
    assert z['t']==t and float(z['coarse'][0].t)==t==float(z['fine'][0].t)
    assert json.loads((store/'accepted.json').read_text())==rec
    assert len(read(store/'accepted.pkl')['half'])==2*rec['base']
    return store

if __name__=='__main__':
    checkprocess()
    buf,rec,pairs,rst=verify()
    checkprocess()
    if action=='inspect':
        print('CAN_RESUME_FROM_SOLVED_PAIRS',mw,flush=True)
    else:
        store=stage(buf,rec,pairs,rst)
        print('CHECKPOINT_BACKED_UP',store,flush=True)
