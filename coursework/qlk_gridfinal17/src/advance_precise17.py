"""Full-contour QuaLiKiz at every distinct state, coupled to TORAX by conservative SBDF2.
Independent coarse/fine advancement. No reconstruction of any target state.
"""
import compare_verified as alg
import pilot as p, sbdf as b, export_checked as ec
from pilot import *
from collections import defaultdict
import math
start=time.monotonic()
env=os.environ
power=float(env.get('MW','20'))
cores=int(env.get('CORES','14'))
limit=float(env.get('STOP','2'))
root=outdir
S0=[(0.002, 5), (0.0032, 2), (0.006, 4), (0.014, 8), (0.02, 4), (0.03, 5), (0.062, 14), (0.076, 5), (0.126, 12), (0.25, 20), (0.32, 8), (0.5, 18), (1.0, 40), (1.5, 32), (2.0, 28)]
S1=[(float(i),int(env.get('NSTEP','40'))) for i in range(4,81,2)]
schedule=S0
if 'SCHEDULE' in env:schedule=json.loads(env['SCHEDULE'])
coarsemult=int(env.get('SCALE','1'))
rlimit=float(env.get('MAXR','2.1'))
assert runs==1
def jaxify(nt):
    return jax.tree.map(jnp.asarray,nt)
def record(rec):
    with open(root/'step_data.jsonl','a') as f:f.write(json.dumps(rec,allow_nan=False,default=float)+'\n')
def one(old,t,branch,tag):
    state,post,H=old[:3]
    b.H=H
    b.metrics.clear()
    h=t-float(state.t)
    if h<=0:raise ValueError((t,state.t))
    before=p.w.count
    new,po=fn(state,post,jnp.asarray(h,dtype=jnp.float64))
    jax.block_until_ready(new)
    jax.effects_barrier()
    stepcheck(new,po,step,t)
    if len(b.metrics)!=1:raise RuntimeError('Missing step diagnostics')
    r,delta,ratio=b.metrics[0]
    x=profiles(new)
    q=np.asarray(new.core_profiles.poloidal_flux.q_face)
    dx=np.max(abs(x/profiles(state)-1.),axis=1)
    hpos=bool(np.isfinite(q).all() and np.min(q)>0 and np.min(x)>0)
    rec=dict(branch=branch,trial=tag,t=t,h=h,res=r,stabilization=delta,ratio=ratio,max_relative_increment=dx.tolist(),axis=(x[:,0]/[1.,1.,1.e19]).tolist(),qlk_begin=before,qlk_end=p.w.count,positive=hpos)
    record(rec)
    if (not hpos or max(r)>1.e-8 or not np.isfinite(r).all() or ratio>rlimit or np.max(dx)>.25):
        raise ArithmeticError(('state check',rec))
    return (new,po,b.new_history,rec)
def evolve(initial,times,branch,tag):
    y=initial
    seq=[]
    for j,t in enumerate(times):
        y=one(y,float(t),branch,tag)
        seq.append(jax.device_get(y))
        if j==0 or j==len(times)-1 or j%10==9:
            print(branch,tag,j+1,len(times),'t=%.7g'%t,'res=%.2g'%max(y[3]['res']),'axis',np.round(y[3]['axis'],4),
                'spectra',p.w.count,'wall %.2f'%(time.monotonic()-start),flush=True)
            rg.atomic_pickle(root/('active_'+branch+'.pkl'),seq)
    return seq
def setup():
    global step,fn
    root.mkdir(exist_ok=True)
    from fresh_precise17 import FreshFlux as CubatureChecked
    perf=D/'config/performance'
    dep=json.loads((perf/'build.json').read_text())
    for fn,digest in dep['sha256'].items():assert ec.sha(Path(fn))==digest
    assert cores==14 and not sys.flags.optimize
    assert 'DRIVER' not in os.environ
    os.environ['DRIVER']=str(perf/'qlk_yield')
    p.w=CubatureChecked(cores)
    pri=[int(f.stem[4:]) for f in root.glob('call*.npz')]
    if pri:p.w.count=max(pri)
    cfg=config(power)
    cfg['transport']['core_transport_models']['qlknn'].update(n_processes=cores,n_max_runs=1)
    cfg['solver'].update(use_fixed_point=False,n_fixed_point_iterations=1,theta_implicit=.5,
           chi_pereverzev=float(env.get('CHI','30')),D_pereverzev=float(env.get('DE','15')))
    cfg['pedestal']['explicit_pedestal']=False
    assert power==17.0
    assert root.name==('full%d'%power)
    if (root/'cfg.json').exists():
        assert json.dumps(json.loads((root/'cfg.json').read_text()),sort_keys=True)==json.dumps(cfg,sort_keys=True)
    ec.save(root/'cfg.json',cfg)
    meta=dict(source='TORAX 2.0.0 + official Fortran QuaLiKiz 2.8.7',driver='qlk_yield',all_spectra_from_scratch=True,
              adaptive_plateau='For small steps below 5.3 ms with unchanged flat-or-decreasing criterion, terminal discrepancy <=0.95% and peak below 0.99%, allow a 1.25x proposal. Actual 1% hard checks, residual and both independent time grids unchanged.',
              radial_parallelism='Same 17 active faces and 16 wavenumbers. Optional interleaved partition over idle cloud workers, recompute full on communication error, flags, first partition and each 64th partition. See radial_work.jsonl.',
              mpi_dispatch='Fortran PMPI_Test releases the dispatcher CPU after 14 unsuccessful polls. Original 14-rank physics library and input parameters.',
              step_planning='Dyadic check intervals from 1/16 s up to 2 s. The minimum aligns every checkpoint with a six-significant-digit filename. Ratio up to 1.5, same strict 1% comparison and 1e-8 residual.',
              actual_executable=ec.sha(perf/'qlk_yield'),
              scheme='variable-step stabilized IMEX BDF2 with implicit mass, step 1 stabilized IMEX Euler',
              theta_note='theta=0.5 asks TORAX for the full old-time discrete coefficients. Actual integration is in sbdf.py.',
              names=['T_i','T_e','psi','n_e'],tolerance_linearized_mass_solve=1.e-8,
              time_validation='volume weighted relative RMS T_i, T_e, n_e vs independent half step',
              contour_period=1,power_MW=power,cap_dt=env.get('CAP_DT'),hold_until=env.get('HOLD_UNTIL'),startup_schedule=schedule,adaptive='post-startup accepted-error controller, independently advanced paired branches, thresholds unchanged',physical_seconds=80,coarse_multiplier=coarsemult,cores=cores,
              code={s:ec.sha(D/'src'/s) for s in ['base.py','sbdf.py','worker.py','compare_verified.py','advance_series.py','advance_retry.py','advance_paced.py','power_sweep_paced.py','advance17.py','power_sweep17.py','single17.py','shared17.py','links17.py','partner17.py',
              '../config/performance/partition17_test.json','../config/performance/test_switch17.json','../config/performance/validate_17.py','../config/performance/test_switch17.py','../config/performance/freeze17.py','../config/performance/align17.py','../config/performance/bound_intervals.py','advance_precise17.py','power_sweep_precise17.py','single_precise17.py','../config/performance/restore_growth.py','../config/performance/restore17.py','../config/performance/advance17_planner_original.txt','cross_power_paced.py',
              '../config/performance/qlk_yield','../config/performance/yield_idle.f90',
              '../config/performance/build_yield.py','../config/performance/build.json',
              '../config/performance/timing_qlk_yield.json','retry_cubature.py','guard_cubature.py','qlk_repeat','qlk_repeat.f90']},
              geometry=ec.sha(Path(cfg['geometry']['geometry_file'])),
              qlk_library=ec.sha(QLK.parent/'lib/libQLK-gcc-release-default-mpi.a'))
    ec.save(root/('protocol_%d.json'%p.w.count),meta)
    assert os.environ['DRIVER']==str(perf/'qlk_yield')
    rg.qtm.QualikizTransportModel._run_qualikiz=alg.realflux
    jax.config.update('jax_disable_jit',False)
    init,post,step=rg.prepare_simulation(rg.torax.ToraxConfig.from_dict(cfg))
    fn=jax.jit(lambda x,y,h:step(x,y,max_dt=h))
    if (root/'resume.pkl').exists():
        q=ec.read(root/'resume.pkl')
        return q['coarse'],q['fine'],float(q['t'])
    zero=jax.device_get((init,post,None,None))
    rg.atomic_pickle(root/'initial.pkl',zero)
    return zero,zero,0.

_initialize=setup
def setup():
    assert root.name=='full17' and not (ec.D/'config/performance/use_peer_for_17.json').exists()
    assert p.outdir==root and not sys.flags.optimize
    known={z.name: z.stat().st_mtime_ns for z in root.glob('protocol_*.json')}
    result=_initialize()
    new=[z for z in root.glob('protocol_*.json') if z.name not in known or known[z.name]!=z.stat().st_mtime_ns]
    assert len(new)==1
    z=new[0]
    obj=json.loads(z.read_text())
    obj.update(driver='QuaLiKiz',actual_executable=p.w.binary,
               mpi_dispatch='14 MPI ranks, unmodified executable in a new process per call',
               radial_parallelism='One 17 face scan, all 16 wavenumbers. No interleaving or distribution.',
               quadrature_limit='20M, if exhausted recompute at 160M and compare with independent 320M at identical precision.')
    obj['code']['fresh_precise17.py']=p.w.version
    obj['code']['../config/performance/build_fresh17.py']=ec.sha(ec.D/'config/performance/build_fresh17.py')
    ec.save(z,obj)
    print('OFFICIAL_FRESH_PROTOCOL',z.name,p.w.binary[:16],flush=True)
    return result
def run(argv):
    coarse,fine,last=setup()
    print('START',power,last,limit,'runs',runs,'cores',cores,flush=True)
    while last<limit-1.e-9:
        if last<2.-1.e-9:
            target,count=next((t,n) for t,n in schedule if t>last+1.e-9)
            count*=coarsemult
        else:
            a=json.loads((root/f'check_{last:g}.json').read_text())
            prev=a['dt']
            err=max(a['maxdiff'])
            end=max(a['endpoint'])
            # Control the proposals using only the last two verified intervals
            # of this run. Every proposed time is tested on paired physical solves.
            old_ch=json.loads((root/f"check_{a['t0']:g}.json").read_text())
            old_err=max(.00005,max(old_ch['endpoint']))
            err_bar=max(.00005,.4*err+.6*end)
            gain=min(1.33,max(.8,(.0062/err_bar)**.46*(old_err/err_bar)**.08))
            if err<.00865 and end<=.008 and end<=1.025*old_err and prev<=.024:
                gain=max(gain,1.)
            if end>=.009:gain=min(gain,.75)
            if .94<=gain<1.07:gain=1.
            # A small, persistent propagated h vs h/2 offset can freeze a PI controller.
            # Permit provisional, bounded growth only when the last error is flat or declining.
            if prev<.0053 and err<0.0099 and end<=0.0095 and end<=1.01*old_err:
                gain=max(gain,1.25)
            proposal=min(.20,prev*gain)
            if 'FIRST_DT' in env and abs(last-float(env.get('FIRST_T','-1')))<1.e-9:
                proposal=float(env['FIRST_DT'])
            if last<float(env.get('HOLD_UNTIL','0'))-1.e-9:
                proposal=min(proposal,float(env['CAP_DT']))
            # Short, dyadically aligned verification intervals bound lost work on rejection.
            width=next((w for w in (2.,1.,.5,.25,.125) if w/proposal<=13.5),.0625)
            target=min(limit,round((math.floor((last+1.e-8)/width)+1)*width,8))
            count=max(1,round((target-last)/proposal))
        if target>limit+1.e-9:break
        if coarse[2] is not None:
            mincount=int(np.ceil((target-last)/(float(coarse[2][3])*1.5)-1.e-8))
            count=max(count,mincount)
        print('PLAN',last,target,count,'dt',float(target-last)/count,flush=True)
        for attempt in range(int(env.get('TRIALS','3'))):
            tag='%g_%d_%d'%(target,count,p.w.count)
            tc=np.linspace(last,target,count+1)[1:]
            tf=np.linspace(last,target,count*2+1)[1:]
            try:
                x,y=coarse,fine
                xs,ys=[],[]
                for m,t in enumerate(tc):
                    x=one(x,float(t),'base',tag)
                    xs.append(jax.device_get(x))
                    for t2 in tf[2*m:2*m+2]:
                        y=one(y,float(t2),'half',tag)
                        ys.append(jax.device_get(y))
                    err_now=alg.diff(x[0],y[0])
                    if m==0 or m%5==4 or m==len(tc)-1 or np.max(err_now)>=.01:
                        print('PAIR',tag,m+1,len(tc),'t=%.7g'%t,'err%',np.round(err_now*100,5),
                            'axis',np.round(y[3]['axis'],4),'spectra',p.w.count,'wall %.2f'%(time.monotonic()-start),flush=True)
                        rg.atomic_pickle(root/'active_pair.pkl',dict(base=xs,half=ys))
                    if np.max(err_now)>=.01:break
            except ArithmeticError as exc:
                print('RETRY',str(exc)[:420],flush=True)
                count*=2
                continue
            scores=np.stack([alg.diff(x[0],y[0]) for x,y in zip(xs,ys[1::2])])
            st=dict(t0=last,t=target,dt=(target-last)/count,base=count,half=count*2,maxdiff=scores.max(axis=0).tolist(),endpoint=scores[-1].tolist(),
                    checked_through_s=float(xs[-1][0].t),maxres=max(max(x[3]['res']) for x in xs+ys),passed=bool(len(xs)==count and np.max(scores)<.01),trial=tag)
            print('AUDIT',st,flush=True)
            ec.save(root/f'audit_trial_{tag}.json',st)
            if st['passed']:break
            rg.atomic_pickle(root/f'diagnostic_{tag}.pkl',dict(base=xs,half=ys))
            count=int(math.ceil(count*(1.5 if np.max(scores)<.013 else 2.)))
        else:
            raise RuntimeError(('refinement required',last,target))
        ec.save(root/f'check_{target:g}.json',st)
        rg.atomic_pickle(root/f'interval_{target:g}.pkl',dict(base=xs,half=ys))
        last=float(target)
        coarse=xs[-1]
        fine=ys[-1]
        rg.atomic_pickle(root/'resume.pkl',dict(t=last,coarse=coarse,fine=fine))
    print('FINISHED',last,flush=True)
    p.w.close()
if __name__=='__main__':app.run(run)
