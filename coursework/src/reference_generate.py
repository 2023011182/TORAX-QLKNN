# Copyright 2026. Licensed under Apache License 2.0.
"""Generate independent TORAX + QuaLiKiz reference trajectories on the cloud."""
import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ['JAX_ENABLE_X64'] = 'true'
os.environ['TORAX_COMPILATION_ENABLED'] = 'False'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMPI_ALLOW_RUN_AS_ROOT'] = '1'
os.environ['OMPI_ALLOW_RUN_AS_ROOT_CONFIRM'] = '1'
os.environ['TORAX_QLK_EXEC_PATH'] = '/root/shared-nvme/coursework/vendor/QuaLiKiz/QuaLiKiz'
import argparse
from collections import OrderedDict
import dataclasses
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import subprocess
import time
from absl import app
import jax
import jax.numpy as jnp
import numpy as np
import torax
from torax._src.orchestration.run_simulation import prepare_simulation
from torax._src.orchestration.sim_error import SimError
from torax._src.transport_model import qualikiz_transport_model as qtm
from qualikiz_tools.qualikiz_io import qualikizrun as qrun
ROOT = Path('/root/shared-nvme/coursework')
CALLS = []
EXACT_CACHE=OrderedDict()
BINARY_SHA256=hashlib.sha256(Path(os.environ['TORAX_QLK_EXEC_PATH']).read_bytes()).hexdigest()
ACTIVE = {}
FP_DIAGNOSTICS = []
ADAPTIVE = os.environ.get('REFERENCE_ADAPTIVE') == '1'
import reference_solver

def atomic_pickle(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('wb') as fh:
        pickle.dump(value, fh, protocol=5)
    tmp.replace(path)

def checked_run(self, qualikiz_plan, n_processes, verbose=False):
    """Use official input writer with return-code checks and timing."""
    qualikiz_plan['xpoint_base']['meta']['simple_mpi_only'] = True
    plan_hash=hashlib.sha256((BINARY_SHA256+json.dumps(qualikiz_plan,sort_keys=True,default=lambda v:np.asarray(v).tolist())).encode()).hexdigest()
    previous_hash=getattr(self,'_reference_last_plan_hash',None)
    if os.environ.get('REFERENCE_NO_CACHE')!='1' and previous_hash==plan_hash and all((Path(self._runpath)/'output'/n).exists() for n in ('efi_GB.dat','efe_GB.dat','pfe_GB.dat')):
        print('QLK_CACHE_HIT '+plan_hash,flush=True)
        return
    self._reference_last_plan_hash=None
    run = qrun.QuaLiKizRun(parent_dir=self._qlkrun_parentdir.name,
                          binaryrelpath=os.environ['TORAX_QLK_EXEC_PATH'],
                          name=self._qlkrun_name, qualikiz_plan=qualikiz_plan, verbose=False)
    if not os.path.exists(self._runpath):
        run.prepare()
    else:
        qualikiz_plan.to_json(os.path.join(self._runpath, 'parameters.json'))
    run.generate_input()
    if os.environ.get('REFERENCE_NO_CACHE')!='1' and plan_hash in EXACT_CACHE:
        cached=EXACT_CACHE[plan_hash]
        for n,b in cached['files'].items():(Path(self._runpath)/'output'/n).write_bytes(b)
        EXACT_CACHE.move_to_end(plan_hash)
        self._reference_last_plan_hash=plan_hash
        self._reference_last_flux={n:np.loadtxt(Path(self._runpath)/'output'/n) for n in cached['files']}
        print('QLK_EXACT_CACHE_HIT '+json.dumps(dict(input_sha256=plan_hash,origin=cached['origin'])),flush=True)
        return
    started = time.monotonic()
    process = subprocess.run(['mpirun', '--bind-to', 'none', '-np', str(n_processes),
                              os.environ['TORAX_QLK_EXEC_PATH']],
                             cwd=self._runpath, capture_output=True, text=True,
                             timeout=1800, check=False)
    record = dict(process_id=os.getpid(), timestamp=time.time(), power_MW=ACTIVE.get('power_MW'), target_t=ACTIVE.get('target_t'),
                  call=len(CALLS), wall_s=time.monotonic()-started, returncode=process.returncode)
    CALLS.append(record)
    trace_dir=ROOT/'logs/qualikiz_calls'
    trace_dir.mkdir(exist_ok=True)
    (trace_dir/f'{os.getpid()}_{len(CALLS)-1:06d}.log').write_text(process.stdout+'\nSTDERR:\n'+process.stderr)
    with (ROOT/'logs/reference_calls.jsonl').open('a') as fh:
        fh.write(json.dumps(record)+'\n')
    if process.returncode:
        raise RuntimeError('QuaLiKiz failed: '+process.stderr[-4000:]+process.stdout[-4000:])
    for name in ('efi_GB.dat','efe_GB.dat','pfe_GB.dat'):
        out = Path(self._runpath)/'output'/name
        if not out.exists() or out.stat().st_mtime < time.time()-record['wall_s']-15:
            raise RuntimeError('Missing or stale QuaLiKiz output: '+str(out))
    if len(CALLS) == 1:
        shutil.copy2(Path(self._runpath)/'parameters.json', ROOT/'configs/reference/first_qualikiz_parameters.json')
        shutil.copy2(Path(self._runpath)/'parameters.json', ROOT/'configs/reference'/f'first_qualikiz_parameters_{os.getpid()}.json')
        (ROOT/'logs/reference_first_qualikiz_stdout.txt').write_text(process.stdout)
    flux={n:np.loadtxt(Path(self._runpath)/'output'/n) for n in ('efi_GB.dat','efe_GB.dat','pfe_GB.dat')}
    if previous_hash==plan_hash and hasattr(self,'_reference_last_flux'):
        repeat=dict(process_id=os.getpid(),input_sha256=plan_hash,call=len(CALLS)-1,max_flux_diff={n:float(np.max(np.abs(flux[n]-self._reference_last_flux[n]))) for n in flux})
        with (ROOT/'logs/reference_repeatability.jsonl').open('a') as fh:fh.write(json.dumps(repeat)+'\n')
        print('QLK_REPEATABILITY '+json.dumps(repeat),flush=True)
    if int(qualikiz_plan['xpoint_base']['meta']['maxruns'])==1:
        EXACT_CACHE[plan_hash]={'files':{n:(Path(self._runpath)/'output'/n).read_bytes() for n in flux},'origin':{'process_id':os.getpid(),'call':len(CALLS)-1}}
        EXACT_CACHE.move_to_end(plan_hash)
        while len(EXACT_CACHE)>4096:EXACT_CACHE.popitem(last=False)
    self._reference_last_flux=flux
    self._reference_last_plan_hash=plan_hash
    print('QLK_CALL '+json.dumps(record), flush=True)

def make_config(power, dt, n_fixed, t_final):
    cfg = json.loads((ROOT/'configs/baseline.json').read_text())
    cfg['geometry']['geometry_file'] = str(ROOT/'vendor/iterhybrid.mat2cols')
    cfg['sources']['generic_heat']['P_total'] = power*1e6
    models = cfg['transport']['core_transport_models']
    original = models.pop('qlknn')
    models['qlknn'] = {k: original[k] for k in ('rho_min','rho_max','DV_effective','avoid_big_negative_s','An_min') if k in original}
    models['qlknn'].update(model_name='qualikiz', n_processes=12, n_max_runs=1)
    cfg['solver'] = {k:cfg['solver'][k] for k in ('chi_pereverzev','D_pereverzev','use_pereverzev') if k in cfg['solver']}
    cfg['solver'].update(solver_type='linear',use_fixed_point=True,n_fixed_point_iterations=n_fixed,
                         fixed_point_termination_criterion='max_iterations')
    cfg['time_step_calculator'].update(dt=dt,t_final=t_final)
    return cfg

def run_case(power, split, dt=2.0, n_fixed=5, t_final=80.0):
    ACTIVE.update(power_MW=power,target_t=0.0)
    suffix = '' if ADAPTIVE and t_final==80.0 else f'_dt{dt:g}_fp{n_fixed}_t{t_final:g}'
    if t_final!=80:suffix+=os.environ.get('REFERENCE_RUN_TAG','')
    path = ROOT/'data/reference'/f'ref_{split}_{power:g}{suffix}.pkl'
    cfg_dict = make_config(power,dt,n_fixed,t_final)
    cfg_path = ROOT/'configs/reference'/f'ref_{split}_{power:g}{suffix}.json'
    cfg_path.write_text(json.dumps(cfg_dict,indent=2))
    metadata = dict(reference_model='QuaLiKiz',version='2.8.7',process_id=os.getpid(),preconditioner=os.environ.get('REFERENCE_PRECONDITIONER','surrogate'),
                    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT/'vendor/QuaLiKiz',text=True).strip(),
                    torax_version='2.0.0', solver=os.environ.get('REFERENCE_SOLVER','true_residual_preconditioned_anderson') if ADAPTIVE else 'linear_fixed_point',fixed_point_iterations=n_fixed,
                    dt_nominal=dt,initial_dt=float(os.environ.get('REFERENCE_INITIAL_DT','0.01')),minimum_dt=float(os.environ.get('REFERENCE_MIN_DT','0.0001')),source='real_external_Fortran_QuaLiKiz',newton_residual_certified=ADAPTIVE, residual_tolerance=1e-4 if ADAPTIVE else None,
                    caveat='QuaLiKiz 2.8.7 physics/input species differ from original QLKNN10D v2.4.0 training data.',
                    numerical_solver_sha256=hashlib.sha256((ROOT/'src/reference_solver_newton.py').read_bytes()).hexdigest() if os.environ.get('REFERENCE_SOLVER')=='surrogate_newton' else hashlib.sha256((ROOT/'src/reference_solver.py').read_bytes()).hexdigest(),
                    config_sha256=hashlib.sha256(cfg_path.read_bytes()).hexdigest(),split=split)
    cfg = torax.ToraxConfig.from_dict(cfg_dict)
    started=time.monotonic()
    if path.exists():
        result=pickle.load(path.open('rb'))
        if result.get('complete'):
            print('ALREADY_COMPLETE '+str(path),flush=True)
            return
        state,post,step = prepare_simulation(cfg)
        result['metadata'].setdefault('resumed_processes',[]).append({'process_id':os.getpid(),'source_sha256':metadata['numerical_solver_sha256']})
        state=jax.tree.map(jnp.asarray,result['states'][-1])
        post=jax.tree.map(jnp.asarray,result['posts'][-1])
    else:
        state,post,step = prepare_simulation(cfg)
        result={'states':[jax.device_get(state)],'posts':[jax.device_get(post)],
                'power_MW':float(power),'metadata':metadata,'complete':False,'verified':False,'step_records':[],'rejected_steps':[]}
        atomic_pickle(path,result)
    dt_cap=min(dt,float(os.environ.get('REFERENCE_INITIAL_DT','0.01'))) if float(state.t)==0 else dt
    while float(state.t) < t_final-1e-8:
        target=min((np.floor((float(state.t)+1e-8)/2)+1)*2,t_final) if ADAPTIVE else min(float(state.t)+dt,t_final)
        ACTIVE['target_t']=target
        t0=time.monotonic()
        attempt_dt=min(dt_cap,target-float(state.t))
        ACTIVE.update(target_t=float(state.t)+attempt_dt,anchor_target_t=target)
        calls_before=len(CALLS)
        try:
            state,post = step(state,post,max_dt=attempt_dt)
        except reference_solver.ReferenceConvergenceError:
            failure=dict(t=float(state.t),attempt_dt=attempt_dt,
                         diagnostic=reference_solver.DIAGNOSTICS[-1],wall_s=time.monotonic()-t0,qualikiz_calls=len(CALLS)-calls_before,qualikiz_wall_s=sum(c['wall_s'] for c in CALLS[calls_before:]))
            result['rejected_steps'].append(failure)
            atomic_pickle(path,result)
            print('REF_REJECT '+json.dumps(failure),flush=True)
            dt_cap=attempt_dt/2
            if dt_cap < float(os.environ.get('REFERENCE_MIN_DT','0.0001')):
                raise RuntimeError('Reference could not meet PDE residual tolerance above minimum dt')
            continue
        state,post=jax.device_get((state,post))
        error=step.check_for_errors(state,post)
        if float(state.dt) <= 0:
            raise RuntimeError('Non-positive reference timestep')
        record=dict(process_id=os.getpid(),t=float(state.t),dt=float(state.dt),wall_s=time.monotonic()-t0,
                    qualikiz_calls=len(CALLS)-calls_before,qualikiz_wall_s=sum(c['wall_s'] for c in CALLS[calls_before:]),
                    error=str(error),solver_error=int(state.solver_numeric_outputs.solver_error_state),
                    inner_solver_iterations=int(state.solver_numeric_outputs.inner_solver_iterations),
                    outer_solver_iterations=int(state.solver_numeric_outputs.outer_solver_iterations))
        record['fixed_point_last_update'] = reference_solver.DIAGNOSTICS[-1] if ADAPTIVE else FP_DIAGNOSTICS[-1] if FP_DIAGNOSTICS else None
        if ADAPTIVE and reference_solver.DIAGNOSTICS[-1]['iterations']<=8:
            dt_cap=min(dt,dt_cap*2)
        result['step_records'].append(record)
        if error != SimError.NO_ERROR:
            result['failure']=record
            atomic_pickle(path,result)
            raise RuntimeError('Reference state failed '+json.dumps(record))
        result['states'].append(state)
        result['posts'].append(post)
        result['complete']=float(state.t)>=t_final-1e-8
        result['verified']=bool(ADAPTIVE and result['complete'] and all(r['fixed_point_last_update']['converged'] for r in result['step_records']))
        result['wall_s']=time.monotonic()-started
        atomic_pickle(path,result)
        print('REF_STEP '+json.dumps(record),flush=True)
    print('REF_COMPLETE '+str(path)+' wall_s='+str(result['wall_s']),flush=True)
    import reference_provenance
    reference_provenance.summarize()

def main(argv):
    del argv
    parser=argparse.ArgumentParser()
    parser.add_argument('--powers',default='20,18,22,19,17,21,23')
    parser.add_argument('--dt',type=float,default=2.0)
    parser.add_argument('--n-fixed',type=int,default=19)
    parser.add_argument('--t-final',type=float,default=80.0)
    args=parser.parse_args(os.environ.get('REFERENCE_ARGS','').split())
    jax.config.update('jax_enable_x64',True)
    jax.config.update('jax_disable_jit',True)
    qtm.QualikizTransportModel._run_qualikiz=checked_run
    from torax._src.solver import jax_fixed_point
    original_fixed_point = jax_fixed_point.fixed_point
    def diagnostic_fixed_point(func, x0, *args, **kwargs):
        updates = []
        def measured(x, *fargs):
            y = func(x, *fargs)
            rel = []
            for a,b in zip(x,y):
                av,bv = np.asarray(a.value),np.asarray(b.value)
                rel.append(float(np.linalg.norm(bv-av)/max(np.linalg.norm(bv),1e-30)))
            updates.append(rel)
            return y
        out = original_fixed_point(measured, x0, *args, **kwargs)
        FP_DIAGNOSTICS.append(dict(iterations=len(updates),relative_update_by_evolving_variable=updates[-1],all_updates=updates))
        return out
    jax_fixed_point.fixed_point=diagnostic_fixed_point
    old_extract=qtm.QualikizTransportModel._extract_run_data
    def extract(self,*a,**kw):
        out=old_extract(self,*a,**kw)
        if not hasattr(out, 'v_heat_face_ion'):
            return out
        zeros=np.zeros_like(out.chi_face_ion)
        return dataclasses.replace(out,v_heat_face_ion=zeros if out.v_heat_face_ion is None else out.v_heat_face_ion,
                                    v_heat_face_el=zeros if out.v_heat_face_el is None else out.v_heat_face_el)
    qtm.QualikizTransportModel._extract_run_data=extract
    if ADAPTIVE:
        reference_solver.install()
    for power in map(float,args.powers.split(',')):
        split='train' if power in (18,20,22) else 'val' if power==19 else 'test'
        run_case(power,split,args.dt,args.n_fixed,args.t_final)

if __name__=='__main__':
    app.run(main)
