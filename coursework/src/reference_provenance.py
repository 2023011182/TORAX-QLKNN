"""Summarize actual reference configuration, validation and source provenance."""
import os
os.environ.setdefault('JAX_PLATFORMS','cpu')
import hashlib,json,pickle,subprocess
from pathlib import Path
import numpy as np
ROOT=Path('/root/shared-nvme/coursework')
def summarize():
    d={'status':'in_progress','source_repository':'https://github.com/QuaLiKiz-group/QuaLiKiz',
       'qualikiz_version':'2.8.7','qualikiz_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT/'vendor/QuaLiKiz',text=True).strip(),
       'torax_version':'2.0.0','build':{'compiler':'gfortran via mpifort','NAG':False,'MKL':False,'MPI':True,'threads_per_rank':1,
       'command':'make -j1 HOSTFULL=docker-debian TOOLCHAIN=gcc BUILD=release TUBSCFG_MPI=1 TUBSCFG_MKL=0 QLK_HAVE_NAG=0 QLK_LOCAL_NAG=0 FC=mpifort LINK=mpifort VERBOSE=1'},
       'initial_transient':{'initial_current_MA':3,'initial_density_at_rho_0p9_fGW':1.05,'prescribed_pedestal_density_fGW_at_t0':0.3,'initial_temperature_at_rho_0p9_keV':0.69,'pedestal_temperature_keV':1.0,'explanation':'Initial linear density/temperature profile is inconsistent with the prescribed internal pedestal boundary. This is not an initial-current normalization error. The common initial state is retained in all experiments.'},
       'numerical_configuration':{'n_max_runs':1,'all_calls_full_contour':True,'same_input_cache':True,'MPI_processes':12,'residual_requested_tolerance':1e-4,'physical_time_final_s':80,'anchor_spacing_s':2},
       'differences_from_A':[
         'A is QLKNN10D trained on QuaLiKiz 2.4.0 data; teacher calls the actual QuaLiKiz 2.8.7 Fortran executable.',
         'Direct QuaLiKiz receives current D/T/Ne composition and distinct physical profile/geometry inputs. QLKNN10D represents its original reduced parameterization.',
         'Official TORAX QLKNN10D default collisionality_multiplier=0.25; direct QuaLiKiz uses its official default 1.0.',
         'Official QLKNN ETG electron heat correction factor=1/3; direct QuaLiKiz total electron flux is used without that surrogate-specific factor.',
         'A uses the differentiable Newton solver; the external Fortran teacher uses a separate residual-checked numerical root solver. The numerical studies tested A-Jacobian and real frozen-coefficient preconditioners. No neural prediction is used as a real QuaLiKiz teacher target.',
         'Nominal dt=2 s with accepted numerical substeps if required; complete states retained and exact 2 s anchors available.'],
       'controlled_common_settings':['ITER geometry','initial and boundary profiles','D/T/Ne composition specification','current ramp','heat source power per condition','inner and outer prescribed transport patches','radial grid','transport clipping and spatial smoothing'],
       'interpretation':'Differences include closure version/input physics and numerical integration. Scores cannot be attributed exclusively to neural approximation error.',
       'splits':{'train':[18,20,22],'validation':[19],'test':[17,21,23]},'trajectories':[],'code_sha256':{}}
    for name in ['reference_generate.py','reference_solver.py','reference_solver_newton.py','reference_surrogate_jacobian.py','reference_jfnk.py','reference_pc.py']:
        p=ROOT/'src'/name
        if p.exists():d['code_sha256'][name]=hashlib.sha256(p.read_bytes()).hexdigest()
    rep=ROOT/'results/reference_full_contour_repeatability.json'
    if rep.exists():
        a=json.loads(rep.read_text());d['repeatability_max_scaled_residual_difference']={n:float(max(np.max(np.abs(np.asarray(r['channels'][n]['values'])-a[0]['channels'][n]['values'])) for r in a)) for n in a[0]['channels']}
    for split,powers in [('train',[18,20,22]),('val',[19]),('test',[17,21,23])]:
        for power in powers:
            p=ROOT/'data/reference'/f'ref_{split}_{power}.pkl'
            rec={'split':split,'power_MW':power,'path':str(p),'exists':p.exists()}
            if p.exists():
                r=pickle.load(p.open('rb'));steps=r.get('step_records',[])
                residuals=[s.get('fixed_point_last_update',{}).get('max_scaled_residual',float('nan')) for s in steps]
                rec.update(complete=r.get('complete',False),verified=r.get('verified',False),state_count=len(r['states']),final_t=float(r['states'][-1].t),accepted_steps=len(steps),rejected_steps=len(r.get('rejected_steps',[])),max_accepted_scaled_residual=float(max(residuals)) if residuals else None,total_step_wall_s=sum(s['wall_s'] for s in steps),metadata=r.get('metadata',{}))
            d['trajectories'].append(rec)
    d['pc_calibration']={'acceptance':'pending empirical time-refinement audit; never a strict continuous-PDE-root claim','powers':[20],'horizon_s':2,'files':{}}
    for label in ('coarse','fine'):
        p=ROOT/'data/reference'/f'ref_pc_20_{label}.pkl'
        if p.exists():
            r=pickle.load(p.open('rb'));d['pc_calibration']['files'][label]={'path':str(p),'complete':r.get('complete',False),'verified':r.get('verified',False),'final_t':float(r['states'][-1].t),'steps':len(r.get('step_records',[]))}
    d['status']='complete' if all(r.get('complete') and r.get('verified') for r in d['trajectories']) else 'in_progress'
    p=ROOT/'results/reference_provenance.json';p.write_text(json.dumps(d,indent=2,ensure_ascii=False));return d
if __name__=='__main__':
    d=summarize();print(json.dumps({'status':d['status'],'verified_trajectories':sum(bool(r.get('verified')) for r in d['trajectories'])}))
