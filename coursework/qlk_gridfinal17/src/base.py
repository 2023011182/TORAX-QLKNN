"""TORAX-2.0 ITER hybrid ramp-up: smooth initial pedestal and real QuaLiKiz."""
from pathlib import Path
import json, os, hashlib, time, subprocess, shutil
import numpy as np
from scipy.interpolate import PchipInterpolator
import reference_generate as rg
from torax._src.solver import fixed_point_method
from absl import app
D = Path(__file__).resolve().parent.parent
QLK = rg.ROOT/'vendor/QuaLiKiz/QuaLiKiz'
def config(power=20, matched=True):
    cfg = rg.make_config(power,2.,1,80.)
    if matched:
        pc = cfg['profile_conditions']
        pc['normalize_n_e'] = False
        grid = np.linspace(0,1,51)
        # Preserve central profiles, smoothly join the imposed top and LCFS values.
        for key, points in [('T_i',[6.,3.05,1.575,1.,.1]),('T_e',[6.,3.05,1.575,1.,.1]),
                            ('n_e',[1.5,1.25,.68,.30,.10])]:
            curve = PchipInterpolator([0,.5,.75,.9,1.],points)
            pc[key] = {'0.0':{str(round(float(x),6)):float(curve(x)) for x in grid}}
    return cfg

def configure():
    rg.jax.config.update('jax_enable_x64',True)
    rg.jax.config.update('jax_disable_jit',True)

def run_qlk(self,qualikiz_plan,n_processes,verbose=False):
    global calls
    meta=qualikiz_plan['xpoint_base']['meta']
    meta.update(simple_mpi_only=True,verbose=False,maxruns=1)
    original=qualikiz_plan['scan_dict']
    mask=(original['rho']>=.25)&(original['rho']<=.95)
    raw={k:v.copy() for k,v in original.items()}
    for k,v in raw.items():
        original[k]=v[mask]
    run=rg.qrun.QuaLiKizRun(parent_dir=self._qlkrun_parentdir.name,
          binaryrelpath=str(QLK),name=self._qlkrun_name,qualikiz_plan=qualikiz_plan,verbose=False)
    root=Path(self._runpath)
    if not root.exists(): run.prepare()
    else: qualikiz_plan.to_json(str(root/'parameters.json'))
    run.generate_input()
    files=['efi_GB','efe_GB','pfe_GB']
    for name in files:
        (root/'output'/f'{name}.dat').unlink(missing_ok=True)
    t0=time.monotonic()
    p=subprocess.run(['mpirun','--bind-to','none','-np','14',str(QLK)],cwd=root,
                     capture_output=True,timeout=180,check=False)
    text=p.stdout+p.stderr
    print('call',calls,'wall',round(time.monotonic()-t0,3),'warnings',text.count(b'maxM'),flush=True)
    outdir=D/'config'/f'probe{calls}'
    outdir.mkdir(exist_ok=True)
    (outdir/'qlk.log').write_bytes(text)
    shutil.copy2(root/'parameters.json',outdir/'parameters.json')
    p.check_returncode()
    for name in files:
        path=root/'output'/f'{name}.dat'
        values=np.loadtxt(path)
        assert len(values)==mask.sum() and np.isfinite(values).all()
        full=np.zeros((len(mask),*values.shape[1:]))
        full[mask]=values
        np.savetxt(path,full)
        raw[name]=full
    np.savez(outdir/'results.npz',**raw)
    calls+=1
calls=0

def main(argv):
    configure()
    rg.qtm.QualikizTransportModel._run_qualikiz=run_qlk
    cfg=config()
    (D/'config'/'matched20.json').write_text(json.dumps(cfg,indent=2))
    state,post,step=rg.prepare_simulation(rg.torax.ToraxConfig.from_dict(cfg))
    print('Ready',state.t,flush=True)
    for name in ('T_i','T_e','n_e'):
        print(name,np.asarray(getattr(state.core_profiles.kinetic,name).value))
    print('tmpdir',flush=True)
    rg.atomic_pickle(D/'config'/'start20.pkl',rg.jax.device_get((state,post)))
    new,post=step(state,post,max_dt=.001)
    print('advanced',new.t)

if __name__=='__main__':app.run(main)
