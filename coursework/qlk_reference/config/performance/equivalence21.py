"""Verify model and fluxes on the additional site using exact stored inputs."""
from retry_cubature import RetryChecked
from worker import *
from export_checked import sha,save
from pathlib import Path
import importlib.metadata as md
import os,json,time
cfg=D/'config/performance'
info=json.loads((cfg/'build.json').read_text())
for p,h in info['sha256'].items():assert sha(Path(p))==h
assert sha(QLK)=='9445622b94407c349d32bd93c86b7240657127684b121b97dff94c19d274f727'
assert sha(Path('/usr/bin/mpirun'))=='e3a009cd4ab8b41ef23019df3a1388944294b330b7c51ad17be18a0120b36daa'
ref=json.loads((cfg/'compare20/cfg.json').read_text())
ref['sources']['generic_heat']['P_total']=21.e6
got=config(21.)
got['transport']['core_transport_models']['qlknn'].update(n_processes=14,n_max_runs=1)
got['solver'].update(use_fixed_point=False,n_fixed_point_iterations=1,theta_implicit=.5,chi_pereverzev=30.,D_pereverzev=15.)
got['pedestal']['explicit_pedestal']=False
assert json.loads(json.dumps(got))==ref
print('MATCHED CONFIGURATION',flush=True)
os.environ['CASE']='diagnostic_cubature_sd21'
os.environ['DRIVER']=str(cfg/'qlk_yield')
tests=[]
w=RetryChecked(14)
try:
    for p,i in [(20,1),(20,545),(20,7273),(19,7350)]:
        file=cfg/f'compare{p}'/('call%05d.npz'%i)
        x=np.load(file)
        plan=QuaLiKizPlan.from_json(str(D/'config/probe0/parameters.json'))
        for k in plan['scan_dict']:plan['scan_dict'][k]=x[k][7:24].copy()
        ans=w.evaluate(plan,1)
        delta=[float(np.abs(ans[k]-x[k][7:24]).max()) for k in files]
        print('FLUX',p,i,delta,round(w.elapsed,3),flush=True)
        assert max(delta)==0 and w.mode==1
        tests.append(dict(power=p,spectrum=i,input_sha256=sha(file),max_abs_GB=delta,seconds=w.elapsed))
finally:w.close()
save(cfg/'equivalence21.json',dict(all_equal=True,tests=tests,driver=sha(cfg/'qlk_yield'),library=sha(QLK),versions={k:md.version(k) for k in ['torax','jax','jaxlib','numpy','scipy','qualikiz_tools']}))
print('EQUIVALENCE_OK')
