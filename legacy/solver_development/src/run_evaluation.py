"""Run locked checkpoints on sealed test cases with identical initial states."""
import os
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import json,pickle,time,hashlib
from pathlib import Path
import numpy as np
import jax
jax.config.update("jax_enable_compilation_cache", False)
from torax import experimental
import trainable_qlknn as tq
from train_joint import load_reference,build_step,power_provider
ROOT=Path(__file__).resolve().parents[1]

def main():
    model,a=tq.load_model(ROOT/'weights/A')
    groups={'A':a,**{g:tq.load_params(ROOT/'weights'/f'{g}.pkl') for g in ('B','C','single')}}
    hashes={g:hashlib.sha256((ROOT/'weights'/f'{g}.pkl').read_bytes()).hexdigest() for g in ('B','C','single')}
    (ROOT/'results/locked_test_checkpoints.json').write_text(json.dumps(hashes,indent=2))
    step=build_step(ROOT/'configs/baseline.json');base=step.runtime_params_provider
    for power in (17,21,23):
        reference=load_reference(ROOT/'data/reference'/f'ref_test_{power}.pkl')
        initial=reference['states'][0];post=reference['posts'][0]
        for group,params in groups.items():
            out=ROOT/'results'/group;out.mkdir(parents=True,exist_ok=True)
            provider=power_provider(base,params,jax.numpy.asarray(float(power)))
            # Clear JIT caches so every group/case has a comparable cold first call.
            jax.clear_caches()
            timings=[];last=None
            for repeat in range(4):
                start=time.perf_counter()
                states,posts,final_i=experimental.run_loop_jit(step_fn=step,max_steps=1000,runtime_params_overrides=provider,initial_state=initial,initial_post_processed_outputs=post)
                jax.block_until_ready(states);timings.append(time.perf_counter()-start)
                n=int(final_i)+1
                seq=[jax.tree.map(lambda x:np.asarray(x[i]),states) for i in range(n)]
                postseq=[jax.tree.map(lambda x:np.asarray(x[i]),posts) for i in range(n)]
                final_state=jax.tree.map(lambda x:x[n-1],states)
                final_post=jax.tree.map(lambda x:x[n-1],posts)
                error=step.check_for_errors(final_state,final_post)
                error_name=str(error)
                failed_state=None
                if error_name!='SimError.NO_ERROR':
                    failed_state=seq[-1]
                    seq=seq[:-1];postseq=postseq[:-1]
                last={'states':seq,'posts':postseq,'power_MW':power,'failed_state':failed_state}
                if error_name!='SimError.NO_ERROR' or not seq or float(seq[-1].t)<80-1e-6:break
            metadata={'group':group,'power_MW':power,'sim_error':error_name,'failed_time_s':float(failed_state.t) if failed_state is not None else None,'persistent_compilation_cache_enabled':False,'first_call_s':timings[0],'jit_cache_cleared_before_first':True,'warm_s':timings[1:],'warm_median_s':float(np.median(timings[1:])) if len(timings)>1 else None,'last_time_s':float(last['states'][-1].t) if last['states'] else None,'accepted_steps':max(len(last['states'])-1,0),'checkpoint_sha256':hashes.get(group),'initial_state_source':f'ref_test_{power}.pkl','all_timing_synchronized':True}
            last['metadata']=metadata
            with (out/f'{power:02d}MW.pkl').open('wb') as f:pickle.dump(last,f,protocol=5)
            (out/f'{power:02d}MW.json').write_text(json.dumps(metadata,indent=2))
            if last['states']:
                np.savez_compressed(out/f'{power:02d}MW_profiles.npz',time_s=np.array([float(s.t) for s in last['states']]),rho=np.asarray(last['states'][0].geometry.rho_norm),T_i_keV=np.stack([np.asarray(s.core_profiles.kinetic.T_i.value) for s in last['states']]),T_e_keV=np.stack([np.asarray(s.core_profiles.kinetic.T_e.value) for s in last['states']]),n_e_m3=np.stack([np.asarray(s.core_profiles.kinetic.n_e.value) for s in last['states']]))
            print(json.dumps(metadata),flush=True)
    print('TEST_RUNS_DONE',flush=True)
if __name__=='__main__':main()
