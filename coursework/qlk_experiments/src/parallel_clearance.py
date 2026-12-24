"""Train/validation-only clearance under the revised parallel schedule. No test data access."""
from release_protocol import *
cfg=confirm()
assert cfg['train']==[18,20,22]and cfg['val']==[19]
assert sha(X/'checks/paired_schedule.npz')=='5d000004eca6c301fbb06a85d20eb5d956249ec7f81d91b282838d3e75574592'
assert obj(X/'checks/mlp_equivalence.json')['max_abs']==0
handle={}
for p in (18,20,22,19):
 d=R/f'{p}MW'
 subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=d,check=True)
 k=cfg['reference'][str(p)]
 assert sha(d/'SHA256SUMS')==k['manifest'] and sha(d/'torax_states_2s.pkl')==k['sha']
 v=obj(d/'validation.json')
 assert v['complete']and v['passed_to_end']and v['end_s']==80 and v['power_MW']==p
 assert all(v[g]['max_discrete_residual']<=1.e-8 for g in ('base','half'))
 assert all(v['grid_comparison'][s]['max_ratio']<.01 for s in ('T_i_keV','T_e_keV','n_e_m3'))
 handle[p]=dict(split=k['group'],manifest=k['manifest'],trajectory=k['sha'])
save(X/'checks/training_gate.json',dict(cases=handle,source=sha(Path(__file__)),inputs=sha(X/'checks/input_hashes.json'),
    policy='User requested concurrent work. GPU train 18,20,22 and validation 19. CPU finishes 17 independently. Release 17,21,23 only after reference QC and checkpoint lock.',
    final_gate='checks/ready_for_training.json is retained for the separate seven-case final audit before testing.'))
print('PARALLEL_AUTHORIZATION',sha(X/'checks/training_gate.json'),flush=True)
