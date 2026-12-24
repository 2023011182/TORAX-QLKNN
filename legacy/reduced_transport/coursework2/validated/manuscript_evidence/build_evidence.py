import csv,hashlib,json
from pathlib import Path
out=Path('coursework2/validated/manuscript_evidence')
sources={
'E01':('src/standalone_transport.py','equations, reference integration, geometry and sources'),
'E02':('src/coursework2_reference.py','seven power settings and time refinement protocol'),
'E03':('src/coursework2_sim.py','student MLP and differentiable finite-volume discretization'),
'E04':('src/coursework2_train.py','data division, matched optimization, metrics'),
'E05':('coursework2/teacher_audits.json','time refinement results for seven cases'),
'E06':('coursework2/validated/metrics.json','held-out trajectories, point nRMSE and mean RMSE'),
'E07':('coursework2/validated/gradient_audit.json','finite difference gradient direction'),
'E08':('coursework2/validated/student_discretization.json','true closure, three numerical steps'),
'E09':('coursework2/validated/audit.json','recomputed saved predictions and hashes'),
'E10':('coursework2/validated/B_history.json','B checkpoint selection'),
'E11':('coursework2/validated/C_history.json','C checkpoint selection'),
'E12':('coursework2/validated/single_history.json','S checkpoint selection')}
rows=[dict(id=k,path=v[0],locator=v[1],sha256=hashlib.sha256(Path(v[0]).read_bytes()).hexdigest(),verification='agent inspected; human verification pending') for k,v in sources.items()]
(out/'source_manifest.json').write_text(json.dumps(rows,indent=2))
claims=[('C01','methods: conservation and analytical closure','E01'),('C02','methods: reference and student discretization','E01 E02 E03 E08'),('C03','methods: four groups and fair matching','E03 E04 E10 E11 E12'),('C04','results: time-refinement and analytic diagnostic','E05 E08'),('C05','results: directional derivative','E07'),('C06','results, abstract, tables: test RMSE and reductions','E06 E09'),('C07','results: validation-selected update and losses','E10 E11 E12')]
with (out/'claims.csv').open('w') as fp:
 w=csv.writer(fp);w.writerow(['id','locator','evidence']);w.writerows(claims)
print('EVIDENCE_INDEX_READY',len(rows),len(claims))
