"""Generate a cloud evidence index only after file hashes, selected weights, and numerical comparisons agree."""
from pathlib import Path
import hashlib,json,sys,subprocess
X=Path(__file__).resolve().parents[1]
C=X.parent
assert X.name=='qlk_experiments' and not sys.flags.optimize
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def obj(p):return json.loads(p.read_text())
def verify(rel):
    src=C/rel
    p=src.resolve()
    assert C in p.parents and p.is_file() and not src.is_symlink(),rel
    if p.name=='SHA256SUMS':
        subprocess.run(['sha256sum','--quiet','-c',p.name],cwd=p.parent,check=True)
    return dict(sha256=sha(p),bytes=p.stat().st_size)
lock=X/'checks/locked_models.json'
assert sha(lock)=='9074721757a3b6bd5e355074b5515417b1d525b74f8e0a99c30bd1b4e09bf0ca'
gate=X/'checks/ready_for_training.json'
assert obj(X/'metrics/selection_seal.json')['locked']==sha(lock)
assert obj(X/'metrics/selection_seal.json')['archived']==sha(gate)
sources={
 "E010": [
  "\u5b9e\u9a8c\u8bbe\u8ba1\u4e0e\u6c42\u89e3\u5668\u914d\u7f6e",
  "qlk_experiments/configs/comparison_protocol.json",
  "qlk_experiments/configs/baseline.json",
  "qlk_experiments/configs/experiment_manifest.json"
 ],
 "E011": [
  "\u5de5\u51b5\u3001\u79bb\u6563\u65b9\u7a0b\u548c\u6536\u655b\u8bb0\u5f55",
  "qlk_reference/deliverables/20MW/configuration.json",
  "qlk_reference/deliverables/20MW/validation.json",
  "qlk_reference/deliverables/20MW/lineage.json"
 ],
 "E012": [
  "\u53c2\u8003\u89e3\u7684\u65f6\u95f4\u63a8\u8fdb\u4e0e\u6570\u636e\u6765\u6e90",
  "qlk_reference/src/sbdf.py",
  "qlk_reference/src/audit_full.py",
  "qlk_reference/src/trace_lineage.py"
 ],
 "E013": [
  "\u9010\u70b9\u9884\u6d4b\u548c TORAX \u539f\u751f\u63a5\u53e3\u4e00\u81f4\u6027",
  "qlk_experiments/checks/mlp_equivalence.json",
  "qlk_experiments/checks/solver_equivalence.json"
 ],
 "E014": [
  "\u516c\u5f00\u8bad\u7ec3\u7f51\u683c\u7684\u9009\u6837\u4e0e\u5206\u533a",
  "qlk_experiments/data/point_data_summary.json",
  "qlk_experiments/configs/offline_protocol.json",
  "qlk_experiments/configs/comparison_protocol.json"
 ],
 "E015": [
  "\u65f6\u95f4\u7a97\u53e3\u3001\u5f84\u5411\u6743\u91cd\u4e0e\u7269\u7406\u91cf\u5c3a\u5ea6",
  "qlk_experiments/checks/training_windows.json",
  "qlk_experiments/checks/training_gate.json"
 ],
 "E016": [
  "\u65f6\u95f4\u63a8\u8fdb\u3001\u8bad\u7ec3\u635f\u5931\u548c\u6279\u6b21",
  "qlk_experiments/src/train_joint.py",
  "qlk_experiments/src/paired_support.py",
  "qlk_experiments/src/paired_training.py",
  "qlk_experiments/configs/joint_protocol.json"
 ],
 "E017": [
  "\u76f2\u6d4b\u53ca\u4e3b\u5bf9\u7167\u91cd\u7b97\u89c4\u5219",
  "qlk_experiments/src/heldout.py",
  "qlk_experiments/src/recompute_metrics.py"
 ],
 "E018": [
  "\u9010\u70b9\u8bad\u7ec3\u7ed3\u679c",
  "qlk_experiments/results/B_training.json",
  "qlk_experiments/results/B_DONE.json",
  "qlk_experiments/results/B_training_history.csv"
 ],
 "E019": [
  "\u53c2\u6570\u521d\u59cb\u5316\u3001\u8bad\u7ec3\u6279\u6b21\u548c\u66f4\u65b0",
  "qlk_experiments/checks/initialization.json",
  "qlk_experiments/checks/paired_schedule.npz",
  "qlk_experiments/checks/training_recomputed.json"
 ],
 "E020": [
  "\u68c0\u67e5\u70b9\u4e0e\u9a8c\u8bc1\u5206\u6570",
  "qlk_experiments/checks/locked_models.json",
  "qlk_experiments/runs/official/result.json",
  "qlk_experiments/runs/point/result.json",
  "qlk_experiments/runs/random/result.json"
 ],
 "E021": [
  "\u9501\u5b9a\u540e\u6d4b\u8bd5\u7684\u6388\u6743\u8bb0\u5f55\u4e0e\u5206\u533a",
  "qlk_experiments/checks/ready_for_training.json",
  "qlk_experiments/metrics/selection_seal.json"
 ],
 "E022": [
  "\u6709\u9650\u5dee\u5206\u4e0e\u81ea\u52a8\u5fae\u5206\u5bf9\u6bd4",
  "qlk_experiments/checks/derivative_report.json"
 ],
 "E023": [
  "\u4e09\u79cd\u8d77\u70b9\u7684\u9a8c\u8bc1\u8fc7\u7a0b",
  "qlk_experiments/runs/official/validation.csv",
  "qlk_experiments/runs/point/validation.csv",
  "qlk_experiments/runs/random/validation.csv"
 ],
 "E024": [
  "\u653e\u5bbd\u9a8c\u8bc1\u5185\u90e8\u6b65\u6570\u4e0a\u9650\u540e\u7684\u590d\u6838",
  "qlk_experiments/validation/step_count_diagnostic/summary.json",
  "qlk_experiments/src/validation_cap.py"
 ],
 "E025": [
  "\u4e03\u5de5\u51b5\u53c2\u8003\u89e3\u3001\u5168\u57df\u4e0e\u8bc4\u5206\u57df\u7684\u4e00\u81f4\u6027",
  "qlk_reference/deliverables/17MW/SHA256SUMS",
  "qlk_reference/deliverables/18MW/SHA256SUMS",
  "qlk_reference/deliverables/19MW/SHA256SUMS",
  "qlk_reference/deliverables/20MW/SHA256SUMS",
  "qlk_reference/deliverables/21MW/SHA256SUMS",
  "qlk_reference/deliverables/22MW/SHA256SUMS",
  "qlk_reference/deliverables/23MW/SHA256SUMS",
  "qlk_reference/deliverables/diagnostics/record_integrity/SHA256SUMS",
  "qlk_reference/deliverables/diagnostics/scoring_domain/SHA256SUMS",
  "qlk_reference/src/audit_radial_accuracy.py"
 ],
 "E026": [
  "22 MW \u7684\u5c40\u90e8\u65f6\u95f4\u52a0\u5bc6",
  "qlk_reference/deliverables/diagnostics/local_grid_22/SHA256SUMS",
  "qlk_reference/deliverables/diagnostics/local_grid_22/matched.csv"
 ],
 "E027": [
  "\u6743\u91cd\u603b\u4f4d\u79fb\u3001\u5206\u652f\u68af\u5ea6\u4e0e\u88c1\u526a",
  "qlk_experiments/checks/parameter_diagnostics.json",
  "qlk_experiments/src/audit_update_paths.py"
 ],
 "E028": [
  "\u7ed8\u56fe\u548c\u5404\u56fe\u6765\u6e90\u6e05\u5355",
  "qlk_experiments/figures_print/figure_manifest.json",
  "qlk_experiments/src/article_figures_print.py"
 ],
 "E029": [
  "\u72ec\u7acb\u901a\u91cf\u590d\u7b97\u4e0e\u6270\u52a8\u8ffd\u8e2a",
  "qlk_reference/deliverables/diagnostics/independent_flux_reviews/SHA256SUMS",
  "qlk_reference/deliverables/diagnostics/paired_followup/SHA256SUMS",
  "qlk_reference/deliverables/diagnostics/paired_followup_23/SHA256SUMS",
  "qlk_reference/src/audit_replay_final17.py"
 ],
 "E030": [
  "\u9010\u70b9\u6d4b\u8bd5\u4e0e\u68af\u5ea6\u9608\u503c\u626b\u63cf",
  "qlk_experiments/metrics/point_metrics.json",
  "qlk_experiments/metrics/threshold_summary.csv",
  "qlk_experiments/metrics/channels.csv"
 ],
 "E031": [
  "\u5168\u7a0b\u76f2\u6d4b\u4e0e\u5171\u540c\u6210\u529f\u5de5\u51b5\u5bf9\u6bd4",
  "qlk_experiments/metrics/trajectory_metrics.json",
  "qlk_experiments/metrics/trajectories.csv",
  "qlk_experiments/metrics/paired_contrasts.csv",
  "qlk_experiments/metrics/time_traces.csv",
  "qlk_experiments/checks/recomputed_metrics.json"
 ],
 "E032": [
  "\u6d4b\u8bd5\u8bef\u5dee\u5bf9\u53c2\u8003\u65f6\u95f4\u7f51\u683c\u7684\u654f\u611f\u6027",
  "qlk_experiments/src/reference_sensitivity.py",
  "qlk_experiments/metrics/reference_sensitivity.json"
 ],
 "E033": [
  "\u8fd0\u884c\u65f6\u95f4\u4e0e\u663e\u5b58\u91c7\u6837\u8bb0\u5f55",
  "qlk_experiments/logs/training_1_resources.json",
  "qlk_experiments/logs/offline_1_resources.json",
  "qlk_experiments/src/time_run.py"
 ],
 "E034": [
  "17 MW \u4e0d\u540c\u63a8\u8fdb\u5386\u53f2\u3001\u62d2\u6536\u8bb0\u5f55\u4e0e\u4ea4\u4ed8",
  "qlk_gridcheck17/evidence/immutable_prefix.json",
  "qlk_gridcheck17/evidence/time_grid_study.json",
  "qlk_gridcheck17/evidence/exact_time_repetition/SHA256SUMS",
  "qlk_gridfinal17/evidence/immutable_prefix.json",
  "qlk_gridfinal17/evidence/time_grid_study.json",
  "qlk_gridfinal17/evidence/17MW_delivery.json",
  "qlk_reference/src/publish17_finalgrid.py",
  "qlk_gridcheck17/src/advance_relief17.py",
  "qlk_reference/src/stage_late_refinement17.py",
  "qlk_gridfinal17/src/advance_relief17.py",
  "qlk_gridfinal17/results/full17/protocol_12806.json",
  "qlk_reference/results/full17/audit_trial_72.0625_51_15104.json",
  "qlk_reference/results/full17/audit_trial_72.0625_77_15194.json",
  "qlk_reference/results/full17/audit_trial_72.0625_116_15332.json",
  "qlk_reference/results/full17/audit_trial_72.0625_174_15539.json",
  "qlk_gridcheck17/results/full17/audit_trial_75_10_12929.json",
  "qlk_gridcheck17/results/full17/audit_trial_75_15_12941.json",
  "qlk_gridcheck17/results/full17/audit_trial_75_23_12956.json",
  "qlk_gridcheck17/results/full17/audit_trial_75_35_12974.json",
  "qlk_gridcheck17/results/full17/audit_trial_74.625_9_13025.json",
  "qlk_gridcheck17/results/full17/audit_trial_74.625_14_13037.json",
  "qlk_gridcheck17/results/full17/audit_trial_74.625_21_13055.json",
  "qlk_gridcheck17/results/full17/audit_trial_74.625_32_13079.json"
 ],
 "E036": [
  "\u76f8\u540c\u8d77\u70b9\u4e0b\u7684\u8bad\u7ec3\u68af\u5ea6\u65b9\u5411\u4e0e\u8303\u6570",
  "qlk_experiments/checks/fixed_gradient_diagnostic/summary.json",
  "qlk_experiments/checks/fixed_gradient_diagnostic/all_windows.csv",
  "qlk_experiments/src/fixed_signal.py"
 ],
 "E037": [
  "19 MW \u76f8\u540c\u8bc4\u5206\u65f6\u523b\u7684\u4e0d\u540c\u9884\u6d4b\u65f6\u957f\u590d\u6838",
  "qlk_experiments/src/validation_horizons.py",
  "qlk_experiments/validation/horizon_19/summary.json",
  "qlk_experiments/validation/horizon_19/official.npz",
  "qlk_experiments/validation/horizon_19/point.npz",
  "qlk_experiments/validation/horizon_19/point_single.npz",
  "qlk_experiments/validation/horizon_19/point_multi.npz",
  "qlk_experiments/validation/horizon_19/official_single.npz",
  "qlk_experiments/validation/horizon_19/official_multi.npz",
  "qlk_experiments/validation/horizon_19/random_single.npz",
  "qlk_experiments/validation/horizon_19/random_multi.npz"
 ],
 "E038": [
  "17 MW \u4e24\u79cd\u79ef\u5206\u5386\u53f2\u7684\u540c\u7ec8\u70b9\u590d\u8bc4",
  "qlk_experiments/src/history_sensitivity_final17.py",
  "qlk_experiments/metrics/history_sensitivity_17.json",
  "qlk_gridcheck17/evidence/exact_time_repetition/summary.json"
 ],
 "E039": [
  "77.1484375 \u79d2\u72ec\u7acb\u6c42\u79ef\u548c\u6b63\u5f0f\u8f68\u8ff9\u901a\u91cf\u6821\u9a8c",
  "qlk_gridfinal17/evidence/cubature14208/check_160.json",
  "qlk_gridfinal17/evidence/cubature14208/check_320.json",
  "qlk_gridfinal17/evidence/cubature14208/compare_160_320.json",
  "qlk_gridfinal17/evidence/cubature14208/controller.json",
  "qlk_gridfinal17/evidence/cubature14208/accepted_reproduction.json",
  "qlk_reference/src/cubature77.py",
  "qlk_reference/src/prepare_precision77.py",
  "qlk_reference/src/verify_precision77.py",
  "qlk_gridfinal17/src/fresh_precise17.py",
  "qlk_gridfinal17/src/advance_precise17.py",
  "qlk_gridfinal17/src/power_sweep_precise17.py",
  "qlk_gridfinal17/src/single_precise17.py",
  "qlk_gridfinal17/results/full17/protocol_14207.json",
  "qlk_gridfinal17/results/full17/check_77.1875.json",
  "qlk_gridfinal17/results/full17/call14217.npz",
  "qlk_experiments/src/validate_budget17.py",
  "qlk_gridfinal17/evidence/cubature14208/extended_checks.json"
 ],
 "E040": [
  "17 MW \u72ec\u7acb\u590d\u7b97\u4e0e\u4fdd\u7559\u539f\u8f68\u8ff9\u7684\u8865\u5145\u5ba1\u67e5",
  "qlk_gridfinal17/evidence/retained17_review.json",
  "qlk_gridfinal17/results/full17/stock/6/audit.json",
  "qlk_gridfinal17/src/release_17_supplementary.py",
  "qlk_experiments/src/retained17_review_v2.py",
  "qlk_experiments/src/prepare_reviewed_package17.py",
  "qlk_reference/results/independent_replay/primary2/comparison.jsonl",
  "qlk_gridfinal17/logs/qa17.log",
  "qlk_gridfinal17/logs/qa17further.log"
 ],
 "E041": [
  "\u4e09\u79cd\u4e3b\u8def\u5f84\u7684\u5171\u540c\u9608\u503c\u626b\u63cf",
  "qlk_experiments/metrics/crossings_three_main.json",
  "qlk_experiments/metrics/threshold_lines.csv",
  "qlk_experiments/src/crossing_comparison.py"
 ],
 "E042": [
  "\u6d4b\u8bd5\u6e29\u5ea6\u548c\u5bc6\u5ea6\u5256\u9762\u53ca\u5206\u6bb5\u8bef\u5dee",
  "qlk_experiments/metrics/article_profiles.json",
  "qlk_experiments/src/article_profiles.py"
 ]
}
evidence={}
if (X/'metrics/step_count_diagnostic/summary.json').is_file():
    sources['E035']=['\u6d4b\u8bd5\u96c6\u6b65\u6570\u4e0a\u9650\u8bca\u65ad','qlk_experiments/src/test_cap.py','qlk_experiments/metrics/step_count_diagnostic/summary.json']
if (X/'logs/eval_1_resources.json').is_file():
    sources['E033'].append('qlk_experiments/logs/eval_1_resources.json')
for k,(title,*parts)in sources.items():
    evidence[k]=dict(name=title,files={key:verify(key)for key in parts})
    print('EVIDENCE',k,len(parts),flush=True)
allfigs=obj(X/'figures_print/figure_manifest.json')
for label,v in allfigs.items():
    assert v['sha']==sha(X/f'figures_print/{label}.pdf')
    assert v['producer']==sha(X/'src/article_figures_print.py')
    for path,h in v['sources'].items():assert verify(path)['sha256']==h
for entry in obj(lock)['paths'].values():
    s=entry['snapshot']
    assert sha(X/s['file'])==s['digest']
record=dict(sources=evidence,figures=allfigs,checkpoints=sha(lock),driver=sha(Path(__file__)),gate=sha(gate),
    status='Numerical manuscript draft with traceable local evidence, requiring independent human review before publication.')
f=X/'checks/paper_evidence.json'
raw=json.dumps(record,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n'
if not f.exists():
    with f.open('x')as z:z.write(raw)
assert f.read_text()==raw
print('EVIDENCE_READY',len(evidence),len(allfigs),sha(f))
