"""Pre-test supplementary review of the actual retained 17 MW trajectory, without modifying any spectra."""
from pathlib import Path
import sys,hashlib,json
import numpy as np
X=Path(__file__).resolve().parents[1]
C=X.parent
D=C/'qlk_reference'
F=C/'qlk_gridfinal17'
a=F/'deliverables/17MW'
r=F/'results/full17'
def obj(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,j):
 s=json.dumps(j,ensure_ascii=False,allow_nan=False,indent=2,sort_keys=True)+'\n'
 if not p.exists():
  with p.open('x')as f:f.write(s)
 assert p.read_text()==s
assert not sys.flags.optimize
assert sha(X/'checks/locked_models.json')=='9074721757a3b6bd5e355074b5515417b1d525b74f8e0a99c30bd1b4e09bf0ca'
assert sha(a/'torax_states_2s.pkl')=='ed5d9c3bc94f01fc584385a13a22b6da4311adaf9c69c0e60b172372a559ebfc'
assert sha(r/'stock/6/audit.json')=='44cf5034b70f63b65111fca86187b42b3b892b7452c19b0b178a0ebff26a7b1a'
assert sha(r/'call00901.npz')=='c9a0a5cc21709d546d7fbe84407b6b9d765a712e06ae2d9ed2a8c4e85f9a0364'
v=obj(a/'validation.json')
l=obj(a/'lineage.json')
assert v['complete']and v['passed_to_end']and v['end_s']==l['end_s']==80 and v['power_MW']==l['MW']==17 and l['exact_time_matches']
assert all(v[k]['max_discrete_residual']<=1e-8 and l[k]['max_timing_gap_s']<1e-10 for k in ['base','half'])
assert all(v['grid_comparison'][t]['max_ratio']<0.01 for t in ['T_i_keV','T_e_keV','n_e_m3'])
assert obj(r/'cfg.json')==obj(a/'configuration.json')
q=sorted([obj(p)for p in r.glob('check_*.json')],key=lambda s:s['t'])
assert len(q)==425 and q[0]['t0']==0 and q[-1]['t']==80 and all(x['t']==y['t0']for x,y in zip(q,q[1:]))
assert all(k['passed'] and max(k['maxdiff'])<.01 and k['half']==2*k['base'] for k in q)
assert sha(F/'evidence/cubature14208/extended_checks.json')=='1057a10e60090a33ab13ea3bedbb9112fff9c1deba32eb37e8718f79ac962234'
ok={x['trial']for x in q}
ids={0:1}
for x in map(json.loads,(r/'step_data.jsonl').open()):
 if x['trial']in ok and x['branch']=='half'and abs(x['t']-round(x['t']/2)*2)<1e-9:
  ts=round(x['t']);assert ts not in ids
  ids[ts]=x['qlk_end']
assert sorted(ids)==list(range(0,81,2))
print('TIME_CONTINUITY',len(q),len(ids))
h=D/'results/independent_replay'
review={}
for name,digest in [('cloud_evidence_1/results/independent_replay/primary1','85c60ff1c1423fedf8ba65ca9f467eadb1ff8b8db37d6e84c79e3d08c900e015'),('primary2','58ff807777527b5323145cc91671ddd5512502480f4c458eb49b384ac5106b2e')]:
 p=h/name/'comparison.jsonl'
 assert sha(p)==digest
 for j in map(json.loads,p.open()):
  v1=j['selection']
  if v1['MW']!=17:continue
  t=v1['t']
  assert t not in review and v1['index']==ids[t] and v1['sha']==sha(r/('call%05d.npz'%ids[t]))
  assert not j['warning'] and all(np.isfinite(y)and y>=0 for y in j['diff'].values())
  assert bool(j['changed_face'])==bool(max(j['diff'].values())>0)
  review[t]=j
assert sorted(review)==sorted(ids)
diff={int(t):k['changed_face']for t,k in review.items()if k['changed_face']}
assert diff=={6:[18],42:[10],68:[11]},diff
print('CHECKED_FRAMES',len(review),diff)
cold=[obj(r/'stock'/('%g'%t)/'audit.json') for t in [0,0.25,1.5,6,12,20,40,60,80]]
assert len(cold)==9 and [t['time_s']for t in cold if not t['all_identical']]==[6]
assert all(t['standalone_binary_sha256']=='9445622b94407c349d32bd93c86b7240657127684b121b97dff94c19d274f727'for t in cold)
c6=obj(r/'stock/6/audit.json')
assert c6['source_input']==901 and c6['max_absolute_difference_GB']==review[6]['diff']
raw=np.load(r/'call00901.npz')
i=np.flatnonzero((raw['rho']>=.25)&(raw['rho']<.95))
assert np.array_equal(i,np.arange(7,24))
cases={}
for name in ('standalone_repeats/17_901_20M','repeats_full17/17_901_5M'):
 y=h/name
 e=obj(y/'evidence.json')
 assert e['source_sha']==sha(r/'call00901.npz')and e['diff']==review[6]['diff']and not e['flags']
 assert e['binary']==c6['standalone_binary_sha256']
 for file,val in e['file_hashes'].items():assert sha(y/file)==val
 z=np.load(y/'fluxes.npz')
 assert all(np.array_equal(raw[k][i],z[k]) for k in ('efi_GB','pfe_GB'))
 delta=raw['efe_GB'][i]-z['efe_GB']
 assert i[delta!=0].tolist()==[18]and abs(delta[11])==e['diff']['efe_GB']
 pct=abs(delta[11])/abs(z['efe_GB'][11])*100
 assert pct<.003
 cases[name]={'evidence':sha(y/'evidence.json'),'retained':float(raw['efe_GB'][18]),'recalculated':float(z['efe_GB'][11]),'relative_percent':float(pct)}
print('COLD_REPLICATES',pct)
sc=D/'deliverables'/'diagnostics/paired_followup/summary.json'
assert sha(sc)=='578a78c89404b24470e626763825bc53a3d3b228e84633db60a6cc5c16a9fcdb'
tests=[u for u in obj(sc)['scenarios']if u['MW']==17]
assert sorted(u['start']for u in tests)==[6,42]
for u in tests:
 assert sha(D/u['proof'])==u['proof_sha']
 k=review[u['start']]
 assert k['diff']==u['difference_GB'] and u['spectrum']==k['selection']['index'] and u['face']==k['changed_face']
 assert all(np.isfinite(w)and 0<=w<1 for w in u['max_response_pct'])
print('TWO_SECOND_RESPONSES',[(z['start'],z['max_response_pct'])for z in tests])
scope='Original strict equality audit failed at 6 s. Independently rechecked under the explicitly accepted numerical review. Original trajectory and all exact-match flags retained. The 26-face replay differs at 6, 42 and 68 s. The additional 68 s discrepancy is documented without a paired continuation by user direction. No inference of exact agreement or downstream bound at 68 s.'
out=F/'evidence/retained17_review.json'
save(out,dict(scope=scope,MW=17,program=sha(Path(__file__)),states=sha(a/'torax_states_2s.pkl'),stock=cold,bitwise_stock_passed=False,frame_replay=[review[t]for t in sorted(review)],cold6=cases,paired=tests,additional_unpaired_s=[68],unmodified_trajectory=True))
print('SUPPLEMENTARY_REVIEW_OK',sha(out))
