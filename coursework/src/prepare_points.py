"""Group-disjoint exact nearest selection on public QuaLiKiz 9D grid."""
import argparse,json,time,itertools,os,hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from public_range import open_public,URL,SIZE
ROOT=Path(__file__).resolve().parents[1]
FEATURES=['Zeff','Ati','Ate','An','q','smag','x','Ti_Te','logNustar']
AXES=FEATURES[:-1]+['Nustar']
LABELS=['efiITG_GB','efeITG_GB','pfeITG_GB','efeTEM_GB','efiTEM_GB','pfeTEM_GB','efeETG_GB','gam_leq_GB']
OUTPUTS=['qi_itg','qe_itg','pfe_itg','qe_tem','qi_tem','pfe_tem','qe_etg','gamma_max']
QUALITY=['cki','cke','absambi','efi_GB','efe_GB']
BG=[0,4,5,6,7,8];GD=[1,2,3]
def grid_and_split():
 coords=json.loads((ROOT/'data/public/coordinates.json').read_text())
 values=[np.asarray(coords[k],float) for k in AXES];values[-1]=np.log10(values[-1])
 shape=tuple(map(len,values));bgidx=np.array(list(itertools.product(*(range(shape[d]) for d in BG))),dtype=np.int16)
 gradidx=np.array(list(itertools.product(*(range(shape[d]) for d in GD))),dtype=np.int16)
 bgx=np.column_stack([values[d][bgidx[:,i]] for i,d in enumerate(BG)])
 gradx=np.column_stack([values[d][gradidx[:,i]] for i,d in enumerate(GD)])
 cfg=json.loads((ROOT/'configs/offline_protocol.json').read_text());rng=np.random.default_rng(cfg['seed'])
 perm=rng.permutation(len(bgidx));split=np.full(len(bgidx),2,np.int8);split[perm[:int(round(.70*len(perm)))]]=0;split[perm[int(round(.70*len(perm))):int(round(.85*len(perm)))]]=1
 center=np.empty(9);scale=np.empty(9);center[BG]=bgx[split==0].mean(0);scale[BG]=bgx[split==0].std(0)
 center[GD]=gradx.mean(0);scale[GD]=gradx.std(0)
 np.savez_compressed(ROOT/'data/public/group_split.npz',bg_indices=bgidx,split=split,feature_center=center,feature_scale=scale,seed=cfg['seed'])
 return values,shape,bgidx,bgx,gradidx,gradx,split,center,scale,cfg

def read_queries(name):
 d=np.load(ROOT/f'data/A_inputs_{name}.npz');X=np.asarray(d['X'],float);valid=np.all(np.isfinite(X),axis=1)
 if 'mask' in d:valid &= np.asarray(d['mask'],bool)
 out={k:np.asarray(d[k])[valid] for k in d.files if np.asarray(d[k]).shape[:1]==X.shape[:1]}
 out['query_original_index']=np.flatnonzero(valid);out['X']=X[valid]
 return out

def make_plan():
 vals,shape,bgi,bgx,gdi,gdx,split,center,scale,cfg=grid_and_split();gtree=cKDTree((gdx-center[GD])/scale[GD]);k=cfg['candidate_k'];allids=[]
 for sidx,name in enumerate(['train','val','test']):
  q=read_queries(name);X=q['X'];bgids=np.flatnonzero(split==sidx);btree=cKDTree((bgx[bgids]-center[BG])/scale[BG])
  bd,bi=btree.query((X[:,BG]-center[BG])/scale[BG],k=k);gd,gi=gtree.query((X[:,GD]-center[GD])/scale[GD],k=k)
  candidate_ids=[];dist=[];query_idx=[];group_ids=[];reps={}
  for qi in range(len(X)):
   ds=(bd[qi,:,None]**2+gd[qi,None,:]**2).ravel();rank=np.argsort(ds,kind='stable')[:k]
   for r in rank:
    b,g=divmod(int(r),k);bgid=int(bgids[bi[qi,b]]);gg=int(gi[qi,g]);idx=np.empty(9,dtype=int);idx[BG]=bgi[bgid];idx[GD]=gdi[gg]
    x=np.array([vals[j][idx[j]] for j in range(9)])
    if ds[r]>cfg['distance_max']**2 or np.max(np.abs((x-X[qi])/scale))>cfg['per_feature_standardized_difference_max']:continue
    rid=int(np.ravel_multi_index(tuple(idx),shape));candidate_ids.append(rid);dist.append(float(np.sqrt(ds[r])));query_idx.append(qi);group_ids.append(bgid)
    if bgid not in reps:reps[bgid]=idx.copy()
  extra=[];scan_id=[];scan_dim=[]
  for bgid,idx in reps.items():
   for dim in [1,2]:
    for a in range(shape[dim]):
     ii=idx.copy();ii[dim]=a;extra.append(int(np.ravel_multi_index(tuple(ii),shape)));scan_id.append(bgid);scan_dim.append(dim)
  p={'candidate_ids':np.array(candidate_ids,np.int64),'distance':np.array(dist),'query_idx':np.array(query_idx,np.int32),'group_id':np.array(group_ids,np.int32),'extra_ids':np.array(extra,np.int64),'scan_id':np.array(scan_id,np.int32),'scan_dim':np.array(scan_dim,np.int8),'query_X':X,'query_original_index':q['query_original_index']}
  for key in ['t','time','rho','power','power_MW']:
   if key in q:p['query_'+key]=q[key]
  np.savez_compressed(ROOT/f'data/public/matches_{name}.npz',**p);allids.extend(candidate_ids);allids.extend(extra)
  print('PLAN',name,'queries',len(X),'candidate_matches',len(candidate_ids),'groups',len(reps),'scan_points',len(extra),flush=True)
 ids=np.unique(allids);inds=np.array(np.unravel_index(ids,shape)).T
 np.savez_compressed(ROOT/'data/public/selected_indices.npz',row_id=ids,indices=inds,X=np.column_stack([vals[j][inds[:,j]] for j in range(9)]))
 print('TOTAL UNIQUE LABEL ROWS',len(ids),flush=True)
 return ids,inds

def fetch_labels():
 selected=np.load(ROOT/'data/public/selected_indices.npz');inds=selected['indices'];ids=selected['row_id'];rf,h=open_public()
 for field in LABELS+QUALITY:
  out=ROOT/f'data/public/selected_{field}.npy'
  if out.exists() and np.load(out,mmap_mode='r').shape==(len(ids),):
   print('REUSE',field,flush=True);continue
  ds=h[field]
  dims=[next(iter(ds.dims[i].values())).name.strip('/') for i in range(len(ds.shape))]
  if dims!=AXES:raise ValueError('Unexpected netCDF dimension order: '+repr(dims))
  chunk=np.array(ds.chunks);keys=inds//chunk
  unique,inv=np.unique(keys,axis=0,return_inverse=True);result=np.full(len(ids),np.nan)
  print('FETCH',field,'chunks',len(unique),flush=True)
  if not getattr(rf,'local',False):
   required=set()
   for c,key in enumerate(unique):
    if (c+1)%100==0:print('INDEX_PROGRESS',field,c+1,len(unique),flush=True)
    info=ds.id.get_chunk_info_by_coord(tuple((key*chunk).tolist()))
    if info.byte_offset is not None and info.size:
     required.update(range(info.byte_offset//rf.blocksize,(info.byte_offset+info.size-1)//rf.blocksize+1))
   missing=[b for b in sorted(required) if not (rf.cache/f'{b:08d}.bin').exists()]
   print('PREFETCH',field,'range_blocks',len(missing),flush=True)
   rf.prefetch(missing)
  for c,key in enumerate(unique):
   ii=np.flatnonzero(inv==c);start=key*chunk;end=np.minimum(start+chunk,ds.shape)
   block=np.asarray(ds[tuple(slice(int(a),int(b)) for a,b in zip(start,end))])
   local=inds[ii]-start;result[ii]=block[tuple(local.T)]
   if (c+1)%25==0:print('PROGRESS',field,c+1,len(unique),'download_MB',round(rf.downloaded/1e6,1),flush=True)
  fill=ds.attrs.get('_FillValue',None)
  if fill is not None:result[result==fill]=np.nan
  result[np.abs(result)>1e30]=np.nan
  np.save(out,result);print('DONE',field,'finite',int(np.isfinite(result).sum()),flush=True)
 h.close();rf.close()

def finish():
 selected=np.load(ROOT/'data/public/selected_indices.npz');ids=selected['row_id'];X=selected['X'];Y=np.column_stack([np.load(ROOT/f'data/public/selected_{v}.npy') for v in LABELS]);Q=np.column_stack([np.load(ROOT/f'data/public/selected_{v}.npy') for v in QUALITY])
 cfg=json.loads((ROOT/'configs/offline_protocol.json').read_text());heat=[0,1,3,4,6]
 checks={'finite':np.isfinite(Y).all(1)&np.isfinite(Q).all(1),'heat_nonnegative':(Y[:,heat]>=0).all(1)&(Q[:,3:]>=0).all(1),'gamma_nonnegative':Y[:,7]>=0,'ck':(np.abs(Q[:,:2])<50).all(1),'ambipolar':(Q[:,2]>1/1.5)&(Q[:,2]<1.5),'septot_ions':(Y[:,[0,4]]<=1.5*Q[:,3,None]).all(1),'septot_electrons':(Y[:,[1,3,6]]<=1.5*Q[:,4,None]).all(1),'not_femto':~((np.abs(Y[:,:7])<1e-4)&(Y[:,:7]!=0)).any(1)}
 good=np.logical_and.reduce(list(checks.values()))
 stable_candidates=np.isfinite(Y).all(1)&(Y[:,:7]==0).all(1)&(Y[:,7]==0)
 summary={'source':URL,'source_file_size':SIZE,'feature_names':FEATURES,'label_variables':LABELS,'output_names':OUTPUTS,'raw_rows_selected':len(ids),'quality_pass':int(good.sum()),'quality_rejections_by_rule':{k:int((~v).sum()) for k,v in checks.items()},'normalization':'published a_minor GyroBohm labels; logNustar=log10(Nustar); no label normalization conversion','nearest_search':'exact top20 raw-grid neighbours per split from separable Cartesian metric, then quality/tolerance filters, keep at most5; no global nearest-valid claim','split':{}}
 summary['zero_flux_zero_lowk_growth_candidates']=int(stable_candidates.sum())
 summary['zero_flux_candidates_rejected_by_rule']={k:int((stable_candidates&~v).sum()) for k,v in checks.items()}
 outputs={}
 for name in ['train','val','test']:
  m=np.load(ROOT/f'data/public/matches_{name}.npz');loc=np.searchsorted(ids,m['candidate_ids']);accepted=[];pair=[];count=np.zeros(len(m['query_X']),int)
  for i,(l,q) in enumerate(zip(loc,m['query_idx'])):
   if good[l] and count[q]<cfg['accepted_k']:accepted.append(int(l));pair.append(i);count[q]+=1
  extra=np.searchsorted(ids,m['extra_ids']);extra=extra[good[extra]]
  keep=np.unique(np.r_[accepted,extra]).astype(int)
  outputs[name]={'X':X[keep],'Y':Y[keep],'mask':np.ones_like(Y[keep],bool),'row_id':ids[keep],'grid_indices':selected['indices'][keep],'output_names':np.array(OUTPUTS),'feature_names':np.array(FEATURES)}
  outputs[name]['is_nearest_match']=np.isin(keep,np.asarray(accepted,int))
  outputs[name]['is_threshold_scan']=np.isin(keep,extra)
  pidx=np.array(pair,int);np.savez_compressed(ROOT/f'data/public/accepted_matches_{name}.npz',query_idx=m['query_idx'][pidx],row_id=m['candidate_ids'][pidx],distance=m['distance'][pidx],count_per_query=count)
  summary['split'][name]={'queries':len(count),'covered_queries':int((count>0).sum()),'coverage':float(np.mean(count>0)),'selected_rows':len(keep),'unique_background_groups':int(len(np.unique(selected['indices'][keep][:,BG],axis=0))),'stable_counts':{OUTPUTS[k]:int((Y[keep,k]<=1e-4).sum()) for k in [0,3,6]},'unstable_counts':{OUTPUTS[k]:int((Y[keep,k]>1e-4).sum()) for k in [0,3,6]}}
  bands={}
  for dimension,bounds in [('t',[0,20,40,60,80.00001]),('rho',[.25,.45,.65,.9])]:
   key='query_'+dimension
   if key in m:
    bands[dimension]=[]
    for lo,hi in zip(bounds[:-1],bounds[1:]):
     use=(m[key]>=lo)&(m[key]<hi);bands[dimension].append({'low':lo,'high':hi,'queries':int(use.sum()),'covered':int(((count>0)&use).sum()),'coverage':float(np.mean(count[use]>0)) if use.any() else None})
  coord=json.loads((ROOT/'data/public/coordinates.json').read_text())
  limits=[np.asarray(coord[k],float) for k in AXES];limits[-1]=np.log10(limits[-1])
  outside=(m['query_X']<np.array([a.min() for a in limits])-1e-8)|(m['query_X']>np.array([a.max() for a in limits])+1e-8)
  summary['split'][name]['query_outside_public_axis_bounds_rate']=float(outside.any(1).mean())
  summary['split'][name]['outside_rate_by_feature']={feature:float(outside[:,j].mean()) for j,feature in enumerate(FEATURES)}
  original_queries=np.load(ROOT/f'data/A_inputs_{name}.npz')
  if 'clipped' in original_queries:summary['split'][name]['input_clipped_rate']=float(original_queries['clipped'][m['query_original_index']].mean())
  summary['split'][name]['nearest_rows']=int(outputs[name]['is_nearest_match'].sum())
  summary['split'][name]['threshold_scan_rows']=int(outputs[name]['is_threshold_scan'].sum())
  summary['split'][name]['coverage_by_phase_and_radius']=bands
  summary['split'][name]['accepted_distance_quantiles']=np.quantile(m['distance'][pidx],[0,.5,.9,.95,1]).tolist() if len(pidx) else []
  print('FINISH',name,summary['split'][name],flush=True)
 scales=outputs['train']['Y'].std(0)
 if not np.isfinite(scales).all() or np.any(scales<=1e-12):raise ValueError('Training output scales degenerate: '+str(scales))
 for name,d in outputs.items():
  d['scales']=scales;np.savez_compressed(ROOT/f'data/point_{name}.npz',**d)
 summary['training_scales']=scales.tolist();(ROOT/'data/point_data_summary.json').write_text(json.dumps(summary,indent=2))
 (ROOT/'data/public/range_cache_sha256.txt').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in sorted((ROOT/'data/public/range_cache').glob('*.bin'))))
 (ROOT/'data/POINT_SELECTION_COMPLETE').write_text('ready\n')
 print('POINT DATA READY',flush=True)
if __name__=='__main__':
 os.chdir(ROOT);p=argparse.ArgumentParser();p.add_argument('--stage',choices=['plan','fetch','finish','all'],default='all');a=p.parse_args()
 if a.stage in ['plan','all']:make_plan()
 if a.stage in ['fetch','all']:fetch_labels()
 if a.stage in ['finish','all']:finish()
