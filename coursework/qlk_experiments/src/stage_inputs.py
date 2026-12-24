"""Stage the original TORAX model, the untouched point splits, and compatible training references. No optimization here."""
import os,sys,hashlib,shutil,json,subprocess,datetime
from pathlib import Path
import numpy as np
X=Path(__file__).resolve().parents[1]
C=X.parent; D=C/'qlk_reference'; runs=D/'deliverables'
assert X.name=='qlk_experiments'and C==Path('/root/shared-nvme/coursework')and not sys.flags.optimize
mode=sys.argv[1]
assert mode in ['stage','confirm']
def load(f):return json.loads(f.read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def put(f,payload):
    b=(json.dumps(payload,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)+'\n').encode()
    if not f.exists():
        with f.open('xb')as o:o.write(b)
    assert f.read_bytes()==b
def cp(origin,target):
    assert origin.is_file()and not origin.is_symlink()
    target.parent.mkdir(exist_ok=True,parents=True)
    if not target.exists():
        with origin.open('rb')as a,target.open('xb')as b:shutil.copyfileobj(a,b)
    assert not target.is_symlink()and sha(origin)==sha(target)
for name in ('configs','src','logs','data','weights','results','references','checks','validation','runs','figures','metrics'):
    (X/name).mkdir(exist_ok=True)
for n in ['trainable_qlknn','train_joint','train_offline']:
    source=C/f'src/{n}.py'
    compile(source.read_bytes(),str(source),'exec')
    cp(source,X/'src'/source.name)
for n in ['offline_protocol','joint_protocol','experiment_manifest']:
    cp(C/f'configs/{n}.json',X/f'configs/{n}.json')
for f in sorted((C/'weights/A').iterdir()):
    if f.is_file():cp(f,X/'weights/A'/f.name)
for item in ['point_train.npz','point_val.npz','B_minibatch_indices.npy','point_data_summary.json']:
    cp(C/'data'/item,X/'data'/item)
assert not (X/'data/point_test.npz').exists()
idx=np.load(X/'data/B_minibatch_indices.npy',allow_pickle=False)
assert idx.shape==(1000,128) and idx.min()>=0 and idx.max()<6653
ids={};groups={};detail={}
for key,n in [('train',6653),('val',3247),('test',4000)]:
    with np.load(C/f'data/point_{key}.npz',allow_pickle=False)as t:
        assert t['grid_indices'].shape==(n,9) and t['row_id'].shape==(n,)
        ids[key]=set(t['row_id'].tolist())
        groups[key]=set(map(tuple,t['grid_indices'][:,[0,4,5,6,7,8]]))
        assert len(ids[key])==n
        detail[key]=dict(rows=n,groups=len(groups[key]),hash=sha(C/f'data/point_{key}.npz'))
        if key!='test':
            assert t['X'].shape==(n,9)and t['Y'].shape==t['mask'].shape==(n,8)
            assert np.all(np.isfinite(t['X'])) and np.all(np.isfinite(t['Y'][t['mask'].astype(bool)]))
            assert np.all(t['scales']>0) and np.all(t['mask'].sum(0)>0)
for group in (ids,groups):
    assert not any(group[a]&group[b]for a,b in [('train','val'),('train','test'),('val','test')])
print('POINTS_PARTITIONED',[(k,v['rows'],v['groups'])for k,v in detail.items()])
old=load(C/'configs/baseline.json')
cfg=load(runs/'20MW/configuration.json')
assert cfg['transport']['core_transport_models']['qlknn']['model_name']=='qualikiz'
core=old['transport']['core_transport_models']['qlknn']
assert core['model_name']=='qlknn'and all(core['include_'+k]for k in ['ITG','TEM','ETG'])
core['model_path']=str(X/'weights/A')
cfg['transport']['core_transport_models']['qlknn']=core
cfg['solver']=old['solver']
assert cfg['solver']['solver_type']=='newton_raphson'and cfg['solver']['residual_tol']==1e-5
assert cfg['time_step_calculator']['t_final']==80 and cfg['time_step_calculator']['dt']==2
geo=C/'vendor/iterhybrid.mat2cols'
assert sha(geo)=='11d43613bf3b508b1b3d41c63ddefe642d725bf9de8dc0da230ffd3223400e08'
cfg['geometry'].update(geometry_directory=str(geo.parent),geometry_file=geo.name)
put(X/'configs/baseline.json',cfg)
records={}
for p in [18,20,22,19]:
    loc=runs/f'{p}MW'
    subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=loc,check=True)
    file=loc/'torax_states_2s.pkl'; group='val' if p==19 else 'train'
    dest=X/f'references/ref_{group}_{p}.pkl'
    cp(file,dest)
    records[str(p)]=dict(group=group,sha=sha(dest),manifest=sha(loc/'SHA256SUMS'))
    mark=load(loc/'validation.json')
    assert mark['passed_to_end'] and mark['complete'] and mark['end_s']==80
assert len(list((X/'references').glob('*.pkl')))==4
print('DATA_ALIGNED',len(records),sha(X/'configs/baseline.json'))
paths=['official','point','point_single','point_multi','official_single','official_multi','random_single','random_multi']
protocol=dict(paths=paths,reference=records,points=detail,resolved_solver=cfg['solver'],controls='Published QLKNN10D and all-layer point tuning, then three paired initializations. All eight subnets, same train-only auxiliary labels and paired budgets.',train=[18,20,22],val=[19],test=[17,21,23],random='Glorot uniform kernels, zero biases, shared initial tree',seed=20261210,updates=120,validation_interval=20,threshold=0.01,common_mask=[0.25,0.90],notes22=sha(runs/'diagnostics/local_grid_22/summary.json'),point_selection='Re-use archived public nearest-neighbour partitions, determined before the new reference run. No target from the three held-out powers in fitting.',phase='Inputs only. A separate release is required before optimization.')
put(X/'configs/comparison_protocol.json',protocol)
files=[f for sub in ('data','configs','weights/A','references')for f in sorted((X/sub).glob('*'))if f.is_file()]
files+=[X/f'src/{n}.py'for n in ['trainable_qlknn','train_joint','train_offline']]
put(X/'checks/input_hashes.json',{str(f.relative_to(X)):sha(f)for f in files})
print('STAGING_ONLY',len(files),sha(X/'checks/input_hashes.json'))
