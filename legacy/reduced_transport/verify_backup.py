"""Verify the local reproduction backup using its original manifest and arrays."""
from pathlib import Path
import hashlib
import json

dest = Path(__file__).resolve().parent
expected = "199610566b36a1a9dad6ea41c3d2891bd9b3871a8d376dd771d9e267cddbde0c"

def verify():
    import numpy as np
    result_dir=dest/'coursework2'
    reference={}
    audit=json.loads((result_dir/'teacher_audits.json').read_text())
    assert set(map(int,audit))==set(range(17,24))
    for p in range(17,24):
        assert audit[str(p)]['verified']
        with np.load(result_dir/f'teacher_{p}MW.npz',allow_pickle=False) as f:
            assert np.array_equal(f['t_s'][::8],np.arange(0.,81.,2.))
            reference[p]=f['profiles'][::8]
            assert reference[p].shape==(41,25,3) and np.all(np.isfinite(reference[p])&(reference[p]>0))
    with np.load(dest/'standalone20/reference_20MW_80s.npz',allow_pickle=False) as f:
        weights=f['volume_m3']/np.sum(f['volume_m3'])
    with np.load(result_dir/'validated/point_data.npz',allow_pickle=False) as f:
        assert f['B_train'].shape==(3075,2) and f['B_train_labels'].shape==(3075,3)
    total=0
    errors=[]
    for group in ('validated','A_direct_trajectory','random_initialization','random_continued'):
        d=result_dir/group
        m=json.loads((d/'metrics.json').read_text())
        for item in m['cases']:
            p=item['power_MW']
            assert item['complete']
            with np.load(d/f'{item["group"]}_{p}MW.npz',allow_pickle=False) as capture:
                predicted=capture['profiles']
                assert np.array_equal(capture['t_s'],np.arange(0.,81.,2.))
                assert np.array_equal(capture['reference'],reference[p])
                assert predicted.shape==(41,25,3) and np.all(np.isfinite(predicted)&(predicted>0))
            assert np.array_equal(predicted[0],reference[p][0])
            mse=np.mean(np.sum((predicted[1:]-reference[p][1:])**2*weights[None,:,None],axis=1),axis=0)
            errors.append(float(np.max(np.abs(np.sqrt(mse)-item['rmse']))))
            total+=1
    assert total==30 and max(errors)<1e-12
    return dict(archive_sha256=expected,all_file_hashes_verified=True,
                teacher_cases=7,test_and_diagnostic_runs_recomputed=total,
                maximum_rmse_recompute_error=max(errors),
                contains_adam_resume=(result_dir/'random_continued/paired_resume.pkl').is_file(),
                local_gpu_rerun=False)


if __name__ == "__main__":
    index = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
    for name, entry in index["files"].items():
        path = (dest / name).resolve()
        if not path.is_relative_to(dest) or not path.is_file():
            raise ValueError(f"Invalid or missing backup member: {name}")
        if path.stat().st_size != entry["bytes"] or hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Backup member failed integrity check: {name}")
    print(json.dumps(dict(files_verified=len(index["files"]), **verify()), indent=2))
