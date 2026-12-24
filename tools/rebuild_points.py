"""Recreate disjoint point sets from archived TORAX queries and QuaLiKiz rows.

Pass --database /path/to/Zeffcombo_prepared.nc.1 to read the original Zenodo
netCDF file after checking its published byte count and MD5. No network requests.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np

from verify import ROOT, require, verify_manifest

SRC = ROOT / "coursework"
PARTS = ("train", "val", "test")


def equal_arrays(actual, expected, label, query_fields=()):
    with np.load(actual, allow_pickle=False) as a, np.load(expected, allow_pickle=False) as b:
        require(set(a.files) == set(b.files), f"{label}: columns changed")
        for k in sorted(a.files):
            if a[k].dtype.kind == "f":
                rtol, atol = (1e-7, 1e-9) if k in query_fields else (1e-12, 1e-13)
                np.testing.assert_allclose(a[k], b[k], rtol=rtol, atol=atol,
                                           equal_nan=True, err_msg=f"{label}/{k}")
            else:
                np.testing.assert_array_equal(a[k], b[k], err_msg=f"{label}/{k}")


def verify_database(path):
    expected = json.loads((SRC / "data/public/DOWNLOAD_COMPLETE.json").read_bytes())
    require(path.is_file() and path.stat().st_size == expected["size"], "Unexpected Zenodo file size")
    h = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    require(h.hexdigest() == expected["expected_md5"], "Zenodo file checksum mismatch")


def rebuild(output, database, queries=None):
    verify_manifest()
    output = output.resolve()
    require(not output.exists() and not output.is_relative_to(ROOT / "coursework"),
            "Use a new directory outside coursework")
    if database:
        verify_database(database)
    public = output / "data/public"
    public.mkdir(parents=True)
    (output / "configs").mkdir()
    for name in ("configs/offline_protocol.json", "data/public/coordinates.json",
                 *(f"data/A_inputs_{tag}.npz" for tag in PARTS)):
        source = SRC / name
        if queries and name.startswith("data/A_inputs_"):
            source = queries.resolve(strict=True) / name
            equal_arrays(source, SRC / name, name, ("X", "X_raw", "t", "rho"))
        shutil.copyfile(source, output / name)
    sys.path.insert(0, str(SRC / "src"))
    sys.dont_write_bytecode = True
    import prepare_points as selection
    selection.ROOT = output
    selection.make_plan()
    # The saved labels are positional. Check the candidate IDs and order BEFORE
    # joining them to the regenerated selection.
    variable = ("query_X", "query_t", "query_rho", "distance") if queries else ()
    for file in ("selected_indices.npz", "group_split.npz", *(f"matches_{s}.npz" for s in PARTS)):
        equal_arrays(public / file, SRC / "data/public" / file, file, variable)
    if database:
        import h5py
        with h5py.File(database, "r") as ds:
            coords = json.loads((public / "coordinates.json").read_bytes())
            for axis in selection.AXES:
                np.testing.assert_array_equal(ds[axis][:], coords[axis])
        selection.open_public = lambda: (
            SimpleNamespace(downloaded=0, local=True, close=lambda: None), h5py.File(database, "r"))
        selection.fetch_labels()
    else:
        for key in selection.LABELS + selection.QUALITY:
            file = "selected_" + key + ".npy"
            shutil.copyfile(SRC / "data/public" / file, public / file)
    for key in selection.LABELS + selection.QUALITY:
        file = "selected_" + key + ".npy"
        np.testing.assert_array_equal(np.load(public / file, allow_pickle=False),
                                      np.load(SRC / "data/public" / file, allow_pickle=False))
    selection.finish()
    for tag, n in zip(PARTS, (6653, 3247, 4000)):
        for rel in (f"data/public/accepted_matches_{tag}.npz", f"data/point_{tag}.npz"):
            equal_arrays(output / rel, SRC / rel, rel, variable)
        with np.load(output / f"data/point_{tag}.npz", allow_pickle=False) as table:
            require(len(table["row_id"]) == n, f"Unexpected size: {tag}")
            print(f"OK  {tag} {n:,} rows. IDs, groups, masks, features, targets and scales agree.")
    print("OK  New point sets at", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reproduced/points"))
    parser.add_argument("--database", type=Path, help="Optional original netCDF file from Zenodo")
    parser.add_argument("--queries", type=Path, help="Directory produced by rebuild_queries.py")
    args = parser.parse_args()
    rebuild(args.output, args.database, args.queries)
