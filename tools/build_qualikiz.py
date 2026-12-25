"""Build QuaLiKiz for general use or for the local processor with native optimization."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

from check_qualikiz import REFERENCE, VENDOR
from verify import ROOT, digest, require, verify_manifest

# The MPI module list in transport_module_mpi.make, sorted by Fortran USE dependencies.
MODULES = """kind datcal datmat diskio hcub nanfilter dispfuncs mod_contour
mod_integration mod_make_io mod_saturation FLRterms asymmetry mod_fluidsol
passints trapints callpassints calltrapints callpassQLints calltrapQLints
mod_fonct QLflux calcroutines mod_qualikiz""".split()
FLAGS = ["-O2", "-fopenmp", "-fPIC", "-fdefault-real-8", "-fdefault-double-8",
         "-ffree-line-length-none", "-cpp"]


def support_sources():
    root = ROOT / "upstream/qualikiz"
    checksums = (ROOT / "provenance/qualikiz-libraries.sha256").read_text(encoding="ascii").splitlines()
    require(len(checksums) == 26, "Missing library entries")
    for entry in checksums:
        sha, name = entry.split("  ", 1)
        require(digest(root / name) == sha, f"Library mismatch: {name}")
    libs = root / "lib/src"
    return {
        "fukushima": [libs / "fukushima" / (s + ".f90") for s in
                      "ceib ceid ceie ceik ceis celbd elbd rcelbd relbd".split()],
        "slatec": [libs / "slatec" / (s + ".f") for s in
                   "cpqr79 davint dsort rpqr79 slatecroutines".split()],
        "specfun": [libs / "specfun" / (s + ".f90") for s in ("calci0", "calci1")],
    }


def build(out, native=False):
    # The historical gcc-release variant used -march=native and link-time
    # optimization. Never distribute the resulting host-specific executables.
    # CPQR79 receives pairs of reals as complex values in this archived version.
    # GNU LTO diagnoses the implicit interface and recommends disabling alias assumptions.
    target = ["-march=native", "-flto=1", "-fno-strict-aliasing"] if native else []
    flags = [*FLAGS, *target]
    out = out.resolve()
    require(not out.exists() and not out.is_relative_to(ROOT / "coursework"), "Choose a new build folder")
    verify_manifest()
    compiler = shutil.which(os.environ.get("MPIFC", "mpifort"))
    require(compiler, "Install GNU Fortran and an Open MPI development package (mpifort)")
    ver = subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]
    require("GNU Fortran" in ver, "Use the GNU Fortran Open MPI wrapper")
    src = VENDOR / "src"
    work = out / "objects"
    work.mkdir(parents=True)
    revision = json.loads((REFERENCE / "deliverables/20MW/provenance.json").read_bytes())["git_commit_QuaLiKiz"]
    # Equivalent of the Makefile's generated version module. Keep host paths out.
    version = {"CLOSEST_RELEASE": "2.8.7", "GITBRANCHNAME": "archived-source",
               "GITSHAKEY": revision, "COMPILER_VERSION": ver,
               "REPOSITORY_ROOT": "vendor/QuaLiKiz", "HOSTFULL": "local-rebuild"}
    source = "module qlk_version\nimplicit none\n"
    for k, v in version.items():
        source += "character(len=*), parameter :: QLK_" + k + "='" + v.replace("'", "''") + "'\n"
    (work / "qlk_version.f90").write_text(source + "end module qlk_version\n", encoding="utf-8")
    sources = [src / (name + ".f90") for name in MODULES]
    libraries = support_sources()
    # As in the three upstream rules.make files, only SLATEC promotes default reals.
    for lib, group in libraries.items():
        opts = flags + ["-std=legacy"] if lib == "slatec" else ["-O2", "-fopenmp", "-fPIC", *target]
        subprocess.run([compiler, *opts, "-c", *map(str, group)], cwd=work, check=True)
    cmd = [compiler, *flags, "-I" + str(src)]
    subprocess.run([*cmd, "-c", "qlk_version.f90", *map(str, sources)], cwd=work, check=True)
    objs = ["qlk_version.o", *(name + ".o" for name in MODULES)]
    objs.extend(f.stem + ".o" for files in libraries.values() for f in files)
    binaries = {"QuaLiKiz": src / "qlk_standalone.f90", "qlk_repeat": REFERENCE / "src/qlk_repeat.f90"}
    for target, driver in binaries.items():
        subprocess.run([*cmd, str(driver), *objs, "-o", str(out / target)], cwd=work, check=True)
    result = {"compiler": ver, "flags": flags, "revision": revision,
              "inputs": {f.relative_to(ROOT).as_posix(): digest(f) for f in
                         [*sources, *binaries.values(), src / "preprocessor.inc",
                          *(f for files in libraries.values() for f in files)]},
              "binaries": {name: digest(out / name) for name in binaries}}
    (out / "build.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"OK  {ver}, built QuaLiKiz and qlk_repeat at {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reproduced/build"))
    parser.add_argument("--native", action="store_true",
                        help="Enable -march=native and link-time optimization on this CPU only")
    args = parser.parse_args()
    build(args.output, args.native)
