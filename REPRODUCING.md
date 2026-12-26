# Reproducing the ITER ramp-up experiments

[Project overview](README.md) · [中文复现指南](REPRODUCING.zh-CN.md) · [Setup](#environment) · [Evaluation](#evaluate) · [Training](#train) · [Point data](#points) · [References](#reference) · [Figures](#figures) · [Tolerances](#limits) · [Earlier experiments](legacy/reduced_transport/README.md)

Run commands from the root of a fresh clone. Record `git rev-parse HEAD` with your results. Use a new output directory for each run and keep the original `coursework/` tree unchanged. The main numerical inputs and weights are ordinary Git files. The optional superseded-grid check has a separate scope in [Section 7](#limits). CPU users can run the numerical audit without a GPU. Use an ordinary, non-root account.

| Question | Starting material | What the command recomputes |
| --- | --- | --- |
| Do the published numbers follow from the predictions? | Archived forecasts, point inputs and model parameters | `tools/reproduce.py` runs NumPy inference and reconstructs the tables |
| Can the chosen networks drive the solver? | Original checkpoints and reference states | `pipeline.py frozen` repeats coupled predictions and compares results |
| Does the training procedure reproduce the result? | Pretrained QLKNN, training and validation data, fixed schedules | `pipeline.py retrain` fits new weights before evaluation |
| Can I regenerate the inputs? | Geometry, public QLKNN and database subset, accepted time grids | Query generation, nearest-neighbour selection and three forms of reference integration are separate commands |

<a id="environment"></a>
## 1. Environment

To verify the published numbers on a fresh Linux machine, start here. The quick route reads original forecasts and runs new point predictions with NumPy. It does not need JAX, a GPU, Git LFS, a cloud login or the full Zenodo download.

```bash
git clone --depth 1 https://github.com/2023011182/TORAX-QLKNN.git
cd TORAX-QLKNN
python3.13 -m venv .audit
source .audit/bin/activate
python tools/verify.py --release
python -m pip install -r requirements.txt
python tools/reproduce.py
python -m unittest discover -s tests -v
deactivate
```

Before editing, use `python tools/verify.py --release` with Python's standard library. It verifies the [checkout index](provenance/checkout.sha256) for all tracked files outside `coursework/` except that index itself, then verifies the 1,187 formal files against the [archive index](provenance/coursework.sha256). Extra output directories are ignored. To check just the experiment after editing documentation or launchers, omit `--release`.

Look for `reproduced/numbers/summary.json`, `supplement.json`, `per_frame.csv`, `feedback.svg`, `pointwise.csv` and the six CSVs in `tables/`. Expected counts are 1,187 formal archive entries, 55 table rows, 960 scored time points and 256,000 point predictions. The relative score reduction for the point-tuned pair is about 1.263849%. For a second run, pass `--output ../another-audit`.

### Physics and training environment

Use Python 3.13 on 64-bit Linux, including WSL2. On Windows, keep the clone and work directories on the Linux filesystem for faster repeated file checks. The [quick check](README.md) also runs on native Windows. Installation requires access to PyPI or a mirror with the pinned releases. The numerical experiments use local inputs after installation.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python tools/setup_environment.py cpu
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=true
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -c "import jax, torax, numpy; print(jax.__version__, numpy.__version__, jax.devices())"
python -B -m unittest discover -s tests -v
```

If you only need the point selection, figures and audits, use `python tools/setup_environment.py analysis` instead. For a CUDA 12 installation, create a separate venv, use `python tools/setup_environment.py cuda12` and unset `JAX_PLATFORMS`. Confirm the GPU with `jax.devices()`. The CPU runs in [the verification record](provenance/reproduction.json) do not establish compatibility with every driver or GPU.

The installer reads the [original lock](coursework/configs/requirements.final.lock.txt), checks its SHA-256, drops the old machine's local path and selects the relevant pinned dependencies. The reference runner imports the bundled QuaLiKiz Python tools. It needs no original cloud mount. The launcher copies TORAX 2.0.0 into a temporary directory and verifies the two interfaces before using the archived versions. Use the launchers below to avoid changing the installed package. Do not run Python with `-O`. Some original safety checks use assertions. Review the source and trust the checkout before loading the archived Pickles or executing native code.

Run a first 20 MW example to check the environment and NetCDF export.

```bash
python examples/iter_rampup.py --output ../example20 --check
```

This example couples the pretrained QLKNN to the unmodified TORAX 2.0.0 installation. It reopens the new NetCDF and checks every exported field against memory. The optional `--check` also compares **5,494 values** in 41 frames with a [previous CPU run](examples/iter_rampup_cpu.npz), using elementwise `rtol=1e-7` and `atol=1e-9`. In `/profiles`, temperatures, electron density and poloidal flux include both boundaries and 25 cell centres. The total turbulent ion thermal diffusivity is on 26 faces. The comparison excludes separate component outputs with the same field name. This early example has a fixed 2 s interval and is independent of the accepted QuaLiKiz reference trajectories.

Reserve several GB for the environment, a fresh clone and run directories. Full-precision training retains the differentiated solver state in memory. In a small WSL VM run the large stages sequentially. JAX compilation takes time on first use. Setting an optional `JAX_COMPILATION_CACHE_DIR` to a **private** local folder can help repeated runs.

For scale, the CPU check used a 1.5 GiB Linux environment. Two completed working directories occupied about 338 MiB (`frozen`) and 378 MiB (`retrain`) each. This excludes the clone, compiler, JAX cache, reference replays and optional database. The following are wall times for specific stages on this WSL2 machine. They were recorded across separate invocations, sometimes alongside other jobs. They are not a benchmark or an estimate of the total time for all workflows.

| Measured stage | Minutes |
| --- | ---: |
| Environment already installed, first four training stages through pointwise fitting | 2.7 |
| Second independent fit, paired stage only | 49.2 |
| Frozen models, `heldout` through `compare` | 58.6 |
| Fresh models, `heldout` through `compare` | 55.4 |
| Additional analyses after evaluation | 52.0–113.4 |

The lightweight checks in Section 1 skip all of those stages. A fully coupled QuaLiKiz rerun has a separate cost. [Section 5](#reference) describes how to check the solver with much less computation.

<a id="evaluate"></a>
## 2. Rerun the eight fitted models in TORAX

```bash
python tools/pipeline.py frozen ../frozen --strict
cat ../frozen/comparison.json
```

This mode verifies the checkpoints and model-selection record and reruns the original held-out cases. It does not copy archived forecasts as new predictions. Under `../frozen/qlk_experiments/`, inspect the following.

| Output | Meaning |
| --- | --- |
| `metrics/trajectory_metrics.json` | Original 16-step limit per 2 s. The published run completed 20 of 24 forecasts. Incomplete trajectories keep their last valid time. |
| `metrics/step_count_diagnostic/summary.json` | Raise the limit to 128 and retain the same weights. All 24 published trajectories reached 80 s. This is the main like-for-like comparison. |
| `validation/reselect128_ADYL01/` | Check all seven saved updates for each of six training paths at 19 MW, now using the 128-step limit. |
| `validation/reselect128_ADYL01/retest/summary.json` | Evaluate again at 17, 21 and 23 MW with those reselected weights. |

The root-level `profile_comparison.csv` checks the full arrays over the common valid prefix for 72 power and path combinations, including partial trajectories. The separate `comparison.csv` pairs new and published temperature and density errors and scores for 48 full-length evaluations. `comparison.json` reports the original 24 outcomes separately, all eight networks on 4,000 held-out rows, all 42 validation candidates at each step limit, changed checkpoint choices and the main effect size. Run `python tools/compare_run.py ../frozen --strict` to return a nonzero exit code on numerical or selection discrepancies. An interrupted original 16-step trial must reproduce its completion flag and last valid time. An interrupted 128-step trial fails the full-length comparison.

### Export new paper tables from your own run

After either pipeline reaches `compare`, generate the six tables and the time-resolved feedback figure from **that run**. The command reads the seven released reference datasets, the actual 19 MW validation results, training histories and the new held-out forecasts. In `frozen` mode the training histories belong to the original checkpoints. The pipeline never repeats training in this mode.

```bash
python tools/report_run.py ../frozen --strict
# After training a new model set, run this in the same checkout.
python tools/report_run.py ../fit
```

Open `paper-tables/` under the corresponding run. It contains `tables/`, `per_frame.csv`, `feedback.svg`, a summary, and `differences.csv`. The latter reports the one-based data row, column, published value and new value. Use `--output ../new-tables` to keep a previous export. Here `--strict` checks printed precision after excluding `runtime_ms`. This test and the numerical tolerances used by `compare_run.py` answer different questions.

In the [frozen run](provenance/cpu/frozen/paper-tables/summary.json) only timing values changed. In the [new fit](provenance/cpu/retrain/paper-tables/differences.csv), 68 non-timing cells changed. Five were in the validation table, 24 in the original 16-step test, 28 in the retest of the two random initializations, and 11 in the 128-step mean table. The grid and feedback tables matched. Several cells describe the same interrupted forecast. A cell count is not a count of independent experiments. The bundled checks also rescore 960 frames in each CPU run and verify the mean and feedback tables directly from its predictions.

### Trace each training target to a native restart

```bash
python tools/check_restarts.py ../restart-audit.json
```

This checks every original state and post-processing pair against the five fields in the numerical exports. It also checks byte identity between the four training or validation packages and the corresponding accepted references. The original `train_joint.make_windows` function constructs 117 training and 39 validation windows. Each four-second window contains two restart anchors and two future profile targets. The check repeats the state ordering, targets, timings, spatial mask and normalization checks. The three test powers are never used to fit the scales or construct training windows.

To inspect native states generated by a new integration, add `--export-frames` to an 80 s **fine** grid run. The following example is cumulative with Section 1.

```bash
python tools/replay_reference.py ../native20 --recorded-transport --power 20 \
  --grid fine --full --strict --export-frames
python tools/check_restarts.py ../native20.json --replays ../native20
```

The second command accepts several replay directories. With 18, 20 and 22 MW all present, it also recomputes the three training scales from the new states. Open only trusted local Pickles. The tool compares dynamic arrays by their full field names. Saved total coefficients do not uniquely determine the individual core, pedestal and boundary-patch contributions. The report distinguishes missing contributions from differences in shared arrays, including derived post-processing rates. These auxiliary fields are reported separately from the five profile tests. The archived packages retain the original components. Each new `replayed_states_2s.pkl` carries `verified=False` so it cannot silently replace an accepted training package.

<a id="train"></a>
## 3. Repeat training and testing

```bash
python tools/pipeline.py retrain ../fit --diagnostics
```

This is the long run. To divide it at a stage boundary, use a new work directory and run these commands instead.

```bash
python tools/pipeline.py retrain ../staged --stop point
python tools/pipeline.py retrain ../staged --start paired --stop parameters
python tools/pipeline.py retrain ../staged --start release --diagnostics
```

The first part checks the QLKNN and TORAX forward passes. Pointwise fitting tests learning rates of 10⁻⁵ and 3 × 10⁻⁵, with 1,000 updates per rate and batches of 128. The archived selection is update 975 at the second rate. Two controls receive no trajectory training.

The second part checks analytical gradients against finite differences and trains six trajectories of weights. Each single-step/multi-step pair begins with identical parameters, initialized from published QLKNN, from pointwise tuning, or randomly with Glorot kernels and zero biases. All layers of all eight subnetworks participate. Each path takes 120 Adam updates, with step size 10⁻⁶, a global gradient norm cap of 1 and a pointwise auxiliary loss weighted by 0.1. A fixed schedule and seed 20261210 keep paired windows and batches aligned. Each start has a checkpoint at update zero and then every 20 updates. When no validation trajectory reaches 80 s the original rule uses the final step and records the failure. A complete validation run at an earlier step can therefore change the selection. See [protocol](coursework/qlk_experiments/configs/comparison_protocol.json), [training code](coursework/qlk_experiments/src/paired_training.py) and [archived selection](coursework/qlk_experiments/checks/locked_models.json).

* Training uses 18, 20 and 22 MW. Each 80 s run has 41 frames at 2 s spacing. Three consecutive frames form a 4 s window. Stride one yields 39 overlapping windows per power and 117 total, drawn from three distinct simulations.
* Validation uses only 19 MW. Both training methods compute errors at +2 and +4 s. For the second interval, single-step training restarts from the reference at +2 s. Multi-step training feeds back its own state. Either interval can require many internal solver steps.
* Testing uses 17 and 23 MW for extrapolation and 21 MW for interpolation. The launcher withholds these trajectories and the point-test labels from the training directory until it verifies the protocol, schedule, gradients, three completed pairs and eight selected snapshots. Training stops if it detects released test data in the working tree.

The last part runs the same evaluations as `frozen`. A new fit creates a new checkpoint manifest. Drivers that originally pinned the published manifest instead pin the verified new manifest in separate files. The launcher records these changes in `qlk_experiments/logs/*_binding.json`. Original files remain intact. `--diagnostics` adds reference sensitivity, threshold crossings, profiles, validation horizons and fixed-window gradient comparisons. To add these after a successful standard run, use `python tools/pipeline.py retrain ../fit --start sensitivity --diagnostics`.

Compare the optional analyses after a completed diagnostic run. Use the same command with `../frozen` after `python tools/pipeline.py frozen ../frozen --start sensitivity --diagnostics`, if the ordinary frozen run has already finished.

```bash
python tools/compare_diagnostics.py ../fit
```

This writes `diagnostics_comparison.json`. It separates missing and additional records from numerical differences on common cases. It checks the common threshold scans, coarse versus fine reference sensitivity, the paper profile summaries, the three forecast horizons of each model at 19 MW, 64 horizon arrays, and 117 fixed-weight gradient comparisons for each of three initializations. Failed windows remain in the comparison. Use `--strict` to fail on any discrepancies. The command only creates a new report, so retain or rename any earlier comparison first.

The following counts are from the two optional diagnostic runs. “Matching” refers to records common to both sets and within tolerance. Missing or additional records are counted separately in `additional_diagnostics` in the [verification report](provenance/reproduction.json).

| Post-selection comparison | Original rows | Frozen weights, matching / common | CPU retraining, matching / common |
| --- | ---: | ---: | ---: |
| Reference sensitivity | 42 | 42 / 42 | 31 / 38 |
| Common threshold summaries | 3 | 3 / 3 | 3 / 3 |
| Profile and error summaries | 264 | 264 / 264 | 189 / 238 |
| Validation horizons | 24 | 24 / 24 | 15 / 24 |
| Horizon arrays | 64 | 64 / 64 | 52 / 64 |
| Initial gradient windows | 351 | 349 / 351 | 349 / 351 |

Differences in trajectory completion affect the number of available profile records. The new fit has 240 records, 238 of them comparable to the original run. For both CPU experiments the same two gradient comparisons differed from the original, in randomly initialized 20 MW windows starting at 74 and 76 s. For the latter the multi-step calculation took ten internal steps compared with six originally. These tests use the **initial** weights. The frozen experiment therefore passes the primary prediction comparison but fails the optional `compare_diagnostics.py --strict` check. The result does not identify a single source of the discrepancy.

### Check repeatability on a single machine

To distinguish variation across machines from variation between runs on the same CPU, hold the environment, thread limits and all inputs fixed. After `../fit` has finished, run the training stages again in a separate directory.

```bash
python tools/pipeline.py retrain ../another --stop parameters
python tools/check_training_repeat.py ../fit ../another --output ../repeats.json
```

The comparison checks the ordered parameter digests of 42 checkpoints, their exact validation scores and last valid times, the eight selected models and gradient probes. It excludes elapsed time and Pickle file metadata. Use `--strict` to require exact agreement. To compare the original run against your first CPU fit, pass `coursework ../fit` as the two directories.

Two independent training runs in the same Linux CPU environment produced identical parameter digests for all 42 candidates, identical 19 MW validation records, the same eight selected models (step and digest) and identical gradient probes. See the [two run records](provenance/cpu/repeats.json). In the separate comparison to the original cloud run, 4 of 42 candidate parameter digests matched, 11 of 42 validation records were exactly equal and 7 of 8 final step numbers agreed. Only the unchanged pretrained model had an identical final parameter digest. These are exact comparisons. Numerically close forecasts can pass the tolerance tests in [Section 7](#limits) even if a digest changes.

Stage order for recovery is `prepare → network → solver → point → paired → train-audit → parameters → release → heldout → metrics → test-cap → validation-cap → reselect → retest → compare`. Frozen mode replaces the first five with `frozen`. Use `--start` only at a known stage boundary with the same mode and directory. If an interrupted stage has left inconsistent outputs, retain that directory for inspection and start a new run. Check `comparison.json` even when the command exits successfully. By default the report preserves small cross-platform differences. Add `--strict` to make the comparison fail on a mismatch.

<a id="points"></a>
## 4. Rebuild the pointwise data

```bash
python tools/rebuild_queries.py --output ../queries
python tools/rebuild_points.py --queries ../queries --output ../points
```

The first command runs the baseline TORAX + QLKNN solver for all seven powers and compares the resulting local inputs with the archived query arrays. The second uses those newly generated arrays. To select points without TORAX, omit `--queries ../queries` to use the archived queries. Both paths use the grid axes in [data/public](coursework/data/public). It verifies candidate IDs and ordering before joining archived labels, then checks group assignment, filters, masks, features, targets and scales. The [18,978 candidate rows](coursework/data/public/selected_indices.npz) have all thirteen sets of raw labels and quality values in the same directory. The expected split is **6,653 / 3,247 / 4,000** rows in **298 / 141 / 170** disjoint background groups. This subset contains the data used by the experiments.

To audit the labels against their original source, obtain [Zeffcombo_prepared.nc.1 (12.58 GB)](https://zenodo.org/records/3497066/files/Zeffcombo_prepared.nc.1?download=1) from the original [QLKNN10D training set](https://zenodo.org/records/3497066). Keep it outside the checkout. The reader checks the recorded length of 12,584,525,386 bytes and MD5 `ad5b69e2e670f33c48b5e8242e4c0196` before reading the selected rows. This optional download is the entire public database. It is not required to repeat fitting.

```bash
python tools/rebuild_points.py --output ../points-from-zenodo --database /path/to/Zeffcombo_prepared.nc.1
```

The point database was generated with QuaLiKiz 2.4.0. The time-dependent references used QuaLiKiz 2.8.7. Their labels serve different purposes.

<a id="reference"></a>
## 5. Reintegrate the physical references

Each power from 17 to 23 MW has a coarse and a fine time grid. The **14 accepted grids contain 70,881 internal steps**. An internal step is typically much shorter than the 2 s sampling interval. Each run uses the original TORAX configuration, the initial condition, the stored time coordinates and the stabilized variable-step SBDF2 update. It advances without resetting to a saved profile. Only after the integration does the script compare the computed fields with the original states. The original adaptive search for step sizes, accepted intervals and rejected-step diagnostics are in [qlk_reference](coursework/qlk_reference).

| Input to TORAX | How to select it | What is tested |
| --- | --- | --- |
| Four turbulent transport coefficients on 26 faces | `--recorded-transport` | The finite volume evolution conditional on the recorded coefficients. Fastest. |
| Three spectral fluxes on 17 active faces | `--recorded-flux` | Flux conversion and subsequent evolution. The transport coefficients change with the evolving state. |
| A new QuaLiKiz calculation at each distinct state | `--build ../qlk-build` | The coupled solver on the accepted time grid. Requires MPI and substantially more compute. |

### A. Replay the stored transport coefficients

```bash
python tools/replay_reference.py ../ref20 --recorded-transport --power 20 --grid coarse --full --strict
```

The [adapter](tools/recorded_transport.py) reads time, ion and electron thermal diffusivities, particle diffusion and convection. It supplies the total turbulent coefficients without reconstructing their component decomposition. Run this loop in Bash for the full check. It stops at the first failed check and leaves the report for inspection.

```bash
set -e
for power in 17 18 19 20 21 22 23; do
  for grid in coarse fine; do
    extra=()
    if [[ "$power" == 22 && "$grid" == fine ]]; then
      extra=(--boundary-file inputs/diagnostics/22MW_fine.json)
    fi
    python tools/replay_reference.py "../grid-$power-$grid" \
      --power "$power" --grid "$grid" --recorded-transport --full --strict "${extra[@]}"
  done
done
```

Using only the original coefficient records, 13 of the 14 grids passed the 10⁻⁷ relative L2 tolerance. On the 22 MW fine grid, a difference first exceeded this threshold at 26.754464 s. The largest relative difference reached 9.4281 × 10⁻⁵ in ion temperature. Four interval starts in the interleaved acquisition log have additional evaluations. A single value per time coordinate cannot represent both evaluations at such a boundary. The loop above supplies four newly evaluated spectra at 26.75, 27.5, 28 and 78 s, in addition to the recorded coefficients. The maximum difference on that grid then fell to 6.37 × 10⁻¹⁰. All 14 replays passed. These comparisons test repeated execution at a fixed time step sequence. The paper's 1% criterion compares two different step sizes and uses volume weighting.

The [error table](provenance/reference/transport.csv) records the largest spatial relative L2 discrepancy, its time, and the first time the discrepancy exceeded 10⁻⁷ for each grid and field. An empty crossing time means that no step exceeded the tolerance. Use `python tools/check_replays.py transport` to recompute the table from the stored stepwise errors, or `python tools/check_replays.py transport ../grid-{17..23}-{coarse,fine} --output ../transport-errors` in Bash to reconstruct it from your 14 integrations. The 22 MW fine case uses the four extra spectra in the loop above.

The [additional input](inputs/diagnostics/22MW_fine.json) contains no target profiles. Inspect it with `python tools/boundary_flux.py`. To evaluate the four inputs yourself, first complete [the local build](#build), then run the following.

```bash
python tools/replay_reference.py ../live22-extra --power 22 --grid fine \
  --recorded-transport --refresh-boundaries --build ../qlk-build --cores 2 --full --strict
python tools/boundary_flux.py --export ../live22-extra ../new-boundaries.json
```

`--refresh-boundaries` is specific to logs with interleaved coarse and fine steps. It checks the complete acquisition index pattern and rejects a non-interleaved schedule such as the 20 MW run. For 20 MW use the plain replay in the loop above.

### B. Recompute the conversion of spectral fluxes

To separate the flux conversion itself from the effect of propagating a changing state, start with **one independent conversion at each original frame**.

```bash
python tools/check_conversion.py --strict
python tools/check_conversion.py ../my-conversion.npz --run --strict
```

The first command only needs NumPy and checks the [independent coefficient arrays](provenance/reference/conversion.npz). The second needs the Linux physics environment and calls TORAX on every saved state with its recorded QuaLiKiz ion heat, electron heat and particle flux. The test compares the total thermal diffusivities, particle diffusion and convection at all 26 faces with the original coefficients. Here **all 29,848 entries** (7 powers × 41 frames × 4 channels × 26 faces) were exactly equal. The elementwise test uses `rtol=1e-7` and `atol=1e-9`. No trajectory is propagated during this test.

The next command advances the state continuously.

```bash
python tools/replay_reference.py ../flux20 --recorded-flux --power 20 --grid fine --full
```

This supplies the recorded ion heat, electron heat and electron particle fluxes to the TORAX conversion routine. The applied flux no longer responds to the evolving simulated state. Recompute the [full comparison](provenance/reference/flux.csv) on all 14 grids in Bash.

```bash
for p in {17..23}; do
  for g in coarse fine; do
    python tools/replay_reference.py "../flux-$p-$g" --power "$p" --grid "$g" --recorded-flux --full
  done
done
python tools/check_replays.py flux ../flux-{17..23}-{coarse,fine} --output ../flux-errors
```

Across 70,881 internal steps, nine grids passed the 10⁻⁷ profile criterion. The coarse grids at 19, 22 and 23 MW and the fine grids at 20 and 22 MW exceeded it. At 20 MW the fine-grid electron density difference reached **2.65% at 59.88 s** despite a small linear solve residual. A residual measures how well one linear system is solved. It cannot establish that a fixed sequence of fluxes will remain consistent with the evolved state. These are sensitivity tests. Keep the original targets for training. To inspect the stored time series with NumPy alone, run `python tools/check_replays.py flux`.

<a id="build"></a>
### C. Rebuild QuaLiKiz and evaluate the coupled model

On Debian or Ubuntu install GNU Fortran and Open MPI. Use the CPU environment in Section 1. The build links the archived MPI driver, 24 core modules and 16 library sources from the same [upstream revision](https://gitlab.com/qualikiz-group/QuaLiKiz/-/tree/c4c85108fbc9a39695e29f74b179e209e6cd034d). The default build omits machine-specific `-march=native` flags. [Library hashes](provenance/qualikiz-libraries.sha256) and `build.json` identify the source files. Build on the target machine. The archived `qlk_repeat` driver contains AVX-512 instructions. The i9-13900HX used for the Linux CPU checks here reports AVX2 and no AVX-512. Running the cloud binary can cause an illegal instruction. Use the default build on such machines and avoid `--use-archived`. The recorded-coefficient and recorded-flux modes do not execute this binary.

```bash
sudo apt-get install gfortran libopenmpi-dev openmpi-bin
python tools/build_qualikiz.py --output ../qlk-build
python tools/check_qualikiz.py --build ../qlk-build --cores 2
python tools/replay_reference.py ../live20-short --power 20 --grid coarse \
  --steps 7 --cores 2 --build ../qlk-build --strict
```

The standalone check compares three flux channels at 17 radial faces. The final command advances **seven internal steps**. At 20 MW this reaches 0.0033333333 s. Use `--full` in place of `--steps 7` and choose a new folder for a complete 80 s trajectory. Repeat for each grid and power as needed. The full seven-power coupled rerun is a separate computational campaign. The recorded-coefficient checks and the independent scans below are much cheaper.

Each integration writes `states.npz` and `comparison.json`. Check the end time, step count, residuals and maximum relative L2 differences in ion temperature, electron temperature, electron density, poloidal flux and face safety factor. A live run on a different machine may accumulate numerical differences. For the original training and testing protocol, the archived `torax_states_2s.pkl` files contain complete states and post-processing objects. For optional native restarts and their limitations, see [Section 2](#evaluate).

The [seven-step comparison](provenance/reference/live.csv) covers both grids at all seven powers. It stores all five profiles at the initial state and after each step. To check these 14,112 entries without running MPI, use `python tools/check_replays.py live`. Repeat the live experiment with the compiled driver as follows.

```bash
for p in {17..23}; do
  for g in coarse fine; do
    python tools/replay_reference.py "../direct-$p-$g" --power "$p" --grid "$g" \
      --steps 7 --cores 2 --build ../qlk-build
  done
done
python tools/check_replays.py live ../direct-{17..23}-{coarse,fine} --output ../live-summary
```

The profiles matched exactly for 13 of 14 grids. The 17 MW fine-grid electron density differed by up to 2.28 × 10⁻⁵ in relative L2 norm at 0.0008 s, above the 10⁻⁷ replay criterion. Each seven-step check reached only 0.0033333 s on the coarse grid or 0.0014 s on the fine grid. It checks startup with the actual coupling, and should be interpreted separately from the full-length tests using stored coefficients.

<a id="paired-start"></a>
#### Compare the two grid orders

The paired check covers the first 0.002 s at **17 and 20 MW**. The archived spectrum IDs determine the order of five coarse steps and ten fine steps after a shared initial state. At 17 MW each coarse step precedes two fine steps. At 20 MW all five coarse steps come first. Each branch advances from its own previous state. The [bundled files](provenance/reference/start) include both starts and two additional 17 MW controls.

```bash
# Inspect the saved paired starts with NumPy.
python tools/paired_start.py --suite
# Optional Linux rerun with a locally built solver and a new output directory.
python tools/paired_start.py --run ../paired17 --build ../qlk-build --power 17 --cores 2
python tools/paired_start.py --check ../paired17/paired_17MW.npz
```

For the 17 MW fine grid the first flux discrepancy occurred at 0.0006 s and ρ = 0.56. Keeping the recorded order, using 14 MPI ranks instead of two, or enabling the [host-specific build flags](provenance/reference/start/optimized-build.json) did not remove the discrepancy. These controls do not establish the cause. To inspect all seven powers with the grids advanced independently, use `python tools/check_replays.py live` as above. To generate a new paired start for any power from 17 to 23 MW, set `--power` and choose a fresh directory with `--run`.

<a id="resume"></a>
#### Restart a long live run

For a restartable integration use [live_segments.py](tools/live_segments.py). It uses the same archived time coordinates, full-contour MPI driver and SBDF update as the direct live mode. A fresh MPI worker and scratch directory are created for every distinct state. This costs more than keeping one worker alive. The launcher stores simulation states, the history for the variable-step formula, and the last newly computed spectrum. This allows the original solver to reuse the result when the previous output is evaluated again as the next step's input. Only the final comparison reads the saved target profiles.

```bash
# One continuous call, then four invocations in a separate directory.
opts=(--build ../qlk-build --power 20 --grid coarse --cores 2)
python tools/live_segments.py ../continuous20 "${opts[@]}" --steps 7
python tools/live_segments.py ../live20 "${opts[@]}" --steps 1
python tools/live_segments.py ../live20 "${opts[@]}" --resume --steps 2
python tools/live_segments.py ../live20 "${opts[@]}" --resume --steps 5 --block-size 2
python tools/live_segments.py ../live20 "${opts[@]}" --resume --steps 7
python - <<'PY'
import numpy as np
with np.load("../continuous20/through_000007/states.npz") as x, np.load("../live20/through_000007/states.npz") as y:
    assert set(x.files) == set(y.files)
    for field in x.files:
        np.testing.assert_array_equal(x[field], y[field])
    print("Identical entries including time", sum(x[k].size for k in x.files))
PY
```

To take the segmented run to 80 s, replace `--steps 7` by `--full` in the last `--resume` command. Use a different directory for each power and grid. Only resume your own trusted local checkpoints. The launcher checks the grid, driver, package versions, scripts, MPI rank count and checkpoint chain. Leave these unchanged and keep a single writer per directory. Each completed block is published by renaming a temporary directory. By default, blocks contain 25 internal steps or the shorter tail of the request. Reduce `--block-size` to save more frequently. If an invocation is interrupted, repeat it with `--resume`. Work in an unfinished block must be recomputed.

Complete blocks are under `block_*/`. The combined arrays and comparison for seven steps are in `through_000007/states.npz` and `through_000007/comparison.json`. A completed solver process can still exceed a numerical tolerance. Use `--strict` to make a relative L2 difference above 10⁻⁷ return a nonzero exit code.

On the 20 MW coarse grid, [the independent continuous and resumed runs](provenance/reference/live20/check.json) matched all **1,008 profile entries** in the initial state and seven steps, plus eight times. The final time is 0.0033333333 s. These values also match the archived profiles and the direct live run. The test crosses a step-size change. It gives no bound on restart errors over 80 s.

**Why isolate workers?** In a preliminary attempt that kept a worker alive within each process, a restart after step 2 reproduced the profiles through step 4. At step 4 (0.0016 s), all 20 recorded input channels agreed at the 17 active faces, yet three fluxes differed at ρ = 0.32. The relative L2 difference in ion temperature at step 5 was 6.32 × 10⁻⁵. The [control arrays](provenance/reference/live20/worker_history.npz) preserve this discrepancy. To test whether evaluation order explains it, repeat the sequences `[0,1,2,3,4]`, `[0,3,4]` and `[4]`, where indices refer to the initial state and the first four coarse-grid outputs.

```bash
# Read the recorded comparison using only NumPy.
python tools/check_worker_history.py --check provenance/reference/live20
# Repeat nine solves using your own executable in the Linux environment.
python tools/check_worker_history.py --run ../order --build ../qlk-build --cores 2
```

The [53 binary inputs](provenance/reference/live20/order.json) for the final scan were byte-identical across the three repeat sequences. All three repeats returned the uninterrupted run's flux. The original discrepancy could not be attributed to order alone. In the report, `exact_control.restart=false` means the repeat did not reproduce the earlier discrepant spectrum.

<a id="flux"></a>
### D. Recheck the 287 snapshots independently

```bash
python tools/recheck_fluxes.py ../scan-inputs
python tools/recheck_fluxes.py ../one-scan --run --powers 17 --times 6 --build ../qlk-build --cores 2
python tools/recheck_fluxes.py ../live-scans --run --build ../qlk-build --cores 2
```

The first command reconstructs the scan inputs directly from the saved state at every sampling time, including 0 s. It checks the five state fields against the NPZ exports. Every `inputs_<power>MW.npz` contains the 20 input channels on all 26 faces. Run `python tools/check_scans.py ../scan-inputs --only-inputs` to compare all 287 original input SHA-256 values, the spectrum IDs and the subset of 17 active faces. All 287 matched here. Nine archived input arrays also matched exactly on direct numerical comparison. With `--run`, the MPI driver computes new fluxes at each supplied state. These are independent evaluations. They do not advance the plasma in time. Each `scans_<power>MW.npz` contains the active input slices, augmented with new fluxes when `--run` is set. Inspect `summary.json` and `comparison.csv`, which include exact matches, numerical matches and differences for each channel.

Scan-by-scan agreement is assessed separately from the integration checks. A matching local flux at an archived state does not test accumulated error in an 80 s simulation.

The [portable build results](provenance/independent_flux/comparison.csv) record 222 exact matches and 224 passes out of 287 with `rtol=1e-7` and `atol=1e-9` applied to each element. On 12 frames the relative L2 difference exceeded 10⁻⁴ in at least one channel. All three channel maxima occurred at 22 MW and 70 s. They were 1.992% for ion heat, 0.321% for electron heat and 0.742% for electron particle flux. The [original cloud check](coursework/qlk_reference/deliverables/diagnostics/independent_flux_reviews) had 282 exact matches. At the five originally discrepant times the three new channel maxima differed from the original absolute discrepancies by at most about 10⁻⁶ gyro-Bohm units. The additional discrepancies on the local build are reported independently.

For the separate, earlier standalone 17 MW check at 6 s, the [26-face plan and three text outputs](provenance/standalone17) are included. The offline command checks the active faces against spectrum 901. The optional second command runs the standalone executable on all 26 faces and records discrepancies relative to both archives. The historical run used 12 MPI ranks. The reproduction used two.

```bash
python tools/check_standalone.py
python tools/check_standalone.py --run ../standalone17 --build ../qlk-build --cores 2
```

The original 6 s comparison differed on one active face at ρ = 0.72. The electron heat flux in gyro-Bohm units was 122.8030 in the coupled run and 122.8066 in the standalone output, a 0.00293% relative difference. The freshly compiled standalone executable matched the archived electron heat and particle fluxes at the printed precision. Its maximum absolute ion heat flux difference was 0.000001. The accepted inputs remain unchanged.

<a id="sampled"></a>
### E. Measure how the sampled fluxes affect the reported score

The [CPU scan package](provenance/independent_flux) contains all 287 new spectra, their 20 input channels, and paired outputs for the three test powers. Run `python tools/check_scans.py` with the lightweight NumPy environment to recompute the per-frame discrepancies, channel norms, score changes and three-power mean from those arrays. This check does not invoke MPI. For your own complete set of scans from Section 5D, use `python tools/check_scans.py ../live-scans --only-scans`.

To rerun the following sensitivity calculation, keep the live-scans directory and use the physics environment. For each test power it advances two new 80 s fine-grid solutions. The first converts the original sampled fluxes, the second converts the new fluxes evaluated at those same archived states. All non-sampled steps use the same stored transport coefficients. The predictions for all eight models remain fixed. A small effect here is specific to this intervention. It does not bound the error of a new fully coupled trajectory.

```bash
set -e
for p in 17 21 23; do
  scan="../live-scans/scans_${p}MW.npz"
  python tools/replay_reference.py "../control-$p" --power "$p" --grid fine \
    --full --recorded-transport --sampled-flux archive
  python tools/replay_reference.py "../changed-$p" --power "$p" --grid fine \
    --full --recorded-transport --sampled-flux "$scan"
  python tools/check_flux_response.py "$p" "../control-$p" "../changed-$p" \
    "$scan" "../live-scans/response-$p.json" --save-samples "../live-scans/test_${p}MW.npz"
done
python tools/check_scans.py ../live-scans
```

The final comparison computes the relative gain from the ratio of the two mean scores. Averaging the three power-specific percentages would change the result. Treat an appreciable difference between the control and the original reference as an additional source of uncertainty.

| Power | Original sampled fluxes, gain (%) | Recomputed sampled fluxes, gain (%) |
| --- | ---: | ---: |
| [17 MW](provenance/independent_flux/response-17.json) | 1.079914 | 1.079925 |
| [21 MW](provenance/independent_flux/response-21.json) | 1.336583 | 1.336645 |
| [23 MW](provenance/independent_flux/response-23.json) | 1.358858 | 1.358953 |
| Ratio of means | **1.263849** | **1.263907** |

The three controls all satisfied the 10⁻⁷ replay criterion. The changed runs exceeded that threshold. The largest relative L2 discrepancy over the five fields and all steps reached 0.1081% at 21 MW. With model predictions fixed, the gain changed by **0.000058 percentage points**. This calculation isolates the effect of replacing sampled reference fluxes and does not evaluate training with a different reference.

<a id="figures"></a>
## 6. Rebuild figures and tables

The original analysis figures and the final paper figures are two different sets. `python tools/reproduce.py` recomputes the report tables and draws the two-panel [feedback figure](results/paper/feedback.svg) from the per-frame differences. To render this figure separately, run `python tools/render_feedback.py reproduced/numbers/per_frame.csv ../feedback.svg`. Timing entries come from the original logs. New machine timings are not expected to match.

```bash
sudo apt-get install fonts-wqy-zenhei
python tools/render_figures.py --output ../plots
```

This rebuilds 11 vector PDFs from stored numerical data, checks source hashes and compares PDF bytes after removing the creation date. If the font is already available, supply `--font /path/to/wqy-zenhei.ttc`. See `same_pdf_except_date.json` for rendering differences.

For the final English and Chinese paper figures use TeX Live with TikZ, preview, CJKutf8, CJKpunct and the gbsn font. The 14 TikZ sources per language contain the paper's plotted coordinates and annotations. Compiling the galleries checks the published artwork. It does not retrain the networks or replace the plotted coordinates with a new run.

```bash
cd figures
pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode english.tex
pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode chinese.tex
cd ..
```

Each PDF has 14 pages. The early independent model has [four additional figures](legacy/reduced_transport/README.md) that can be regenerated with `python tools/render_reduced.py --output ../early-plots`. The [six tables](results/paper) have 55 rows in total. The optional `tools/extract_paper.py` is for comparison with separately held manuscript sources. No private manuscript or conference account is needed to reproduce the numerical results.

`python tools/check_figures.py` checks both editions without invoking TeX. It recomputes the 29 labels and positions in Figures 3, 7 and 10. The crossing analysis uses the same 79 ITG, 18 TEM and 76 ETG scans with common crossings in all three models. Figures 1 and 2 are schematics.

The nine remaining data figures are linked to the original PDF hashes. The [coordinate check](tools/check_plot_data.py) also reconstructs the plotted values from profiles, gradient diagnostics, accepted steps, refinement data and validation records. In each language it checks 218 series in 54 panels covering 8,345 source points and six gradient medians. It maps the data to the printed axes and compares the TikZ vertices within 0.001 bp. For seven long paths in Figures 8 and 9 the original renderer reduced the vertex count. For those paths the check measures the maximum vertex-to-polyline distance in both directions, with a limit of 0.1 bp (1 bp = 1/72 inch). These are rendering tolerances. Data and scores are checked separately at numerical precision.

<a id="limits"></a>
## 7. What counts as a match?

### Evidence from a fresh Linux CPU run

A [machine-readable report](provenance/reproduction.json) separates the following checks. This distinction matters when a different computer changes the numerical solution near a solver threshold.

The [frozen](provenance/cpu/frozen/comparison.csv) and [retrained](provenance/cpu/retrain/comparison.csv) tables show each new score beside the archived score. Each `delta_score` equals the new value minus the archived value. The corresponding profile deltas are in [frozen profiles](provenance/cpu/frozen/profile_comparison.csv) and [retrained profiles](provenance/cpu/retrain/profile_comparison.csv). Run `python tools/check_receipts.py` to check the records against the original arrays and recalculate the means, paired gains and lists of outliers. Both numerical audits run automatically in `tools/reproduce.py`.

The [frozen predictions](provenance/cpu/frozen/predictions.npz) and [retrained predictions](provenance/cpu/retrain/predictions.npz) store the numerical outputs of those CPU runs. Use `numpy.load(..., allow_pickle=False)`. The key `fixed__point_multi__21`, for example, gives 41 frames × 25 radial cells × 3 fields for the 21 MW test. Fields are ion temperature (keV), electron temperature (keV) and electron density (m⁻³). The time axis starts at zero and advances in 2 s increments. Keys beginning with `primary__` stop at the last valid frame. The prefix `reselected__` identifies the other cap-128 test. `pointwise__point_multi` gives the corresponding 4,000 × 8 point predictions in the original row order. The check re-scores all 48 complete cap-128 trajectories in each file and compares the valid portions of the primary runs. After a new run, use `python tools/prediction_bundle.py ../fit` to write your own `../fit/predictions.npz` and verify it against the comparison tables.

* **Frozen inference passed `--strict`.** All 24 primary completion flags and last valid times matched. All 48 complete evaluations at cap 128, the shared valid prefixes of 72 profile sets, the 42 candidates at both validation limits and the 256,000 point values passed their checks. The cap-16 candidate records in frozen mode come from the original training run. The cap-128 scores come from new integrations.
* **Retraining reproduced the main effect but failed the global strict test.** The two pointwise-tuned trajectories gave a 1.263849% relative improvement. The primary evaluation completed 18 of 24 runs, compared with 20 originally. At cap 128, 15 of 24 fixed-weight evaluations met the numerical tolerance. The exceptions were all powers for direct multi-step training from the public weights and both randomly initialized paths. The former's average score changed by about 0.00000040. The random single-step model selected update 80, whereas the original used the last-iterate fallback at 120. Its fixed-weight score changed from 2.679104 to 3.132847. Reselecting at cap 128 gave 2.556645. The random multi-step score changed from 2.391576 to 2.443283. A new training run can therefore produce different individual results. The program reports these discrepancies without changing the tolerance.
* **Input and figure checks.** Regenerating the queries and rebuilding the subsets recovered the recorded row IDs, labels and groups. The 11 original analysis figures, both 14-page plot galleries and four historical figures were regenerated. The earlier independent reduced model reproduced all 30 profile comparisons. See [its documentation](legacy/reduced_transport/README.md) and [the preliminary solver and pointwise records](legacy/solver_development/README.md).

To rerun the original point-fit and preliminary solver checks separately, use `python tools/replay_development.py ../development`. This independent route rebuilds the original 19 and 20 MW baselines without the test labels. It checks both pointwise learning rates, validation over three possibly overlapping subsets, forward prediction, and the first-step Jacobian and nonlinear iteration diagnostics. These calibrations use QLKNN. The original failed attempts at coupling QuaLiKiz remain identified as preliminary in [the development archive](legacy/solver_development/README.md).

The early nonlinear solver used repeated and rejected steps. The [index](legacy/solver_development/iterations/sources.csv) links 41 original names to 34 distinct archived snapshots. `tools/check_development.py` recovers all [233 recorded iterations](legacy/solver_development/iterations/residuals.csv) and checks the final norms against the 100 residual components at each snapshot without executing a Pickle. The four channel columns report scaled maxima. The last available iterate passed the 10⁻⁴ threshold in 10 snapshots. The attempts overlap. These counts cannot establish convergence of the accepted 80 s references.

### The earlier 17 MW time grid

The accepted 80 s trajectory and every training and test package are included. A separate post hoc comparison used an earlier grid through 72 s. The first 33 scored times are shared. For the remaining three old times (68, 70 and 72 s), the repository has the [original individual scores and checksums](coursework/qlk_experiments/metrics/history_sensitivity_17.json) and [474 common-time comparisons](coursework/qlk_gridcheck17/evidence/exact_time_repetition/matched.csv). The three original superseded arrays are unavailable. `tools/check_supplement.py` checks the 36 accepted frames, 33 shared old frames and the recorded scalar results. If the three originals are available, pass `--old-17 path/to/earlier.npz` with `t_s = [68, 70, 72]` and arrays `T_i_keV`, `T_e_keV` and `n_e_m3` of shape `(3, 25)`.

If you possess the original six files, place `check_68.json`, `check_70.json`, `check_72.json` and the corresponding `interval_68.pkl`, `interval_70.pkl`, `interval_72.pkl` in a separate trusted directory. Run `python tools/history17.py original ../old-files --report ../extracted` in the Linux CPU environment. The helper checks all six SHA-256 values before deserializing any restart. It writes `earlier_17MW.npz` only after the original scores pass. This recovery route is optional and has only been tested for rejection of mismatched files.

The trial identifiers in the matched-time record preserve 41 accepted intervals. Each records its end time and number of coarse steps. The original fine grid places twice as many steps in each interval, with the same `numpy.linspace` construction. `history17.py grid` checks all 237 distinct matching times, reported step widths and both checkpoint hashes. To independently integrate this historical **fine** grid, first build QuaLiKiz as in [Section 5](#build). This optional run requires 1,628 further steps. Its outputs are independent calculations and must remain separate from the original evidence.

```bash
python tools/history17.py grid
python tools/history17.py prepare ../history17
python tools/history17.py run ../history17 --cores 4 --build ../qlk-build
python tools/history17.py check ../history17 --report ../earlier72
```

Preparation reconstructs the SBDF history using the saved transport coefficients up to 66 s. The calculation starts from the unmodified state and post-processing record shared at 66 s. It then calls the full-contour solver, with no resets or interpolated targets after 66 s. To stop early, use `--until 68` or `--until 70`. The run command resumes from the last complete interval after verifying the checkpoint chain. Only use your own trusted output directory.

### Criteria and interpretation


* **Archive and table checks.** SHA-256 identifies the files. The six CSV tables must agree in every field at the published precision. Point predictions must meet `rtol=1e-9` and `atol=1e-10`. The code computes predictions before opening the stored prediction array for comparison.
* **Coupled forecasts.** For each scored time from 2 through 80 s, normalize the cell volumes over the 16 cells with `0.25 ≤ ρ < 0.90`. Compute the weighted squared error separately for each field. Divide by the square of its training scale, average over the three fields, then average over the 40 times and the three test powers with equal weights. Field RMSE uses the square root of the time-averaged, volume-weighted squared error in physical units. See [profile_stats](tools/rebuild_tables.py) and [training scales](coursework/qlk_experiments/checks/training_windows.json).
* **Main comparison.** At cap 128 with fixed weights, the pointwise + single-step and pointwise + multi-step scores are approximately 0.05672525 and 0.05600833. Compute `100 × (1 − multi/single)` before rounding to get 1.263849%. Some frames worsen. [The four time bins](results/paper/feedback_20s.csv) report single minus multi, multiplied by 1,000.
* **New numerical runs.** The comparison uses `rtol=1e-7` and `atol=1e-9` for complete scores and full-length RMSEs, and checks selection and completion separately. The reference integrator has its own `--strict` limit of 10⁻⁷ for the largest relative profile L2 difference. Repeated fitting can diverge at solver thresholds. Review the per-path, per-power deltas instead of inferring agreement from a completed process.
* **Reference limitations.** [Step refinement](results/paper/reference_grid_checks.csv) uses all 25 cells. On the 16 scored cells, the saved-frame discrepancy exceeds 1% at 20, 21 and 22 MW. The [22 MW refinement](coursework/qlk_reference/deliverables/diagnostics/local_grid_22/summary.json) found a 1.244% peak electron-temperature difference within 18–20 s. The original trajectory was kept. In the [independent flux checks](coursework/qlk_reference/deliverables/diagnostics/independent_flux_reviews/summary.json), 282 of 287 frames matched exactly. The exceptions were 17 MW at 6, 42 and 68 s, 22 MW at 70 s and 23 MW at 68 s. See the [follow-up tests](coursework/qlk_reference/deliverables/diagnostics) for local response. A successful rerun shows numerical reproducibility of this simulated experiment. It cannot establish agreement with experimental diagnostics.
