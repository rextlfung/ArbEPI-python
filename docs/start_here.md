# Start here

From a sampling pattern to an activation map in seven steps. To see them all run
in a few minutes on a simulated scan, open {doc}`_notebooks/quickstart`; each
step also has a notebook of its own.

## The steps, in order

| # | Step | You do | You get | Notebook | Guide |
|---|---|---|---|---|---|
| 1 | **Configure** | set the arguments of `load_params()` in `params.py` (resolution, `TE`, `volume_tr`, `R`, `ETL`, sampling) | | {doc}`demo <_notebooks/sequence_demo>` | {doc}`generate` |
| 2 | **Generate** | `uv run python main.py --plot` | `noise.seq`, `EPIcal.seq`, `deGRE.seq`, `ArbEPI.seq`, **`scan_info.mat`** and plots in `output/` | {doc}`demo <_notebooks/sequence_demo>` | {doc}`generate`, {doc}`mask2epi` |
| 3 | **Export and scan** | `main.py --ge`, copy the `.pge` files, run all four scans, organize the files | raw ScanArchives | | {doc}`session`, {doc}`ge_export`, {doc}`ge` |
| 4 | **Preprocess** | `python -m preprocess.batch_preprocess <datdir> <seq> ...` | one `<seq>_preprocessed.h5` per EPI run: k-space, sensitivity and B0 maps | {doc}`demo <_notebooks/preprocess_demo>` | {doc}`preprocess` |
| 5 | **Reconstruct** | `python -m recon.sense <datdir> <seq> ...` (or `recon.rss` for a first look) | `<seq>_recon.h5`, `.nii.gz`: the image series | {doc}`demo <_notebooks/recon_demo>`, {doc}`your data <_notebooks/recon_custom_demo>` | {doc}`recon` |
| 6 | **Motion-correct and mask** (optional) | `python -m postprocess --recon ... --out ... --brain-mask-from <seq>_preprocessed.h5` | the corrected series, motion parameters, a brain mask | {doc}`demo <_notebooks/analyze_demo>` | {doc}`postprocess` |
| 7 | **Analyze** | `python -m analyze --recon ... --onsets ... --duration ...` | t, z and percent-change maps | {doc}`demo <_notebooks/analyze_demo>` | {doc}`analyze` |

You can enter at any step: step 5 reads k-space from anywhere
({doc}`your own data <_notebooks/recon_custom_demo>`), and steps 6 and 7 only need a
`<seq>_recon.h5`. Without a scanner, {doc}`simulate_fmri` replaces step 3 by
simulating the raw data of all four scans.

## Why four sequences

| Sequence | Purpose |
|---|---|
| `noise` | receive-chain noise only: sets the whitening matrix $W$ |
| `EPIcal` | the EPI readout with the blips off: calibrates the readout delay and the odd/even echo phase |
| `deGRE` | a dual-echo gradient echo: coil compression, sensitivity maps, the B0 field map and R2\* |
| `ArbEPI` | the accelerated 3D-EPI time series itself |

The sampling schedule never goes through the scanner. It travels in
`scan_info.mat`, which preprocessing needs to put each echo back at its
`(ky, kz)` location, so keep that file with each session's data
(`<datdir>/seqs/<seq>/scan_info.mat`).

## Environments

The stages need conflicting dependencies, so they use separate virtual
environments, all created from the same `uv.lock`. Create only the ones you use.

| Environment | Used for | Created with |
|---|---|---|
| `.venv` | sequence generation, GE export, plotting, `postprocess/`, `analyze/` | `uv sync --extra test --extra analyze` |
| `.venv-simulate` | `simulate_fmri/`, and preprocessing and recon of the simulated session (no `GERecon` needed) | `UV_PROJECT_ENVIRONMENT=.venv-simulate uv sync --extra simulate --extra preprocessing --extra recon --extra test` |
| `.venv-recon` | `recon/` (PyTorch) | `UV_PROJECT_ENVIRONMENT=.venv-recon uv sync --extra recon --extra test` |
| `.venv-preprocessing` | `preprocess/` on real scanner data (GE's proprietary `GERecon`, Python 3.10, `numpy<2`) | see {doc}`preprocess` |

The B0 map in preprocessing needs `julia` on `PATH` and, once,
`julia --project=preprocess/julia -e 'import Pkg; Pkg.instantiate()'`.

## Things that trip people up

- **`volume_tr`, `TR` and `--tr`.** A volume takes `Nshots` excitations.
  `params.TR` is the time per shot (about 50 ms), `volume_tr` the time per volume
  (about 0.5 s). `analyze --tr` and `recon --volume-tr` mean the volume; both
  default to the one the files record.
- **`R`, `ETL` and the matrix go together.** `floor(Ny*Nz/R)` must be a multiple
  of `ETL`; the error names values that work.
- **`TE` and `volume_tr` are lengthened, not rejected**, when the hardware can't
  reach them. Read the summary that generating prints.
- **PNS.** `main.py --ge` warns when predicted PNS is 80–100% of the limit (the
  scanner may refuse that) and fails above 100%. Lower the slew settings, not
  the PNS weights.
- **Order matters when generating.** `EPIcal` and `noise` read `scan_info.mat`,
  which `ArbEPI` writes (`main.py` does it in order).
- **`scan_info.mat` is HDF5 (v7.3).** Read it with `hdf5storage.loadmat` or `h5py`, not
  `scipy.io.loadmat`.
- **Warm-up frames stay in the k-space.** `n_frames_discard` records how many there
  are, and `recon.sense` starts after them (`--include-warmup` keeps them).
  `recon.rss` reconstructs every frame; drop them from its output once, in
  `postprocess` or `analyze` (`--n-discard`).
- **`uv sync` is exact**: it removes whatever the extras you name don't include. So
  `uv run pytest` after a bare `uv sync` fails with `No module named 'numpy'`.

## Where the reasoning lives

The notebooks and guides say *what to run*. For *why it is built that way*, with
the measurements behind each default, read the design notes:
{doc}`design_sequences`, {doc}`design_preprocess`, {doc}`design_recon`,
{doc}`design_postprocess`, {doc}`design_analysis`.
