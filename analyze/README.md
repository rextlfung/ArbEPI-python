# analyze/ -- task activation maps (GLM t-scores)

**Start with [`demo.ipynb`](demo.ipynb)**: motion correction, brain mask, maps, comparing
two reconstructions and scoring one against a truth, on a synthetic series; set the
paths and the paradigm in its Settings cell for your own.

Turns a reconstruction (`recon/`'s `<name>_recon.h5`) into statistic maps for a
block-design task: the t-score of a contrast per voxel and the effect in percent
of the voxel's mean signal, as NIfTI. Real data is
the point; `simulate_fmri/` uses the same GLM on simulated runs, and
`simulate_fmri/analysis.py` keeps only what needs a truth file. `score.py`
scores a reconstruction against such a truth.

## Setup

No torch, so the main environment is enough:

```
uv sync --extra analyze
```

`analyze` adds `h5py`, `nibabel` and `brainextractor` (Python >= 3.11). FSL's
own `bet`, if on `PATH`, is used instead.

## Usage

```
uv run python -m analyze --recon <datdir>/recon/sense_mslr_b0/<seq>_recon.h5 \
    --onsets 0 40 80 120 160 200 240 280 --duration 20 \
    --scales all --out <datdir>/recon/analysis/
```

- `--tr` is the **volume** TR, the time between frames, not the per-shot TR. It
  defaults to the `volume_tr` in the recon's `.json` (from `scan_info.mat`, through the
  preprocessed file); older recons don't have it and need `--tr`.
- `--onsets` are seconds from the first frame kept, and may be negative (a block
  that began before it). `recon.sense` leaves out the sequence's own warm-up
  frames unless run with `--include-warmup`; `--n-discard` drops further leading
  frames.
- `--voxel-size`: mm, if there is no `.json` next to the `.h5`.
- `--image X_recon_shrunk`: analyze an `--reg mslr` reconstruction's image before
  unshrinking (`recon.unshrink`); `analyze.compare` takes the same as
  `LABEL=<file>.h5::X_recon_shrunk`.
- `--scales`: `sum` (the summed image, default), component indices
  (`--reg mslr` runs), or `all` (the sum and every component).
- `--mask`: `auto` (FSL `bet` if on `PATH`, else `brainextractor`), `fsl`,
  `python`, `threshold` (no skull stripping), or a NIfTI mask. A phantom has no
  skull for BET to find: pass a mask or use `threshold`.
- `--q`: FDR level (0.05). `--tag`: output prefix. `--bet-frac`: BET's threshold (0.5).
- `--no-ar1`: ordinary least squares. `--drift-cutoff 0`: a linear trend in
  place of the DCT drift terms.
- Several conditions or a custom contrast: the Python API,
  `analyze.run.analyze_recon(path, ExperimentParams(...))`.

Outputs in `--out`, per analyzed series `<label>` (`sum`, `scale0`, ...):
`<name>_<label>_{t,psc}.nii.gz` (+ `.json`), `<name>_mask.nii.gz` and
`<name>_summary.json` (the file and image analyzed, design columns, dof, the AR(1)
coefficient, the FDR-surviving |t| threshold, voxel counts).

## Input

| in `<name>_recon.h5` | shape | |
|---|---|---|
| `X_recon` | `(Nx, Ny, Nz, Nt)` | the series, complex or real |
| `X` (optional) | `(Nx, Ny, Nz, Nt, Nscales)` | components of a `--reg mslr` run; they sum to `X_recon` |

plus `<name>_recon.json` with `"fov": [x, y, z]` in **meters** (voxel size = fov / matrix)
and `"volume_tr"` in s (the default `--tr`).
`recon.sense`, `recon.rss` and `postprocess` write this; any other series can be put in it.

## Reading the maps

- `psc` is the contrast's coefficient in percent of the voxel's mean signal. The
  regressor (blocks convolved with the HRF) reaches about 1 in a long block, so it is
  the task-minus-rest change; short blocks never reach 1, so a regressor scaled to
  peak 1 (as FSL's) would give a smaller number.
- FDR is Benjamini-Hochberg, two-sided, over the mask. `|t| >= inf` in the printout
  means that nothing survives. Voxels below 1% of the mask's brightest are left out
  of the mask.
- The NIfTIs have a diagonal affine with the voxel size: **no orientation, no scanner
  or MNI coordinates**, origin at the corner voxel. Overlay them on images of the same
  grid (the mean, the mask, the deGRE); don't register or flip them by the header.
- To load them: `fsleyes mean.nii.gz <name>_sum_t.nii.gz`, or
  `nilearn.plotting.plot_stat_map("<name>_sum_t.nii.gz", bg_img=..., threshold=3.3)`
  (take the threshold from `t_p001` or `t_fdr` in the summary).
- Check the noise model in a null region (white matter): about 0.1% of its voxels
  should exceed the p = 0.001 threshold (`t_p001` in the summary).

## Reports

`analyze.report.make_report` turns a folder of maps into a Markdown report with every
plot as its own PNG (`demo.ipynb` calls it):

```python
make_report(maps_dir, base="<name>", gre_h5="<seq>_preprocessed.h5", title="...",
            paradigm=dict(task_onset_s=10, period_s=40, n_cycles=8, on_s=20))
```

`base` is the prefix of the maps; `gre_h5` provides the anatomical image
(`degre/img_echoes`). For a session whose analysis folders are named
`analysis/<res>mm_<arm>_<tag>/`, with the paradigm in `<root>/paradigm.json`,
`python -m analyze.report --root DIR [--only SUBSTRING] [--force]` does all of them
and writes an index of the reports, `analysis/stats.md` (other folders under
`analysis/` are left out of it). The time-series, split-half and test-retest
sections read the image the maps were fit to, the summary's `file` and `image`
(`X_recon_shrunk` for maps of an mslr image before unshrinking; summaries written
before `image` was recorded are taken as `X_recon_shrunk` when their folder's tag
ends in `_shrunk`). Pass `h5="<file>.h5::X_recon_shrunk"` to `make_report` likewise.

Contents: activation maps (FDR survivors over the T1-weighted GRE, at the five
strongest distinct peaks and the three most counter-active ones); time and frequency
domain (active, counter-active and inactive voxel sets: time series, cycle average,
spectrum, task / non-task power); reproducibility (odd/even cycle split half;
test-retest with the mixed-binomial model and estimated ROC). Dataset-specific drivers
stay in the dataset folder, not here.

## Comparing reconstructions

```
uv run python -m analyze.compare --recon rss=<a>/rss_recon.h5 mslr=<b>/<seq>_recon.h5 \
    --scales all --onsets ... --duration 20 --out <dir>/compare/
```

Every file is analyzed with the same design and one brain mask (from the first
file unless `--mask` is given); `maps.png` shows axial slices of the statistic,
one row per series (a multi-scale file contributes `<label>` and
`<label>/scale<i>`), on one threshold (default p < 0.001 uncorrected, from the
first series' dof). `timecourses.png` has the peak voxel and the mean of the
top n% of voxels (`--top-percent`, selected on the first series so the lines
are the same voxels; `--peak-source per_series` selects on each), the task
blocks shaded, and the power spectrum with the task fundamental marked.
`summary.txt` is the table: dof, rho, extremes (`max t`, `min t`), the mean effect in
the top n% of voxels (`psc`), FDR survivors. `--stat`, `--threshold` set what the maps
show. Python: `analyze.compare.compare_recons`, `plot_maps`,
`plot_timecourses`, `summary_table`.

## Scoring against a known truth

```
uv run python -m analyze.score <truth.h5> <recon.h5> [--json out.json] [--png out.png] [--roi N]
                           [--regressor-from task_truth.h5]
```

Compares a reconstruction with the `truth` group of a file that has one, on
magnitudes after one global least-squares scale (recon outputs are not
quantitative; one scale for all frames, so it cannot hide fluctuations). It
reports the error of the mean image and per frame, the temporal fluctuation in
non-activated voxels split into below and above 0.15 Hz, each ROI's recovered
amplitude (GLM; 1 = exact), t-score and leakage into a surrounding shell, the
false-positive rate (|t| > 3.29) of the block regressor elsewhere, and edge
sharpness relative to the truth. `--png` adds a panel (truth and recon mean,
temporal std, the block t-map) through the first ROI, or through ROI `--roi N`
with that ROI's regressor. A truth with no ROIs (a no-activation run) has no regressor of its
own: `--regressor-from` takes the false-positive regressor from the task run's truth (same
frames), and without it that key is omitted and `--png` is skipped. Python: `analyze.score.score`,
`panel`.

The truth file has, in `truth/`: `x0` (Nx, Ny, Nz; the noise-free mean image), `roi_masks`
(regions, Nx, Ny, Nz; 0/1), `waveforms` (regions, frames; zero-mean, peak 1) and the
attributes `roi_names` and `amp` (`amps`, one per
ROI, is preferred when present -- simulated regions differ in tissue mix); and
the file attribute `volume_tr` (s). `amp` is the largest excursion **from the time
average**, as a fraction: a 3% task-minus-rest difference is about 0.015. `demo.ipynb`
writes one. Two producers write it, both in
[`simulate_fmri/`](../simulate_fmri/README.md):

| producer | object, coils, field | k-space |
|---|---|---|
| `from_real.py` | a real fully sampled run's | synthesized by the recon's own operator (an inverse crime: isolates sampling, noise and prior effects, not model mismatch) |
| `session.py` | a digital brain's, with a susceptibility-derived field | raw readouts, run through `preprocess/` (estimated, not true, sensitivity and field maps) |

## What it does

| file | contents |
|---|---|
| `design.py` | `ExperimentParams`/`Condition`, the canonical HRF, `build_design_matrix` (conditions, DCT drift, constant) |
| `glm.py` | `fit_glm` (OLS or AR(1)-prewhitened), FDR/Bonferroni |
| `mask.py` | `brain_mask` (BET), `load_mask` |
| `io.py` | `read_recon` (sum and per-scale series), `save_stat_nifti` |
| `run.py`, `__main__.py` | `analyze_recon` and the CLI |
| `compare.py` | side-by-side maps, time courses, spectra and a summary table for several series |
| `score.py` | `score`/`panel` and `python -m analyze.score`: a reconstruction against a known truth (error, fluctuation in/out of band, activation amplitude/t/leakage, edge sharpness) |

**Design.** Each condition is its blocks convolved with SPM's canonical HRF
(exactly, via the HRF's running integral), sampled at frame centers. Nuisance
terms are SPM's: a constant and the DCT cosines of period longer than
`--drift-cutoff` (128 s), `floor(2 T / 128)` of them for a run of T seconds.
Drift is far below a block task's frequency (a 20 s / 20 s task is 0.025 Hz;
the cutoff is 0.0078 Hz); the terms take up slow scanner and physiological
drift that would otherwise inflate the residual.

**Noise model.** Reconstructed fMRI residuals are autocorrelated, and a plain
t assumes they are not. AR(1) prewhitening estimates one coefficient pooled
over voxels, as SPM does, and whitens data and design by the exact AR(1)
filter before an ordinary fit; degrees of freedom are `nt - rank(X)`. Two
simplifications relative to SPM12: the coefficient is the pooled lag-1
autocorrelation of unit-variance residuals iterated to convergence
(Cochrane-Orcutt), not a ReML fit of AR(1) plus white noise. It is global, not
per voxel as in FSL's FILM. A recon with a temporal penalty can leave
residuals that are not AR(1), so check `rho` and a null region before trusting
thresholds.

**No z-scores.** The maps and reports give t and its dof. A z map (the normal
quantile with the same tail probability) holds the same information as the t map.

**Scales.** The summed image is analyzed as `|X_recon|`. A component of a
multi-scale low-rank reconstruction is not a magnitude image (the dynamic
scale has nearly zero mean), so it is projected on the phase of the summed
image's temporal mean, `Re(X_s conj(phi))`, which keeps signs and is linear in
the components. The percent change of every scale is relative to the summed
image's mean signal, so the scales' effects are on one axis. Reading the
result: a task response in the local scale and none in the global scale is
what a background/foreground separation predicts.

## Not here

Group-level statistics, motion regressors (`postprocess/` writes the parameters, the
GLM does not use them), and cluster-level correction.
