# preprocess/ — raw scanner data to reconstruction-ready k-space

Turns one sequence's raw GE ScanArchives (noise, calibration, EPI, plus the shared
dual-echo deGRE) into a single file, `<outdir>/<seq>_preprocessed.h5`, holding
everything `recon/` needs:

- zero-filled (kx, ky, kz) k-space for every frame, whitened and (optionally)
  coil-compressed, plus the fully sampled central calibration region;
- ESPIRiT coil sensitivity maps in the same coil space as the k-space;
- a B0 field map (MRIFieldmaps.jl) and an R2* map, on the EPI grid.

`demo.ipynb` walks through every step on a real dataset and is where the options
are documented and set. Start there. Ported from the MATLAB
[epi-preprocessing](https://github.com/rextlfung/epi-preprocessing).

## Layout

| File | What it holds |
|---|---|
| `preprocess.py` | `PreprocessConfig`, `preprocess()` and its stages (gridding, compression, maps, output) |
| `batch_preprocess.py` | `batch_preprocess()` and the `python -m preprocess.batch_preprocess` command line |
| `coils.py` | Noise whitening; GCC coil compression and the virtual-coil count rule |
| `epi_gridding.py` | Ramp-sampled readouts → Cartesian kx (1D NUFFT, or spline) |
| `oephase.py` | Odd/even (Nyquist ghost) phase estimation and correction |
| `smaps.py` | ESPIRiT sensitivity maps and their resize/mask/smooth/normalize |
| `b0map.py` + `julia/` | B0 field map: runs `julia/b0map.jl` (MRIFieldmaps.jl + ROMEO.jl) |
| `r2star.py` | R2* fit over the deGRE echoes (see [R2*](#r2-a-placeholder)) |
| `grid_resize.py` | deGRE grid → EPI grid (crop + edge-aligned resample; the deGRE FOV may exceed the EPI's on any axis) |
| `utils.py` | ScanArchive, `scan_info.mat` and NIfTI I/O; small numerics; QA figures |
| `demo.ipynb` | Worked example on `20260915ball/2_6x_2.4mm` |

Tests: `tests/test_preprocess_<module>.py`, plus `test_preprocess_pipeline.py`
(end to end, with fake archives), `test_preprocess_calib.py` and
`test_preprocess_delay.py` (readout-delay calibration).

## Setup

`preprocess/` runs in its own venv, `.venv-preprocessing`, because reading raw
ScanArchives needs GE's Orchestra SDK (`GERecon`), which is proprietary, not
pip-installable, and locked to Python 3.10 with numpy < 2. The SDK is distributed
on request as a GitHub release
([GEHC-External/MR-Orchestra-SDK-Python](https://github.com/GEHC-External/MR-Orchestra-SDK-Python/releases)).

```bash
uv venv --python 3.10 .venv-preprocessing
uv pip install --python .venv-preprocessing/bin/python -e ".[preprocessing,test]" ipykernel
uv pip install --python .venv-preprocessing/bin/python <SDK>/GERecon
```

The B0 map needs `julia` on `PATH` (e.g. via [juliaup](https://julialang.org/install/)).
Once, with network access:

```bash
julia --project=preprocess/julia -e 'import Pkg; Pkg.instantiate()'
```

Only `utils.ArchiveReader`/`read_archive` import GERecon, and only when called, so
the rest of the package, its tests, and `recon/` (which imports `preprocess.utils`)
work without the SDK. Run everything from the repository root.

## Inputs

```
<datdir>/scanarchives/<seq>_noise.h5   noise scan (optional: without it nothing is whitened)
<datdir>/scanarchives/<seq>_cal.h5     calibration scan (EPI with the blips off)
<datdir>/scanarchives/<seq>_epi.h5     EPI time series
<datdir>/scanarchives/gre.h5           dual-echo deGRE, shared by all sequences
<datdir>/seqs/<seq>/scan_info.mat      written by sequences/ArbEPI.py: matrix sizes, FOVs,
                                       kxo/kxe readout trajectories, the (ky, kz) schedules
                                       and echo times, deGRE echo times
```

The four archives can also be simulated ones, written by
[`simulate_fmri/session.py`](../simulate_fmri/README.md) from a `scan_info.mat`:
plain HDF5 files holding the readouts in acquisition order, which
`utils.ArchiveReader` reads with h5py instead of GERecon. Everything else runs
unchanged, and the simulation's truth file gives each estimate (delay, odd/even
phase, sensitivity maps, B0) something to be checked against.

## Quick start

```bash
PY=.venv-preprocessing/bin/python
DAT=/StorageRAID/rexfung/20260915ball

# Everything with the defaults, for several sequences
$PY -m preprocess.batch_preprocess $DAT 1_1x_5.4mm 2_6x_2.4mm

# Exactly 8 virtual coils, keep the gridding cache for later reruns
$PY -m preprocess.batch_preprocess $DAT 2_6x_2.4mm --nvcoils 8 --keep-cache

# All 32 physical coils, no B0 map (no julia)
$PY -m preprocess.batch_preprocess $DAT 2_6x_2.4mm --no-compress --no-b0
```

From Python:

```python
from preprocess.preprocess import PreprocessConfig, preprocess

cfg = PreprocessConfig(datdir=DAT, Nvcoils=None, keep_cache=True)
out = preprocess(cfg, "2_6x_2.4mm")  # -> <datdir>/recon/2_6x_2.4mm_preprocessed.h5
```

`demo.ipynb` has the table of every `PreprocessConfig` option. A failure in one
sequence of a batch is reported and the others continue.

## Outputs

`<outdir>/<seq>_preprocessed.h5` (default outdir `<datdir>/recon`, where `recon/`
looks), plain numpy-order HDF5:

| Dataset | Shape | Contents |
|---|---|---|
| `ksp_epi_zf` | (Nx, Ny, Nz, Nc, Nt) complex64 | zero-filled k-space, one frame per chunk |
| `omegas` | (Ny, Nz, Nt) bool | sampling mask (the same for every kx) |
| `echo_times` | (Ny, Nz, Nt) | time since excitation of each sample (s); 0 where unsampled |
| `ksp_calib` | (Nx, Ny_c, Nz_c, Nc, Nt) | fully sampled central region, full kx; attrs `calib_y_range`, `calib_z_range` |
| `smaps` | (Nx, Ny, Nz, Nc) complex64 | sensitivity maps, same coil space as `ksp_epi_zf`, unit RSS in the support |
| `b0_map`, `b0_mask` | (Nx, Ny, Nz) | B0 field map (Hz) and the voxels it was fit on |
| `r2star_map` | (Nx, Ny, Nz) | R2* (1/s) |
| `W` | (Ncoils, Ncoils) | whitening matrix |
| `GCC`, `cc_evals` | (Nx, Nv, Ncoils), (Nx, Ncoils) | GCC matrices and per-x eigenvalues |
| `degre/` | deGRE grid | QA volumes: `img_echoes`, `b0_map`, `finit_hz`, `mask`, `smaps`, `emap`, `r2star_map` |
| `delay_sweep/` | (241,) each | readout-delay calibration: `delay`, `a1`, `a2` (odd/even constant and linear term at mid-train), `wrap_count` |

Attributes: `noise_var` (thermal-noise variance of `ksp_epi_zf` per complex
sample), `whitened`, `coil_compressed`, `Ncoils`, `Nc_out`,
`Nvcoils`, `Nvcoils_source` (`energy` or `user`), `cc_energy_kept`, `oephase_a`
(odd/even phase, `(ETL//2, 2)`: constant and linear term per echo pair; `(2,)` in
files written before review item 260),
`delay` (calibrated readout delay, samples), `t_ref_s` (nominal TE), `TE_degre`, `fov`, `fov_degre`,
`n_frames_discard` (leading warm-up frames, the approach to steady state; they stay in `ksp_epi_zf`, and `recon.sense` skips them by default), `r2star_method`, `r2star_n_echoes`, `seqname`.

Also written: `<seq>_smaps`, `<seq>_b0_map` and `<seq>_r2star_map` as `.nii.gz` +
`.json` for viewing (magnitude only; voxel spacing is right but there is no patient
orientation). With `keep_cache=True`, `<seq>_gridded.h5` (whitened, all coils) is
kept too.

## The pipeline

### Stage A: gridding (always run; cached)

1. **Whitening.** `W` from the noise scan decorrelates the channels and gives each
   unit noise variance (Cholesky of the noise covariance). It is lossless (`W` is
   full rank and stored), and everything downstream assumes it: `noise_var` ≈ 1,
   recon's low-rank λ weights, GCC, ESPIRiT and SENSE (which has no noise
   covariance term). Without a noise scan, `W = I` and `whitened = False` (recon
   warns).
2. **Readout delay.** The k-space center offset of the ramp-sampled readout
   (`delay`, in samples) depends on the scanner and readout, and a wrong value
   shows up as a linear odd/even phase that, once it passes ±π inside the object,
   wraps and breaks the fit below. It is calibrated for every sequence, on its own
   calibration scan (whitened, uncompressed): each delay from −6 to +6 samples in
   steps of 0.05 is tried, the adjacent-pixel jumps above π in the odd/even phase
   over the central half of x are counted, and among the delays with none the one
   with the smallest linear term is kept (a correctly aligned readout leaves only a
   constant). A warning is raised if every delay wraps or the pick is at the edge
   of the range. The sweep is stored in the output (`delay_sweep/`). The old fixed
   default, −1.0, was 0.75–2 samples off on every session checked
   (20260912–20260924) and wrapped the phase on 20260920ball (calibrated +1.00)
   and 20260924ball (+0.35).
3. **Odd/even phase.** Opposite-direction readouts leave a phase difference
   between odd and even echoes that ghosts the image by FOV/2. From the calibration
   scan (no phase encoding) the phase between neighboring echo pairs is fit as
   `a0 + a1·x`, with `a0` and `a1` each linear in echo-pair index
   (`oephase.getoephase`), on whitened, uncompressed data: one weighted least
   squares over every echo pair and the central half of x, weighted by signal
   power. `epiphasecorrect` removes pair j's value from even echo 2j+1. The phase
   drifts along the train (on `20260930ballfat`, a0 by 0.05–0.09 rad from the
   first to the last pair, the same way in every run), though correcting the drift
   changed the measured ghost level by under 0.1% of the object signal there;
   no signal in the calibration data is an error. On `20260915ball` the coil
   basis used for the estimate (raw, whitened, compressed) moved `a` by less than
   the estimate's own noise (half-split of the calibration shots). See review
   item 260 for the ported fit this replaced.
4. **Per frame**: regrid the ramp-sampled readouts onto Cartesian kx (1D NUFFT,
   density-compensated; separate trajectories for odd and even echoes, shifted by
   the calibrated delay), apply the odd/even correction, and scatter each (shot,
   echo) into its (ky, kz) slot of the zero-filled grid. `--grid-method`
   (`PreprocessConfig.grid_method`) selects hmriutils' cubic-spline path (the
   default; `nufft` is the density-compensated alternative) (2x oversampled grid, zero outside the sampled kx range, deapodized),
   applied as one cached matrix per trajectory: ~10x faster gridding (0.096 s
   -> 0.009 s per default-protocol frame) and closer to a known object on a
   synthetic ramp (0.24% vs 2-3% image error), but it needs even Nx and a cache
   gridded with one method is not reused for the other (caches from before this
   option count as `nufft`: pass `--grid-method nufft` to reuse one).
5. **Noise**: the noise-scan readouts go through the same gridding and correction,
   so `noise_var` can later be measured in the output coil space.

The EPI archive is streamed frame by frame and the cache is checkpointed after
each frame; rerunning after a crash resumes where it stopped (the reader has no
seek, so it replays and discards the finished frames' readouts). A complete cache
is reused as is.

**Why compression can come after the cache.** Gridding, the odd/even correction
(one phase per echo and x, the same for every coil) and the scatter are linear and
act on each coil separately, so any coil-mixing matrix gives the same result
applied before or after them — GCC's per-x matrices too, because the sampling mask
depends only on (ky, kz). What does not commute is *estimating* things from coil
data (`a`, the compression, ESPIRiT), which is why those always use the fixed
whitened, uncompressed data.

### Coil compression

- **GCC** (geometric-decomposition coil compression; Zhang, Pauly, Vasanawala & Lustig, MRM
  2013): the k-space is inverse-FFT'd along the fully sampled kx, and each x
  position gets its own [Nv, Ncoils] matrix from the top eigenvectors of that
  position's coil covariance (from the whitened deGRE, kx cropped/padded to the
  EPI Nx so the positions coincide; a central 24×24 (ky, kz) block, as the paper's
  ACS region). The matrices are then rotated within their subspaces to vary
  smoothly along x (the paper's alignment step). Only a few coils see any one x,
  so each position's spectrum is steep even though the whole volume's is flat.
- One global PCA matrix for the whole volume (the previous behavior) was an option
  until 2026-09-28 and was removed: GCC keeps more SNR with fewer coils (below).
- **How many virtual coils**: the smallest number whose kept eigenvalue energy,
  summed over all x, reaches `cc_energy_thresh` (0.999). Summing over x weights
  each position by its signal, so no object mask is needed; taking the worst
  position instead swung between 11 and 31 coils depending on how the edge was
  defined. `Nvcoils` sets the count exactly. There is no floor tied to R.
- Maps are compressed with the same matrices as the k-space, which keeps the
  SENSE model exact; the compressed matrices have orthonormal rows, so whitened
  noise stays white.

Measured on the whitened `20260915ball` deGRE (32 coils), fraction of each
object voxel's SNR kept (matched-filter combine, R = 1), median / worst 5%:

| virtual coils | global PCA | GCC |
|---|---|---|
| 8 | 0.872 / 0.718 | 0.995 / 0.964 |
| 10 | 0.919 / 0.760 | 0.998 / 0.986 |
| 14 | 0.965 / 0.843 | 1.000 / 0.998 |

The previous rule (PCA, 90% energy, at least 2R) kept 14 coils and lost ~16% SNR
at the object's periphery.

Those numbers are at R = 1. Under acceleration the loss is larger, because fewer
coils also means more noise amplification in the unfolding, which is why the
default threshold is 0.999 rather than 0.99. Reconstructing `2_6x_2.4mm` (R = 6)
with unregularized CG-SENSE (30 iterations, 20 frames, plain SENSE), compared
with all 32 coils:

| `cc_energy_thresh` | virtual coils | mean-image difference | tSNR relative to 32 coils | CG time |
|---|---|---|---|---|
| — (`Nvcoils=6`) | GCC 6 | 15.1% | 0.70 | 2.7 s |
| — (`Nvcoils=8`) | GCC 8 | 7.2% | 0.80 | 3.5 s |
| 0.99 | GCC 10 | 3.8% | 0.88 | 4.3 s |
| 0.995 | GCC 12 | 1.8% | 0.94 | 5.1 s |
| **0.999 (default)** | **GCC 15** | **0.7%** | **0.98** | **6.2 s** |
| previous rule | PCA 14 | 9.0% | 0.84 | 5.8 s |
| `compress=False` | 32 | — | 1 | 13.9 s |

The default gives up under 2% of tSNR at ~2.2× less recon time than 32 coils,
and beats the previous 14-coil PCA clearly. The same thresholds pick the same
counts on all four `20260915ball` sequences (0.99 → 10, 0.995 → 12, 0.998 → 14,
0.999 → 15), since they share one deGRE and coil array. Unregularized CG is the
worst case for noise amplification. Lower `cc_energy_thresh` or set `Nvcoils` for
faster recon; `compress=False` keeps everything.

### Maps (from the dual-echo deGRE)

- **Sensitivity maps**: one ESPIRiT calibration (sigpy) on the whitened,
  uncompressed first echo at a 24³ calibration size, then resized to the EPI grid
  (`grid_resize`: each EPI voxel is interpolated at its physical position on the
  deGRE grid, so a deGRE FOV larger than the EPI's, on any axis, is cropped
  exactly), masked where ESPIRiT's eigenvalue map exceeds `crop` (0.95),
  smoothed (6 mm Gaussian, mask-normalized), RSS-normalized and compressed. `crop`
  0.95 gives a support slightly larger than the object (43% vs 39% of the volume
  on `01_fullsamp_4p55mm`); tighter values start cutting into the object.
- **B0**: `julia/b0map.jl` fits MRIFieldmaps.jl's regularized field map on the
  deGRE grid from both echoes, combining coils with the sensitivity maps, starting
  from a ROMEO-unwrapped phase difference, with the `:diag` preconditioner (the
  default `:ichol` made the regularization ineffective and the map speckled; see
  the script's header). The fit mask drops islands smaller than
  `b0map_min_component` (64) voxels: an isolated voxel is barely held by the
  smoothness penalty, and on a head scan (20260922xiaokai, whose mask had hundreds
  of tiny islands) a few of them diverged to megahertz values, which broke the
  recon's B0 operator for the whole volume. As a safety net, any voxel the fit
  moved more than two phase wraps (2/ΔTE, ~900 Hz) from its ROMEO start is reset
  to it. Not half a wrap: the fit legitimately moves voxels by about one wrap
  where ROMEO unwrapped them wrong (seen on 20260922xiaokai and 20260929ballfat,
  up to 1.26 wraps, every one agreeing with its neighbours). Outside the fit mask
  the map is the harmonic extension of the fit (Laplace's equation, fit values
  fixed, zero flux at the volume edge), not 0 Hz, before it is resized to the EPI
  grid: the recon applies `b0_map` wherever the sensitivity maps are nonzero,
  which covers 18% more voxels than the fit mask on 20260930ballfat, and a 0 Hz
  background next to an edge at tens of Hz is a field step the B0 model takes
  literally. With laminar ordering (echo time linear in ky) that step folds the
  image along y and left the unregularized and low-rank B0-SENSE recons with
  static hotspots 3.6-5.2x the 99.9th percentile at the mask edge (review item
  261). `b0_mask` still marks the fitted voxels.
- **R2\***: see below. `t_ref_s` records the nominal-TE echo time the recon's
  R2* model is referenced to.

### R2\*: a placeholder

`r2star.py` fits ln|S(TE)| linearly over the deGRE echoes. The deGRE echo spacing
is set for B0 mapping — on `2_6x_2.4mm` 2.24 ms against T2* ≈ 47 ms, so the
echoes differ by ~5% — which makes the fit noise-dominated (precision
≈ √2 / (SNR·ΔTE), ~6 /s at SNR 100). A usable map needs a true multi-echo GRE: 3D
monopolar, ~4–8 echoes, the last near 1–2× T2*, thin slices. `r2star.py`'s
docstring has the details and references, and `docs/TODO.md` tracks it. The fit
already uses every echo, so such a scan needs no code change here.

That scan is `sequences/meGRE.py` (`main.py --gre megre`): 20 monopolar echoes at
TE = n × 2.236 ms, 2.4 mm. Its archive is passed as `fn_gre` like a deGRE's, and
`scan_info.mat` carries `n_echoes_degre`/`TE_degre`. To find how many echoes the
maps need, run once per K with `--gre-n-echoes K --outdir <one per K>` (or
`PreprocessConfig(gre_n_echoes=K)`): the B0 and R2\* fits use the first K echoes,
the sensitivity maps and compression always use echo `gre_echo_idx`, and
`degre/img_echoes` keeps every echo. Two things to check on the first real
scan, neither verified yet: MRIFieldmaps' model has no T2\* decay, so late,
low-SNR echoes enter the B0 fit with equal weight; and `finit` is still the
ROMEO unwrap of echoes 1 and 2 only (ΔTE 2.236 ms).

### Calibration region

`find_calib_region` grows a rectangle outward from the k-space center, one edge at
a time, while the new line is sampled in every frame. For Poisson-disc masks
(`pd_calib_frac`) this recovers the pd calibration rectangle exactly (17×11 on
`2_6x_2.4mm`); CAIPI or random masks with no such region give none.

### Stage B: output

The cache is streamed frame by frame through the compression (hybrid space for
GCC: inverse FFT along kx, per-x matrix, FFT back), the calibration region is cut
out, `noise_var` is measured on the compressed noise, and the maps are written.
With `compress=False` the cache file itself becomes the output. The cache is
deleted unless `keep_cache`; keeping it lets a rerun with other compression
settings skip Stage A (see the end of `demo.ipynb`).

## Checking the readout delay

The calibration is automatic (Stage A, step 2); to see how clear-cut it was, plot
the stored sweep. The chosen delay sits in a run of zero-wrap delays, where `a2`
crosses zero:

```python
with h5py.File(f"{DAT}/recon/2_6x_2.4mm_preprocessed.h5") as f:
    s = {k: f["delay_sweep"][k][()] for k in ("delay", "a2", "wrap_count")}
    best = f.attrs["delay"]
```

`demo.ipynb` plots it. A calibration scan that is itself bad (motion, no signal
in the central half of x) shows up as wraps at every delay, and a warning.

## Performance

On `2_6x_2.4mm` (90×90×60, 60 frames × 900 readouts, 32 coils; deGRE 108×108×72):
the full default run takes 6–7 minutes (346 s alone on the machine), under 2 of
them for Stage A and the rest for ESPIRiT, the B0 fit and writing. The delay
sweep (241 delays on the 32-coil calibration scan) adds about 1 minute to Stage A
(65 s including the archive reads, measured with two other preprocessing runs on
the machine). Rerunning from
a kept cache with different compression settings takes about 1 minute without
the maps (62 s for 6 virtual coils) and about 4 with ESPIRiT. The whitened
32-coil cache is ~1.2 GB; the default output (15 virtual coils) ~1.0 GB, and
~1.8 GB uncompressed.

## Validation

- **Against the previous code, on real data**: with the previous choices (global
  PCA, 14 virtual coils, `a` estimated on whitened + compressed calibration data)
  the new pipeline reproduces frames computed by the previous `preprocessing/`
  code from the raw archives to 1e-7 (float32), with identical `noise_var`,
  `omegas` and `echo_times`. The default odd/even estimate changes the k-space by
  6.8e-4. The new B0 map correlates 0.9994 with the previous one and the
  sensitivity-map support agrees (Dice 0.991).
- **Earlier**: the gridding/correction/scatter chain matched a MATLAB/BART
  reconstruction of a real acquisition (`wb_2.4mm`) to 0.19% (RSS images, after a
  global scale); ESPIRiT, B0 and the odd/even estimate were checked against
  synthetic ground truth.
- **Tests** cover: whitening and compression (GCC recovers x-dependent subspaces
  PCA can't; compressing data per x equals the forward model of the compressed
  maps; alignment keeps each subspace; noise stays white), the odd/even estimate
  and correction sharing a pixel frame at odd Nx, gridding scale and trajectories,
  scatter placement, the deGRE unflattening, the calibration region against the pd
  rectangle, the R2* fit, the B0 fit on synthetic fields (including unwrapping
  beyond the naive ±1/(2ΔTE) range), and `preprocess()` end to end on fake
  archives (GCC output equals GCC of the uncompressed output; `Nvcoils`; no noise scan; cache reuse; resume after
  a crash).

Run them in `.venv-preprocessing` (see [Setup](#setup)); without the preprocessing
extras installed they are skipped:

```bash
.venv-preprocessing/bin/python -m pytest -rs tests/test_preprocess_*.py
```
