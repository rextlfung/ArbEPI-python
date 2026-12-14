# ArbEPI-python: 3D-EPI fMRI from arbitrary sampling masks

[![Documentation Status](https://readthedocs.org/projects/arbepi-python/badge/?version=latest)](https://arbepi-python.readthedocs.io/en/latest/)

**Documentation: <https://arbepi-python.readthedocs.io>** (guides, rendered notebooks, design notes and API reference)

Acquire, reconstruct and analyze highly accelerated 3D-EPI fMRI:

- **sequences** from any 2D `(ky, kz)` sampling mask, one mask per frame, as [Pulseq](https://pulseq.github.io/) `.seq` files ([pypulseq](https://github.com/imr-framework/pypulseq)), exported to GE `.pge`;
- **preprocessing** of the raw GE data (ghost correction, ramp-sample gridding, coil compression, sensitivity and B0 maps);
- **reconstruction** (SENSE with B0 and R2\* modeling, low-rank and wavelet/TV priors);
- **motion correction and activation maps**;
- **simulated scans** that go through the same pipeline, with a known truth.

It started as a Python port of the MATLAB [ArbEPI](https://github.com/rextlfung/ArbEPI). **Running the sequences needs a GE scanner** with the pge2 interpreter: the `.seq` files use GE's 4 µs rasters and are built and tested for GE only. Everything from preprocessing on needs no scanner, and the reconstruction reads k-space from any source ([your own data](recon/README.md#your-own-data)).

## Coming from the paper?

> Fung RTL, Lobos RA, Fessler JA, Zaitsev M, Noll DC, Nielsen JF. ArbEPI: 3D-EPI sequences from arbitrary 2D sampling masks, with multiscale low-rank reconstruction for fMRI. *Magnetic Resonance in Medicine*, accepted 2026 (DOI to follow).

Most of the paper used the MATLAB and Julia toolboxes; this repository is where development continues, so its defaults are not the paper's. For exactly what the paper used:

| What | Where |
|---|---|
| Main-text sequences (CAIPI and Poisson disc, `.seq`/`.pge`), their sampling schedules, raw data and reconstructions | [Example session](https://doi.org/10.5281/zenodo.24093480) |
| Sequence design (MATLAB) | [ArbEPI](https://github.com/rextlfung/ArbEPI) v1.1.0, [DOI](https://doi.org/10.5281/zenodo.24144086) |
| Preprocessing (MATLAB) | [epi-preprocessing](https://github.com/rextlfung/epi-preprocessing), [DOI](https://doi.org/10.5281/zenodo.21122530) |
| Multiscale low-rank reconstruction (Julia) | [mslr-recon](https://github.com/rextlfung/mslr-recon), [DOI](https://doi.org/10.5281/zenodo.21781373) |
| Supporting Information S6 sequences (Radial PD, CIRCUS, GOCART) | this repository at tag [`paper-si-s6`](https://github.com/rextlfung/ArbEPI-python/tree/paper-si-s6), see below |

### The Supporting Information S6 sequences

All three patterns: 90 × 90 × 60 at 2.4 mm, R = 6 (12 shots × ETL 75), TE 30 ms, volume TR 0.8 s (0.800016 s as played), 75 frames, radial echo ordering, and **water excitation** (the main-text sequences use fat saturation). The masks were made with the MATLAB toolbox (`pd_sample.m`, `circus_sample.m`, `gocart_sample.m`); this repository does not generate CIRCUS or GOCART masks. Readout and blip slew rates differ per pattern:

| Pattern | Ramp up / ramp down / blip (T/m/s) | Echo spacing | Predicted peak PNS |
|---|---|---|---|
| Radial PD | 140 / 160 / 200 | 612 µs | 77.3% |
| CIRCUS | 155 / 190 / 200 | 596 µs | 79.2% |
| GOCART | 145 / 145 / 165 | 648 µs | 78.4% |

Their deGRE has the EPI's own grid and FOV (TR 6.60 ms, slew 125 T/m/s). The tag holds the code that built all of these: with the same masks and settings it gives the scanned sequences, except for the spoiler gradient after each shot, whose size is random. The mask file and build script are not in the repository.

### The main-text protocol with the current code

`main.py` builds the repository's default protocol, so run this instead:

```python
from params import load_params
from sample.gen_sampling_masks import resolve_omegas
from sequences.ArbEPI import generate_arbepi
from sequences.EPIcal import generate_epical
from sequences.deGRE import generate_degre
from sequences.noise import generate_noise

params = load_params(R=6, ETL=75, volume_tr=0.8, duration=300, n_frames_discard=12,
                     epi_trajectory='laminar', excitation='fatsat',
                     sampling_method='pd')   # or 'caipi'
generate_arbepi(resolve_omegas(params), params)
generate_epical(params)
generate_noise(params)
generate_degre(params)
```

Both reach TE 30 ms and 0.8 s per volume, at a predicted peak PNS of 79.8% (Poisson disc, default `seed`) and 77.9% (CAIPI). That is close to the 80% limit, so check again ([GE export](#executing-on-ge-scanners)) after changing anything. It is the same protocol, **not the same sequence**: the masks differ (and the Poisson-disc calibration region is larger), as do the readout design and slew rates, the fat-saturation pulse and the spoiling. The reconstruction in [`recon/`](recon/README.md) has also moved on from the paper's, notably in how the regularization weights are chosen.

The paper calls the toolbox vendor-neutral, which describes the Pulseq format. The `.seq` files this repository writes are **built and tested for GE only** (4 µs gradient and block rasters).

## Start with a notebook

The quickest way in: open the notebook closest to what you want, run it, then change its Settings cell to your own case. The saved outputs can be read [on the documentation site](https://arbepi-python.readthedocs.io/en/latest/notebooks.html) or on GitHub without running anything.

| Notebook | What it shows | Needs | Run time |
|---|---|---|---|
| [`quickstart.ipynb`](quickstart.ipynb) | **the whole pipeline**: protocol → sequences → simulated raw data → preprocessing → reconstruction → score against the truth | `.venv-simulate`, CPU | 5 min |
| [`demo.ipynb`](demo.ipynb) | designing a protocol, **your own sampling mask**, trajectories, pulse diagram, PNS, GE check | main env | 1 min |
| [`preprocess/demo.ipynb`](preprocess/demo.ipynb) | each preprocessing step on a real scan, and every option | a scan, GERecon | 10 min |
| [`recon/demo.ipynb`](recon/demo.ipynb) | every reconstruction on a real scan | a preprocessed scan, GPU | 16 min |
| [`recon/demo_custom.ipynb`](recon/demo_custom.ipynb) | **your own k-space and your own regularizer**, Python API | `.venv-recon`, CPU | 2 min |
| [`analyze/demo.ipynb`](analyze/demo.ipynb) | motion correction, brain mask, activation maps, comparing and scoring reconstructions | main env, CPU | 1–2 min |
| [`simulate_fmri/demo.ipynb`](simulate_fmri/demo.ipynb) | a full-size simulated fMRI study: physiological noise, spectra, effect of the B0 model | `.venv-simulate`, GPU | hours (minutes once computed) |

Which one, if you...

- **design sequences**: `demo.ipynb`, then [Running a scan session](#running-a-scan-session).
- **work on reconstruction**: `recon/demo_custom.ipynb`; no scanner or sequence code involved.
- **were handed `<seq>_recon.h5` files and a paradigm**: `analyze/demo.ipynb`. `uv sync --extra analyze` is all you need (no GPU, FSL optional).
- **have raw GE data from these sequences**: `preprocess/demo.ipynb`.

## Pipeline

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/pipeline/pipeline-dark.svg">
  <img alt="ArbEPI pipeline: scan configuration, sampling masks and echo-train partitioning produce four Pulseq sequences (deGRE, noise, EPIcal, ArbEPI), exported to GE .pge and run on the scanner; each sequence's raw data feeds its own preprocessing step, and the preprocessed file feeds RSS or iterative SENSE reconstruction, whose output is motion-corrected and then analyzed" src="docs/pipeline/pipeline-light.svg">
</picture>

Each of the four sequences keeps its own lane from generation through the scanner. The noise scan sets the whitening matrix W, the EPIcal scan calibrates the readout delay and odd/even phase, the ArbEPI time series is gridded and scattered into k-space, and the shared deGRE supplies coil compression, sensitivity maps, B0 and R2*. The sampling schedule never passes through the scanner: it travels in `scan_info.mat`, which preprocessing needs to put each echo back at its (ky, kz) location.

| Stage | Environment | Command | Writes |
|---|---|---|---|
| Sequences | main (`uv sync`) | `uv run python main.py --plot` | `output/*.seq`, `output/scan_info.mat`, diagnostic plots |
| GE export | main | `uv run python main.py --ge` | `output/*.pge` |
| Preprocess | `.venv-preprocessing` | `.venv-preprocessing/bin/python -m preprocess.batch_preprocess <datdir> <seq> ...` | `<datdir>/recon/<seq>_preprocessed.h5` |
| RSS (first look) | `.venv-recon` | `UV_PROJECT_ENVIRONMENT=.venv-recon uv run --extra recon python -m recon.rss <datdir> <seq>` | `<datdir>/recon/rss/` |
| Iterative SENSE | `.venv-recon` | `UV_PROJECT_ENVIRONMENT=.venv-recon uv run --extra recon python -m recon.sense <datdir> <seq> --reg mslr --B0` | `<datdir>/recon/sense_mslr_b0/` |
| Motion correction, brain mask | main (`--extra analyze`) | `uv run python -m postprocess --recon <datdir>/recon/sense_mslr_b0/<seq>_recon.h5 --out <datdir>/recon/sense_mslr_b0/<seq>_mc_recon.h5 --brain-mask-from <datdir>/recon/<seq>_preprocessed.h5` | `<seq>_mc_recon.h5` (same layout) + `.par` + `.json` + `_brain_mask.nii.gz` |
| Activation maps | main (`--extra analyze`) | `uv run python -m analyze --recon <datdir>/recon/sense_mslr_b0/<seq>_mc_recon.h5 --onsets ... --duration 20 --mask <datdir>/recon/sense_mslr_b0/<seq>_mc_recon_brain_mask.nii.gz --scales all --out <dir>` | `<dir>/<seq>_mc_recon_{sum,scaleK}_{t,z,psc}.nii.gz` |

`<datdir>` is a session folder and `<seq>` the name of one EPI run in it: [Running a scan session](#running-a-scan-session) has the layout. Each package's README has the details: [preprocess](preprocess/README.md), [recon](recon/README.md), [postprocess](postprocess/README.md), [analyze](analyze/README.md).

Without a scanner, [`simulate_fmri/`](simulate_fmri/README.md) writes the raw data of all four scans from `scan_info.mat` alone (a head phantom with a field map, ghosting, physiological noise and a known task activation), in the same layout, plus a truth file that `python -m analyze.score` scores a reconstruction against.

## Getting started

1. Install [uv](https://docs.astral.sh/uv/) (it creates the environments from `uv.lock`; no conda or pip needed), clone this repo, and from its root:
   ```
   uv sync --extra test
   ```
   This is the main environment, for sequences, motion correction and analysis (add `--extra analyze`). `preprocess/`, `recon/` and `simulate_fmri/` each have their own, because their dependencies conflict; the commands are in [Environments](#environments).
2. Generate the four sequences with the default protocol:
   ```
   uv run python main.py --plot
   ```
   It prints what was built (TE, TR, the minimum they could be, scan time) and writes to `output/` (gitignored). `--ge` also exports `.pge` files (see [GE export](#executing-on-ge-scanners)).
3. Change the protocol: edit the defaults in the signature of `load_params()` in `params.py`, or pass them, which is what the notebooks do:
   ```python
   from params import load_params
   params = load_params(N=(72, 72, 48), res=3e-3, R=8, TE=25e-3, volume_tr=0.4)
   ```

   | Parameter | Meaning | Default |
   |---|---|---|
   | `scanner` | Scanner hardware profile: `'GE_MR750'` or `'GE_UHP'` (see `scanners.py`) | `'GE_MR750'` |
   | `res` | Voxel size `[x, y, z]`, m (or one number) | 2.4 mm |
   | `N` | Matrix size `[Nx, Ny, Nz]`: readout, phase encode, partition (`fov = N * res`) | `(90, 90, 60)` |
   | `TE` | Nominal echo time, s | 30 ms |
   | `volume_tr` | Time to acquire one 3D volume, s. Each volume takes `Nshots` excitations, so the TR per shot is `volume_tr / Nshots`. The default is the fastest its protocol allows | 0.506 s |
   | `duration` | Scan duration over all frames, s | 60 s |
   | `T1` | Tissue T1, s (sets the Ernst flip angle) | 1.3 s |
   | `n_frames_discard` | Warm-up frames. They are acquired and stay in the k-space (the count is recorded); `recon.sense` skips them by default (`--include-warmup` keeps them), `recon.rss` does not | 0 |
   | `ETL` | Echo train length (echoes per shot) | 54 |
   | `R` | Acceleration factor. `floor(Ny*Nz/R)`, the samples per frame, must be a multiple of `ETL`: `Nshots = floor(Ny*Nz/R) / ETL` | 10 |
   | `sampling_method` | `'pd'` (Poisson disc), `'caipi'`, `'ticaipi'` or `'rand'` | `'pd'` |
   | `seed` | Sampling-mask RNG seed, or `None` for a fresh mask each run | 0 |
   | `custom_mask_path`, `custom_mask_key` | [Your own mask](#using-custom-ky-kz-t-sampling-masks) and its variable name; replaces `R`, `sampling_method` and `seed` | `None`, `'samp'` |
   | `epi_trajectory` | Order of the echoes within a shot: `'radial'` or `'laminar'` (see [Trajectory computation](#trajectory-computation-libmask2epipy), and `demo.ipynb` for a comparison) | `'radial'` |
   | `excitation` | Fat suppression: `'water'` (binomial water excitation) or `'fatsat'` (fat-sat pulse and crusher; needs `volume_tr` ≥ 0.586 s at the default protocol) | `'water'` |
   | `Ncoils` | Receive channels of **your** coil: sets the length of the noise scan | 32 |
   | `PNSwt` | PNS weights; `(0, 0, 0)` turns the check off, for phantoms only | `(0.8, 1, 0.7)` |

   The rest of `load_params()` (slew rates, spoiling, RF pulses, the deGRE) is tuned for the hardware and PNS limits and rarely needs changing. A different protocol can need different slew rates to stay under the PNS limit: [GE export](#executing-on-ge-scanners).

   Unreachable `TE` or `volume_tr` values are not errors: the sequence plays the minimum instead, and the summary says `WARNING` and what to set. A sequence that fails pypulseq's timing check is: no `.seq` is written, and `main.py` saves a plot of the failing block (`output/<name>_timing_error.png`; from Python, the `TimingCheckError` carries the sequence as `e.seq`).

The same steps in Python (what `main.py` does):

```python
from params import load_params
from sample.gen_sampling_masks import resolve_omegas
from sequences.ArbEPI import generate_arbepi
from sequences.EPIcal import generate_epical
from sequences.deGRE import generate_degre
from sequences.noise import generate_noise

params = load_params()
omegas = resolve_omegas(params)   # (Ny, Nz, Nframes) masks
generate_arbepi(omegas, params)   # first: writes ArbEPI.seq and scan_info.mat
generate_epical(params)           # reads scan_info.mat
generate_noise(params)            # reads scan_info.mat
generate_degre(params)            # last: records its echo times in scan_info.mat
```

`main.py --gre megre` (or `generate_megre(params)`) builds a 20-echo, 2.4 mm multi-echo GRE instead of the dual-echo deGRE (B0, R2\* and coil maps in 267 s; a prototype, `sequences/meGRE.py`).

### Environments

| Environment | For | Create with |
|---|---|---|
| `.venv` | sequences, GE export, plots, `postprocess/`, `analyze/` | `uv sync --extra test --extra analyze` |
| `.venv-simulate` | `simulate_fmri/`, then `preprocess/` and `recon/` on the simulated data | `UV_PROJECT_ENVIRONMENT=.venv-simulate uv sync --extra simulate --extra preprocessing --extra recon --extra test` |
| `.venv-recon` | `recon/` (PyTorch) | `UV_PROJECT_ENVIRONMENT=.venv-recon uv sync --extra recon --extra test` |
| `.venv-preprocessing` | `preprocess/` on real scans (GE's GERecon, Python 3.10) | [preprocess/README.md](preprocess/README.md#setup) |

`uv sync` makes an environment match exactly the extras you list, so list all of them each time, and use `uv run --extra ...` with the same ones. The B0 map also needs [`julia`](https://julialang.org/install/) on `PATH`, and once: `julia --project=preprocess/julia -e 'import Pkg; Pkg.instantiate()'`.

## Running a scan session

1. **Build and export**: `uv run python main.py --plot --ge`. Keep the whole `output/` folder: `scan_info.mat` holds the k-space location of every echo of *this* build, and the data cannot be reconstructed without it.
2. **Copy the `.pge` files to the scanner**: [ge/README.md](ge/README.md).
3. **Scan**, in one session with nothing moved and the same shim and center frequency throughout:

   | Scan | What for | How often | Time (default protocol) |
   |---|---|---|---|
   | `EPIcal` | readout delay, odd/even (ghost) phase; also sets the receive gain | once per EPI protocol, on the subject | seconds |
   | `noise` | coil noise covariance | once per EPI protocol | seconds |
   | `ArbEPI` | the time series | per run | 60 s (`duration`) |
   | `deGRE` | sensitivity maps, B0 map | once per session; its FOV covers the EPI's | 46 s |

   Save the raw data as ScanArchives. The EPI's protocol, its `EPIcal` and its `noise` belong together: rebuild and rescan all three after changing the readout (resolution, matrix, slews, `ETL`).
4. **Organize the data.** Pick a name for each EPI run, `<seq>` (any label, e.g. `run1` or `2_6x_2.4mm`), and lay the files out like this; links are fine, as in the lab's sessions, where `scanarchives/run1_epi.h5` links to `scanarchives/Series4/ScanArchive_....h5`:

   ```
   <datdir>/                            one folder per session
     scanarchives/<seq>_noise.h5        the ScanArchive of noise.pge
     scanarchives/<seq>_cal.h5          ... of EPIcal.pge
     scanarchives/<seq>_epi.h5          ... of ArbEPI.pge
     scanarchives/gre.h5                ... of deGRE.pge, shared by every <seq>
     seqs/<seq>/scan_info.mat           from the output/ folder of that build
   ```
5. **Process**: the commands in [Pipeline](#pipeline), from Preprocess on.

Before a human scan, check the exported sequences with your own site's procedures; the checks here predict limits, they don't replace the scanner's.

## Using custom ky-kz-t sampling masks

If you already have your own `(ky, kz)` or `(ky, kz, t)` sampling pattern — designed by hand, by a collaborator's own pipeline, or by a compressed-sensing/non-Cartesian sample-selection method this repo doesn't itself implement — you can feed it straight into the pipeline instead of one of the built-in `sampling_method`s (`'pd'`, `'caipi'`, `'ticaipi'`, `'rand'`). This bypasses `gen_sampling_masks` entirely and replaces the need to specify `R`, `sampling_method`, and `seed`.

1. Save your mask as a v5 `.mat` file (MATLAB's `save('my_mask.mat', 'samp', '-v5')`, or `scipy.io.savemat`) holding a 0/1 array under one variable, either:
   - `(Ny, Nz)`: one pattern, reused for every frame, or
   - `(Ny, Nz, Nframes)`: one pattern per frame.

   Axis 0 is ky, axis 1 is kz, in centered order: k-space center is index `(Ny//2, Nz//2)` counting from 0, i.e. `(Ny/2+1, Nz/2+1)` in MATLAB. (Nothing can check that for you: plot it with `demo.ipynb`'s mask cell.) `Ny`/`Nz` must match `N[1]`/`N[2]`. For the 3D form, `Nframes` must match `round((duration + n_frames_discard * volume_tr) / volume_tr)`; the error message says what to set.
2. Pass it (or edit the defaults in `params.py`); the path is relative to where you run Python:
   ```python
   params = load_params(custom_mask_path='my_mask.mat', custom_mask_key='samp')
   ```
   `demo.ipynb` builds and loads one.
   `epi_trajectory` (`'laminar'` or `'radial'`) is still required either way: `mask2epi_{laminar,radial}` still partitions whatever mask you provide into `Nshots` EPI trajectories of length `ETL`, regardless of where the mask came from.
3. Run `main.py` exactly as usual (`uv run python main.py`, optionally with `--plot`/`--ge`). `load_params()` loads and validates the mask up front — every frame must sample the same number of `(ky, kz)` locations, and that count must divide evenly by `ETL`, since `Nshots = samples_per_frame / ETL` (see `lib/mask2epi.py`'s `Nshots * ETL == n_samples` assertion) — and derives `Nshots` and an effective `R` (`Ny*Nz / samples_per_frame`, for display/`scan_info.mat` bookkeeping only, no longer a design input) from it. An invalid mask raises a `ValueError` explaining exactly what to fix before any sequence generation starts.
4. **Check PNS, TE and TR again.** A mask with larger steps between consecutive samples needs larger blips, which raises PNS and lengthens the minimum TE and TR. The summary `generate_arbepi` prints has the achieved TE and the minimum `volume_tr`; `uv run python main.py --ge` has the PNS (see [GE export](#executing-on-ge-scanners) for what to change).

Under the hood this is `sample/external_mask.py`'s `load_external_mask`/`resolve_custom_omegas`, called from `params.py`'s `load_params()` to build the full `(Ny, Nz, Nframes)` array (`params.custom_omegas`) and derive `Nshots`/`R` from it — see that field's comment in `params.py` for the details.

## Trajectory computation (`lib/mask2epi.py`)

`mask2epi_laminar`/`mask2epi_radial` turn a 2D `(ky, kz)` sampling mask (`Ny × Nz` booleans, `n` of them `True`) into `Nshots` EPI echo trains of `ETL` samples each (`Nshots * ETL == n`), i.e. a partition of the sampled points into `Nshots` groups plus, within each group, a visiting order — the sequence in which the readout gradient steps from one `(ky, kz)` sample to the next. This splits into two genuinely different sub-problems: **partitioning** (which shot does each point belong to) and **ordering** (the sequence within a shot). Partitioning is sampling-pattern design and differs completely between the two variants (below); ordering is a path-optimization problem shared by both, and is the more interesting half algorithmically.

### Why ordering is a *bottleneck* problem, not an ordinary shortest-path one

`lib/make_readout_grads.py` builds each shot's phase-encode "blip" gradients (the small pulses that step `k`-space between readout lines) as a single unit-amplitude waveform, scaled per step by that step's actual `(dky, dkz)`. Critically, the y- and z-blip *waveforms themselves* — their duration and peak amplitude — are each sized once, from the single **largest** step seen on that axis across the whole shot. So the quantity that determines whether a shot is achievable on real gradient hardware (and stays under peripheral nerve stimulation limits) is the worst individual step, not the total distance traveled. In graph terms: given the `ETL` sampled points as vertices of a complete weighted graph (edge weight = a physical step cost, defined below), we want an open Hamiltonian path minimizing the *maximum* edge weight, not the path with minimum *total* edge weight. The two objectives can disagree — a path that revisits a large gap several times can still beat, on the max-edge objective, a path that takes one enormous detour to avoid it once — and the max-edge version is the **bottleneck traveling salesman path problem** (a.k.a. the bottleneck Hamiltonian path / bottleneck wandering salesperson problem): NP-hard, and — because it isn't a sum of independent terms — not amenable to the usual shortest-path or sum-based TSP toolbox. (For metric edge weights, the best possible polynomial-time approximation ratio is 2; nothing better exists unless P = NP.)

The edge weight used throughout is a **physically weighted Chebyshev distance**:

```
weighted_step(dy, dz) = max(|dy| * Δky, |dz| * Δkz),   Δk = (1/FOVy, 1/FOVz)
```

not raw index distance `max(|dy|, |dz|)`. The FOV is generally anisotropic (216 mm in y, 144 mm in z at the default protocol), so one index-step in `kz` corresponds to a different physical gradient area than one index-step in `ky` (1.5× as much here, ~5× at the earlier 216 × 40.5 mm protocol); an unweighted metric would let the optimizer "save" index-distance by trading a cheap `ky` step for an expensive `kz` step, optimizing the wrong quantity entirely.

### Partitioning

- **`mask2epi_laminar`** (ported from the MATLAB original): sweeps `kz` columns outer, `ky` rows inner in *center-out* order (`_center_out`, an `fftshift`-based interleave: `0, N-1, 1, N-2, ...` roughly, so ky = 0 is spread across every shot rather than clustering all of it in shot 1), filling each shot to exactly `ETL` samples before starting the next. This guarantees `ky` is non-decreasing along the resulting echo train — a constraint inherited from the original design, not re-derived here.
- **`mask2epi_radial`** (this port's own addition): instead of rows, folds every point's angle about `(ky, kz) = (0, 0)` into `[0, π)` (`θ mod π`), so a point and its 180°-antipodal point land in the same bucket, then sorts by that folded angle and cuts the sorted list into `Nshots` contiguous chunks of exactly `ETL`. Each shot ends up an "opposite wedge pair" — a spoke through k-space center — rather than a raster row. This deliberately gives up `ky` non-decreasing, which is safe here because the Nyquist/odd-even ghost-correction reference scan (`sequences/EPIcal.py`) is keyed to readout-gradient polarity alternation, not to `ky` adjacency between consecutive echoes.

  **Golden-angle progression through the whole sequence.** Angles are measured in *physical* k-space (index offsets scaled by `deltak = (1/fov_y, 1/fov_z)`), so on a non-square plane such as 90×60 the golden-angle targets, spoke axes and start ends are golden in physical k-space, not in index space. A linear stretch keeps every sample's ray from the center in the same cyclic order, so the wedge membership barely changes (a few of ~900 points, only exact ties on the calibration grid); what changes is the angle values. And the sequence no longer restarts the golden angle every frame: `sequences/ArbEPI.py`'s `_compute_schedules` first runs `lib.mask2epi.radial_golden_chain` (cheap, serial: an angle sort per frame), which cuts frame *f*'s wedges starting one golden angle after the wedge acquired last in frame *f−1* and continues the golden sequence from there (`mask2epi_radial`'s `tau0` and `shot_offset` options). Wedges are still consecutive equal-count chunks of the angle-sorted samples, taken circularly from the chosen start sample, so every shot has exactly `ETL` samples. The effect: the step from the last shot of one frame to the first of the next is the golden angle too (measured within 0.1°), and the wedge set is offset from frame to frame by roughly 0.4 of a wedge pitch (π/`Nshots`) instead of repeating, i.e. wedge angles interleave across frames. It cannot move a wedge by more than one pitch, because wedges are fixed by where the mask's samples fall; free golden-angle spoke directions need a mask generated along spokes (GOCART-style). Frame 0, and a bare `mask2epi_radial(mask, ETL, Nshots)` call, keep the per-frame behavior. `_compute_schedules` needs the complete `omegas`: a slice would give a different chain than the built sequence.

### Ordering: a three-pass optimization

Given a shot's point set (fixed by partitioning above), what visiting order minimizes the bottleneck objective? Three passes, each building on the last:

**Pass 1 — min-sum construction.** Minimizing the *bottleneck* directly from scratch is hard to search (accepting only strictly-max-improving moves creates huge plateaus — most candidate moves don't touch the current worst edge at all). So pass 1 first builds a tour minimizing ordinary *total* weighted length instead — a much better-behaved objective, since almost every candidate move changes it by a nonzero amount, giving local search something to descend on everywhere. This total-length tour also turns out to matter for its own sake, not just as a warm start: a path that's long in total tends to have many needlessly-large steps scattered throughout, most of which don't happen to be *the* worst step and so are invisible to a bottleneck-only search.
- Radial (an unconstrained 2D point-ordering problem): nearest-neighbor construction, refined by ordinary 2-opt (edge-swap local search on the *sum* objective) — `_sum_optimized_order`.
- Laminar is more constrained and admits an *exact* algorithm here rather than a heuristic: within one `ky` row, the set of consecutive-gap sizes along `kz` is the same regardless of which end you start from (reversing a sweep just reverses the order the same gaps are visited in), so the only real decision per row is which of its two ends connects to the *next* row's chosen entry point. That's a chain of binary decisions where each choice only interacts with its immediate neighbor — a textbook 2-state dynamic program (`_dp_row_directions`, state = "which end does this row exit from," O(number of rows), exact — not an approximation).

**Pass 2 — bottleneck refinement.** Starting from pass 1's tour (not from scratch), locally reduce the *worst* remaining step:
- Radial: best-improvement 2-opt (`_bottleneck_2opt_order`) where a move is accepted only if it strictly lowers the current maximum edge. A single segment-reversal move only ever changes two edges, so re-evaluating a candidate move in O(1) is possible by tracking just the top three largest edges beforehand (at most two can be removed by any one move, so the third-largest is always still present as a bound on "everything else"). This is also where a cheap **optimality certificate** appears: the bottleneck value of *any* Hamiltonian path can never beat the bottleneck value of the minimum bottleneck spanning tree over the same points (a Hamiltonian path is itself a spanning tree), and that lower bound is just Prim's algorithm's largest added edge (`_mst_bottleneck`). Whenever the achieved path matches that bound, it's provably globally optimal — despite the underlying problem being NP-hard in general.
- Laminar: since each row's decision is binary, pass 2 is a greedy hill-climb that flips one row's direction at a time, keeping the flip only if it strictly reduces the current worst inter-row link (`_hillclimb_row_directions_max`) — provably never worse than pass 1's tour alone, though (unlike the pass-1 DP) not guaranteed globally optimal, since it's a local search over a warm-started starting point rather than an exhaustive search of the 2^(rows) state space.

Radial additionally pins two things before searching, neither of which laminar needs (its row structure already fixes them implicitly): the sample nearest `(ky, kz) = (0, 0)` is fixed at echo index `(ETL - 1) // 2` — matching where `calc_te_tr_delays.py` places the nominal TE — and each half (before/after center) separately pins its own farthest-from-center point at the outer end, so the echo train visibly sweeps periphery → center → periphery like an actual radial spoke rather than an unconstrained tour that happens to wander near center at either end. Both passes 1 and 2 treat these as fixed endpoints of an open path and only reorder the interior.

**Pass 3 — crossing cleanup (radial only).** Passes 1-2 optimize the weighted-Chebyshev metric above, whose unit ball is a square rather than a smooth curve — it is *not strictly convex*. The classical argument that any self-crossing in a tour can always be "uncrossed" to strictly shorten it depends on strict convexity (the crossing quadrilateral's diagonals must be *strictly* longer than its sides); under a non-strictly-convex metric this can become an equality instead, so a crossing-removing move is a tie under the weighted metric and a strict-improvement-only search will never take it, even though nothing about the underlying hardware objective favors keeping the crossing. `_euclidean_uncross_refine` fixes this over the *whole* assembled shot (not each half independently — some crossings straddle the seam at the pinned center sample) in two stages, both capped so no edge may exceed the shot's already-achieved bottleneck value: first, 2-opt reversal and pairwise-exchange moves minimizing weighted *Euclidean* length instead (strictly convex, so the same uncrossing argument now goes through cleanly); second, for the rare residual crossing where even the fixing move is an exact tie in Euclidean length too (a swap across the pinned center position, where the two new edges are just a relabeling of the two removed ones), directly detect the geometric crossing and apply whichever available fixing move keeps every edge within the cap.

Full derivation, empirical results (bottleneck-only vs. two-pass vs. three-pass path length and crossing-count comparisons), and pointers to the brute-force-verified unit tests live in `lib/mask2epi.py`'s module and per-function docstrings.

## Executing on GE scanners

`.pge` files are run by the **pge2** interpreter (the Pulseq interpreter for GE from the [TOPPE](https://github.com/toppeMRI)/[PulCeq](https://github.com/HarmonizedMRI/PulCeq) projects), which has to be installed on the scanner as a research PSD. [ge/README.md](ge/README.md) says how to get a `.pge` file to run there.

The export is pure Python; no MATLAB is needed:

```
uv run python main.py --ge
```

```python
from ge.ge_export import export_to_ge
export_to_ge('output/ArbEPI.seq', 'output/ArbEPI', params)
```

Every sequence is first checked against the scanner's limits (`ge.ge_export.check_ge_feasibility` runs the check without writing anything), and one report line per limit is printed:

| Check | Result |
|---|---|
| gradient amplitude, slew rate, B1 over the hardware limit | error, nothing exported |
| peak PNS over 100% (IEC first-level controlled mode) | error, nothing exported |
| peak PNS 80–100% (over normal mode) | `WARN`, still exported; **the scanner may refuse it**, or ask for confirmation |
| acoustic resonance over its threshold | `WARN`, still exported |

The limits come from the `ScannerSpec` that `scanner` selects (`scanners.py`), which the sequence design uses too. PNS is predicted with GE's IEC 60601-2-33:2022 model and the weights `PNSwt`; leave those alone for human scans.

**If PNS is too high** lower `ro_slew_rise`, `ro_slew_fall`, `blip_slew` or `slew_derate` in `params.py`. The defaults (155/190/200/120 T/m/s) were swept for the default protocol and sit about 1 point under the 80% line, so another scanner, mask, `R`, `ETL` or resolution needs a check. The readout's ramp-up is slower than its ramp-down (POPE, [Huber et al. 2026](https://doi.org/10.64898/2026.07.22.739360)), because predicted PNS peaks at the end of each slew event; `uv run python -m plot.compare_readout_pns` compares it with a symmetric readout. `lib/CLAUDE.md` has the record of the sweeps.

The exporter was validated against MATLAB's PulCeq output: byte-identical or one float32 ULP apart on the four sequences of the time (before the dual-echo deGRE replaced the single-echo GRE).

## Architecture

Entry points and global configuration sit at the repo root; everything else lives in a subpackage grouped by role:

```
params.py                   Params dataclass + load_params() (replaces params.m)
scanners.py                 ScannerSpec hardware profiles (GE_MR750, GE_UHP)
main.py                     Generate all 4 sequences; --plot/--ge flags
quickstart.ipynb            The whole pipeline on a small simulated scan
demo.ipynb                  main.py step by step, with the diagnostic plots and the GE feasibility check
sample/                     Sampling mask generators (caipi, ticaipi, pd, rand); external_mask.py
                              is a manual escape hatch for a collaborator-supplied mask, not a
                              fifth params.sampling_method -- see sample/CLAUDE.md
lib/
  mask2epi.py                Core algorithm: partitions a 2D mask into EPI trajectories
                              (mask2epi_laminar / mask2epi_radial, selected by params.epi_trajectory)
  trap4ge.py                 GE-raster trapezoid rounding (from ../PulCeq)
  shot_start.py              Per-shot spoiler draws + fat-sat/excitation block shared by ArbEPI and EPIcal
  epi_shot.py                The pulses, gradients and delays of one EPI shot, built once for ArbEPI and EPIcal
  seq_io.py                  Every generator's epilogue (timing check, .seq write) and scan_info.mat access
  (RF/gradient helpers, TE/TR delay calculation)
sequences/                  ArbEPI, EPIcal, deGRE, noise sequence assembly
  meGRE.py                       20-echo monopolar GRE prototype (B0 + R2* + coil maps); `main.py --gre megre`
plot/
  plotting.py                Diagnostic plots (mask/PSF/trajectory/single-TR/PNS)
  plot_last_run.py           Drives plotting.py against the most recent output/ run
  compare_readout_pns.py     Symmetric-vs-POPE readout comparison (PNS figures + table)
ge/                      Pure-Python GE .pge toolchain (Pulseq -> GE), wired into main.py --ge
  ge_export.py                 GE feasibility checking / .pge export entry points
  ceq.py                       Ceq/ParentBlock/Segment data contract
  blocks.py                    Block type/dynamics/comparison (port of PulCeq's compareblocks.m etc.)
  seq2ceq.py                   Pulseq Sequence -> Ceq (port of seq2ceq.m)
  writeceq.py                  Ceq -> binary .pge (port of writeceq.m)
  read_pge.py                  .pge binary reader, used only for validation
  pns.py                       PNS check (port of pge2.pns.m)
  acoustics.py                 Acoustic-resonance check (port of check_grad_acoustics.m)
  check.py                     Combines hardware/PNS/acoustics into one FeasibilityReport
  coppe.py                     Copy .pge files to the scanner over SSH, auto-allocating entry numbers
                                (port of ../toppe/+toppe/+utils/coppe.m; UM lab-internal use)
preprocess/                Raw ScanArchives -> one reconstruction-ready file per sequence
                              (.venv-preprocessing), ported from ../epi-preprocessing -- see preprocess/README.md
  preprocess.py                 PreprocessConfig + preprocess(): gridding (cached), coil compression,
                                 maps, output <seq>_preprocessed.h5
  batch_preprocess.py           Command line: several sequences in one go
  coils.py                      Noise whitening; GCC coil compression
  epi_gridding.py               1D NUFFT ramp-sample regridding (sigpy)
  oephase.py                    Odd/even (Nyquist ghost) phase estimation + correction
  smaps.py                      ESPIRiT sensitivity maps (sigpy) + resize/mask/smooth/normalize
  b0map.py                      B0 field map via julia/b0map.jl (MRIFieldmaps.jl + ROMEO.jl)
  r2star.py                     R2* fit over the deGRE echoes (a placeholder with the dual-echo deGRE)
  grid_resize.py                deGRE grid -> EPI grid
  utils.py                      ScanArchive (GERecon), scan_info.mat and NIfTI I/O; QA figures
  julia/                        Self-contained Julia project (Project.toml + Manifest.toml, pinned)
  demo.ipynb                    Every step on one real dataset, and the settings table
recon/                        Image reconstruction (.venv-recon, uv sync), on PyTorch/mirtorch -- see recon/README.md:
                              min_x 0.5||Ax - y||^2 + g(x)
  operators.py               Encoding operators A: SENSE, SENSE_B0 (B0 phase accrual, time-segmented,
                                 L=32 in production -- swept, see recon/CLAUDE.md), SENSE_B0_R2star (+ R2* decay)
  regularizers.py               g(x): MultiScaleLowRank (multi-scale low-rank, patch SVST), WaveletTV (3D wavelet + TV)
  solvers.py                    pogm_restart (PGM/FPGM/POGM), pdhg (Condat-Vu, via mirtorch), cg
  sense.py                      Iterative SENSE driver: --reg {none,mslr,wavelet-tv}, --B0, --R2star
  rss.py                        Root-sum-of-squares, GPU-batched over frames
  utils.py                      I/O, operator norms, tSNR report (python -m recon.utils tsnr)
  studies.py                    One-off L sweep, benchmark and validation vs. ../mslr-recon
  demo.ipynb                    Every recon type on one real dataset
  demo_custom.ipynb             Your own data and your own regularizer, on a synthetic dataset
postprocess/                 Operations on recon/ output before analyze/ (main .venv, `uv sync --extra analyze`) -- see postprocess/README.md:
  motion.py                     Rigid-body motion correction: FSL MCFLIRT if found, else scipy registration; shared resampling
  brainmask.py                  Brain mask: BET on the T1-weighted deGRE, registered to the EPI mean (flirt); applied to the corrected series
  __main__.py                   `python -m postprocess --recon ... --out ... [--brain-mask-from ...]`
analyze/                     Task activation maps from reconstructions (main .venv, `uv sync --extra analyze`) -- see analyze/README.md:
  design.py                     Task blocks x canonical HRF, DCT drift terms, constant
  glm.py                        GLM with SPM-style AR(1) prewhitening; t, FDR
  mask.py                       Brain mask: FSL bet if on PATH, else brainextractor
  io.py                         recon .h5 (summed image, per-scale components) in, NIfTI out
  run.py, __main__.py           analyze_recon and `python -m analyze`
  compare.py                    Several reconstructions or scales: maps, time courses, spectra (`python -m analyze.compare`)
  report.py                     Markdown report of an analysis folder: peaks, time courses, spectra, reliability
  score.py                      A reconstruction against a known truth (`python -m analyze.score`)
  demo.ipynb                    Motion correction to activation maps, on a synthetic series
simulate_fmri/               Simulated scan sessions acquired with ArbEPI's schedules (.venv-simulate, uv sync)
                              -- see simulate_fmri/README.md
  session.py                    Raw readouts of all four scans for preprocess/ to read, plus the truth
  forward.py                    Signal equation: ramp-sampled EPI readouts and deGRE k-space from spins on a fine grid
  b0.py                         B0 map from the head's susceptibility (dipole convolution, air cavities, shim)
  coils.py                      Receive array defined in space; coil noise covariance
  task.py                       Block paradigm, canonical HRF, the BOLD response and its regional delays
  physio.py                     Physiological noise (BOLD-like, cardiac, respiratory, drift)
  study.py                      Repetitions of an experiment through preprocess/ and recon/, resumable
  analysis.py                   Activation maps on the T1w image, ROC curves, mixed-binomial test-retest model
  protocol.py, phantom.py       scan_info.mat reader; BrainWeb and analytic phantoms, activation regions
  demo.ipynb                    A visual-motor study: four runs, spectra, activation maps, ROC, reliability
tests/                       Unit tests (pytest)
docs/review-findings.md      Numbered backlog of code-review findings (open and resolved)
docs/TODO.md                 Planned work
docs/pipeline/               Pipeline diagram: make_pipeline.py generates pipeline-{light,dark}.svg
```

Index convention: internal computation is 0-based throughout (mask2epi's `schedule`, sampling masks, etc.). `output/scan_info.mat` is written with `schedules`' (ky, kz) channels converted to 1-based (matching what MATLAB-side reconstruction code expects) — `parts` is already a 1-based shot label with 0 = unsampled, so it needs no conversion.

`output/scan_info.mat` (kxo/kxe, schedules/parts, and a snapshot of the scan scalars `preprocess/` needs — consolidating what used to be three separate files, `samp_locs.mat`/`params.mat`/`kxoe<Nx>.mat`) is written via `hdf5storage` in MATLAB v7.3 format (HDF5-based), matching the original MATLAB code's `save(..., '-v7.3')`. `scipy.io.savemat`/`loadmat` cannot write or read v7.3 at all — use `hdf5storage.loadmat` (or `h5py` directly) to read these files from Python, not `scipy.io.loadmat`.

See [ArbEPI's README](https://github.com/rextlfung/ArbEPI) for background on the sampling methods and `mask2epi_laminar`'s original (MATLAB) partitioning design — see [Trajectory computation](#trajectory-computation-libmask2epipy) above for the ordering optimization and `mask2epi_radial`, both this port's own addition with no MATLAB counterpart.

`preprocess/` is a separate `pyproject.toml` optional-dependency group (`preprocessing`) with its own venv (Python 3.10, since GE's Orchestra SDK is ABI-locked to it) -- see [preprocess/README.md](preprocess/README.md) for setup, usage, outputs and design. The SDK itself is distributed as a GitHub release, accessible by request: [GEHC-External/MR-Orchestra-SDK-Python](https://github.com/GEHC-External/MR-Orchestra-SDK-Python/releases).

`recon/` is likewise its own optional-dependency group (`recon`: PyTorch, mirtorch, ...) in a dedicated venv (`.venv-recon`), but unlike `preprocess/` it is installed from `uv.lock` (`UV_PROJECT_ENVIRONMENT=.venv-recon uv sync --extra recon --extra test`); it stays separate from `.venv` because `uv sync` is exact and would remove torch whenever the main environment is synced without the `recon` extra -- see [recon/README.md](recon/README.md) for setup, commands, inputs and outputs.

`simulate_fmri/` is a third optional-dependency group (`simulate`: `brainweb-dl` for the phantom) with its own venv, `.venv-simulate`, installed from `uv.lock` together with `preprocessing` and `recon` so a simulated session can be preprocessed, reconstructed and scored in one environment (`UV_PROJECT_ENVIRONMENT=.venv-simulate uv sync --extra simulate --extra preprocessing --extra recon --extra test`; no GERecon needed) -- see [simulate_fmri/README.md](simulate_fmri/README.md) for what it models, the measurements its sizes come from, and how it relates to `simulate_fmri/from_real.py`.

## Documentation

The pipeline diagram is generated by `docs/pipeline/make_pipeline.py`: edit `draw()` there, run `uv run python docs/pipeline/make_pipeline.py`, and commit the script and both SVGs (`tests/test_pipeline_diagram.py` checks them).

The documentation site, <https://arbepi-python.readthedocs.io> (Read the Docs; configured by `.readthedocs.yaml`, rebuilt on every push to `main`), is built from this README, the per-package READMEs and the docstrings: the guides are these README files themselves, and the API reference is generated by Sphinx autosummary, so it follows the code. To build it locally:

```
uv run --extra docs sphinx-build -b html docs docs/_build/html
```

then open `docs/_build/html/index.html`. See `CLAUDE.md`'s "Documentation site" section for how the pieces fit.

## Differences vs. MATLAB original

The sequence-generation side (`params.py`, `main.py`, `sample/`, `lib/`, `sequences/`, `plot/`) is the port of the MATLAB original; `ge/`, `preprocess/` and `recon/` port other toolchains (see [References](#references)). A few things from the original MATLAB repo are handled differently — see below.

- **GE `.pge` export**: `ge/` is a pure-Python port of the PulCeq/pge2 toolchain (`seq2ceq`, `writeceq`, and the `pge2.pns`/`check_grad_acoustics` feasibility checks), and is the operative path for `ge/ge_export.py`/`main.py --ge` — no MATLAB round trip, no sibling `../pulseq`/`../toppe`/`../PulCeq`/`../ArbEPI` checkouts required. Validated field-by-field and, for two of the four default sequences at the time (before `GRE` became today's dual-echo `deGRE`), byte-for-byte against real MATLAB output, including end to end through `main.py --ge` itself (see `ge/`'s module docstrings and `ge/CLAUDE.md`). See [Executing on GE scanners](#executing-on-ge-scanners) above.
- **Fat-sat RF pulse**: a min-phase SLR pulse like the MATLAB original's (`toppe.utils.rf.makeslr`), designed by `lib/slr.py`, a small port of SigPy's `dzrf`. It is longer and narrower than the original's (TBW 2 over 6 ms instead of TBW 3 over 4 ms) so it leaves water alone: the original's parameters tip on-resonance water by 9°, and the Gaussian this port used before by 26°, which caused most of the temporal fluctuation in static phantom scans (`docs/review-findings.md` item 255).
- **Water excitation** (not in the MATLAB original): `params.excitation = 'water'` swaps the fat-sat pulse, its crusher and the sinc excitation for a slab-selective binomial 1-3-3-1 water-excitation train (`lib/make_water_excitation.py`), 8.0 ms shorter per shot on the default protocol. The default since 2026-09-30; `'fatsat'` remains available.
- **Plotting** (`plot/plotting.py`) covers the sampling mask, k-space trajectory, point-spread-function, and single-TR pulse-diagram plots. The interactive scroll/slider mask viewer from the MATLAB repo is not ported. The single-TR plot (`plot_one_tr`) isn't a custom pulse-diagram renderer — it's a thin wrapper around pypulseq's own `Sequence.plot()`. Mask/PSF/trajectory plots take an optional `frame_idx` to select one frame out of a multi-frame run; see `plot/plotting.py`'s module docstring for why the per-frame trajectory plot draws through exact-sliced ADC samples rather than the fine continuous line pypulseq's `calculate_kspace()` returns for the whole sequence. `plot/plot_last_run.py` drives all of this against the most recent `output/` run (`uv run python main.py --plot`, or standalone via `uv run python -m plot.plot_last_run`).
- **Poisson-disc sampling** (`sample/pd_sample.py`) is a local reimplementation, not a dependency on [SigPy](https://github.com/mikgroup/sigpy) (whose `sigpy.mri.poisson` both `../ArbEPI/lib/pd_sample.m` and this module's algorithm are based on). SigPy was tried directly and rejected: its own `poisson()` has an unbounded `while slope_min < slope_max` binary-search loop with no iteration cap, which hangs forever on small/coarse grids where no achievable density slope lands within `tol` of the target acceleration (reproduced independently of any code in this repo — confirmed via `sigpy.mri.poisson` alone). Separately, both `../ArbEPI/lib/pd_sample.m` and this module's own first version had a *different* bug (not reseeding the point-placement RNG identically on every binary-search iteration, unlike real SigPy), which made the search non-convergent and slow rather than truly infinite. A third bug (a missing `nx*ny` active-list cap that real SigPy has) let the point-placement active list grow unboundedly in the same radius-floor/dense-center regime. `pd_sample.py`'s docstring has the full writeup of these and of later fixes (the seed point is now marked occupied, the exact-count fill stays inside the `crop_corner` ellipse, and the calibration rectangle is exempt from that crop); the local implementation fixes all of them and adds a bounded outer-search iteration cap (`max_search_iters`) that SigPy itself lacks. The point-placement core is still JIT-compiled with [numba](https://numba.pydata.org/) -- a narrow, single-function dependency (unlike depending on the `sigpy` package wholesale) -- since even with all three fixes it's an inherently sequential loop that can run hundreds of thousands of iterations for worst-case seeds, and pure Python can't get there without JIT (measured ~1-12s/frame in pure Python vs. ~0.02-0.2s/frame JIT-compiled, at production scale).

## References

Source repositories this port is derived from or ports code from:

- [rextlfung/ArbEPI](https://github.com/rextlfung/ArbEPI) — the MATLAB/Pulseq original this repo ports.
- [rextlfung/epi-preprocessing](https://github.com/rextlfung/epi-preprocessing) — the MATLAB original `preprocess/` ports.
- [HarmonizedMRI/PulCeq](https://github.com/HarmonizedMRI/PulCeq) — `ge/` ports `seq2ceq.m`/`writeceq.m`/`pge2.pns.m`/`check_grad_acoustics.m` from here.
- [HarmonizedMRI/B0shimming](https://github.com/HarmonizedMRI/B0shimming) — `sequences/deGRE.py` is adapted from this repo's `writeB0.m`.
- `../mslr-recon` (Julia, MIRT.jl) — the multi-scale low-rank reconstruction `recon/` started as a port of, and was validated against on real scanner data (see `recon/CLAUDE.md`).

Libraries this repo depends on:

- [pypulseq](https://github.com/imr-framework/pypulseq) — Pulseq sequence assembly (MIT).
- [SigPy](https://github.com/mikgroup/sigpy) — ESPIRiT sensitivity maps and NUFFT ramp-sample gridding in `preprocess/` (BSD); `sample/pd_sample.py` is also an independent reimplementation of `sigpy.mri.poisson`'s Poisson-disc algorithm (see that module's docstring for the bugs found in both it and the MATLAB original that motivated the reimplementation).
- [Numba](https://numba.pydata.org/) — JIT compilation for `pd_sample.py`'s point-placement core.
- [PyTorch](https://pytorch.org/) and [MIRTorch](https://github.com/guanhuaw/MIRTorch) — the linear operators, time-segmented B0 approximation (`mri_exp_approx`) and primal-dual solver behind `recon/` (BSD).
- [BrainWeb](https://brainweb.bic.mni.mcgill.ca/) — the digital brain phantom of `simulate_fmri/` (Collins DL et al., IEEE Trans Med Imaging 1998;17(3):463-468, [doi:10.1109/42.712135](https://doi.org/10.1109/42.712135); Aubert-Broche B et al., NeuroImage 2006;32(1):138-145, [doi:10.1016/j.neuroimage.2006.03.052](https://doi.org/10.1016/j.neuroimage.2006.03.052)), downloaded on first use by [brainweb-dl](https://github.com/paquiteau/brainweb-dl). Until 2026-12 it came through [SNAKE-fMRI](https://github.com/mind-inria/snake-fmri) (Comby, Vignaud, Ciuciu, [arXiv:2404.08282](https://arxiv.org/abs/2404.08282)), which also drove a since-removed Cartesian "ideal" simulation mode; its occipital activation region is still used.
- [PyWavelets](https://github.com/PyWavelets/pywt) — wavelet filter taps for `recon/regularizers.py`'s `Wavelet3D` (MIT).
- [BART](https://mrirecon.github.io/bart/) — considered for coil compression/whitening/parallel imaging and explicitly dropped in favor of plain numpy + SigPy (see `preprocess/CLAUDE.md`); noted here since several docstrings describe what this repo does *instead* of calling it.
- [MRIFieldmaps.jl](https://github.com/MagneticResonanceImaging/MRIFieldmaps.jl) — B0 field map estimation (MIT), invoked as a subprocess from `preprocess/b0map.py` via the self-contained Julia project in `preprocess/julia/`; requires a separate `julia` install (see `preprocess/README.md`), not otherwise part of this repo's Python dependency set.
- [ROMEO.jl](https://github.com/korbinian90/ROMEO.jl) — phase unwrapping (MIT), used by `preprocess/julia/b0map.jl` to build the field map solve's initial guess; same Julia project as MRIFieldmaps.jl above.

Proprietary, not distributed with this repo:

- [GE Orchestra SDK / GERecon](https://github.com/GEHC-External/MR-Orchestra-SDK-Python) — required to read raw GE ScanArchive files in `preprocess/utils.py`; installed separately by the user under GE's own license terms, not covered by this repo's license.

Algorithms and standards:

- ESPIRiT: Uecker M, Lai P, Murphy MJ, et al. "ESPIRiT — an eigenvalue approach to autocalibrating parallel MRI: where SENSE meets GRAPPA." *Magn Reson Med.* 2014;71(3):990-1001.
- Shinnar-Le Roux (SLR) pulse design: Pauly J, Le Roux P, Nishimura D, Macovski A. "Parameter relations for the Shinnar-Le Roux selective excitation pulse design algorithm." *IEEE Trans Med Imaging.* 1991;10(1):53-65. (Implemented by `lib/slr.py`, ported from SigPy's `sigpy.mri.rf.dzrf`, for the fat-sat pulse in `lib/make_fatsat_rf.py`; the MATLAB original's `toppe.utils.rf.makeslr` implements the same design.)
- Golden-angle ordering: Winkelmann S, Schaeffter T, Koehler T, Eggers H, Doessel O. "An optimal radial profile order based on the Golden Ratio for time-resolved MRI." *IEEE Trans Med Imaging.* 2007;26(1):68-76. ([open-access copy](https://pmc.ncbi.nlm.nih.gov/articles/PMC9189059/); applied in `lib/mask2epi.py`'s `_golden_angle_shot_order`, see that function's docstring.)
- Regularized B0 field map estimation: Lin CY, Fessler JA. "Efficient Regularized Field Map Estimation in 3D MRI." *IEEE Trans Comput Imaging.* 2020;7:60-73. (Implemented by MRIFieldmaps.jl, invoked from `preprocess/julia/b0map.jl`.)
- Phase unwrapping: Dymerska B, Eckstein K, Bachrata B, Siow B, Trattnig S, Shmueli K, Robinson SD. "Phase unwrapping with a rapid opensource minimum spanning tree algorithm (ROMEO)." *Magn Reson Med.* 2021;85(4):2294-2308. (Implemented by ROMEO.jl, used in `b0map.jl` to build the field map solve's initial guess -- see the script's header for why the naive two-point guess isn't safe to use directly.)
- Coil compression: Zhang T, Pauly JM, Vasanawala SS, Lustig M. "Coil compression for accelerated imaging with Cartesian sampling." *Magn Reson Med.* 2013;69(2):571-582. (GCC, `preprocess/coils.py`.)
- Multi-scale low rank: Ong F, Lustig M. "Beyond low rank + sparse: multiscale low rank matrix decomposition." *IEEE J Sel Top Signal Process.* 2016;10(4):672-687, [arXiv:1507.08751](https://arxiv.org/abs/1507.08751). (`recon/regularizers.py`'s `MultiScaleLowRank` and its lambda weights.)
- Time-segmented B0 correction: Sutton BP, Noll DC, Fessler JA. "Fast, iterative image reconstruction for MRI in the presence of field inhomogeneities." *IEEE Trans Med Imaging.* 2003;22(2):178-188. (`recon/operators.py`'s `SENSE_B0` sign convention.)
- PNS-optimized EPI readout (POPE): Huber et al., "PNS Optimized Pulses for EPI," bioRxiv 2026, [doi:10.64898/2026.07.22.739360](https://doi.org/10.64898/2026.07.22.739360). (`lib/make_readout_grads.py`'s asymmetric readout.)
- Peripheral nerve stimulation: IEC 60601-2-33:2022, the PNS prediction model `ge/pns.py` implements (ported from PulCeq's `pge2.pns.m`).
