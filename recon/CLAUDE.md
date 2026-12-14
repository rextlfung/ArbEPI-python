# CLAUDE.md: `recon/`

Design notes for `recon/`, loaded when working in this folder. The documentation
site shows these sections by heading (`docs/design_*.md`), so keep the headings
in step with those markers. Repository-wide rules are in the root `CLAUDE.md`.

### `recon/` -- image reconstruction (RSS, iterative SENSE with B0/R2* and low-rank / wavelet-TV priors), on `mirtorch`

User-facing documentation (setup, commands, inputs/outputs, the operators,
regularizers and scaling conventions) is `recon/README.md`; this section keeps
the design history behind it.

Every iterative method in `recon/` solves `min_x 0.5*||A x - y||^2 + g(x)`,
and the layout follows that split (restructured 2026-09-25 from a merged set
of older modules; see git history for those):

| file | contents |
|---|---|
| `operators.py` | the encoding operator A: `SENSE` (smaps -> FFT -> sample), `SENSE_B0` (time-segmented B0 phase accrual), `SENSE_B0_R2star` (phase accrual + R2* magnitude decay), and builders `build_sense`/`build_sense_b0`/`build_sense_b0_r2star` returning a per-frame `BlockDiagonal` |
| `regularizers.py` | g(x): `MultiScaleLowRank` (multi-scale low-rank prox/cost, patch SVST, `SumScales`), `WaveletTV` (`Wavelet3D` + periodic finite differences, `SectionProx`), `SpatioTemporalWaveletTV` (`WaveletTV` on every frame jointly via `PerFrame`, plus non-periodic temporal TV as its own prox, `TemporalTVProx`, PDHG's proximable term -- review item 263), `TemporalHighPass` (DCT projector onto temporal frequencies above a cutoff, for the smooth penalty (mu/2)\|\|P x\|\|^2) |
| `solvers.py` | `pogm_restart` (PGM/FPGM/POGM with gradient restart + `conv_tol`), `pdhg` (Condat-Vu primal-dual via mirtorch's `FBPD`, for regularizers without a closed-form prox), `cg` |
| `sense.py` | driver: `run_sense(reg=...)` + CLI (`--reg {none,mslr,wavelet-tv}`, `--B0`, `--R2star`, `--frames`, `--patch`/`--stride`, `--hp-weight`/`--hp-cutoff` (any reg), `--lamb-ttv`/`--joint` (wavelet-tv), `--tag`, ...). `none` -> CG, `mslr` -> POGM, `wavelet-tv` -> PDHG (TV has no closed-form prox), per frame unless a temporal term or `--joint` makes it joint. `--device` defaults to cuda if available, else cpu (everything also runs on CPU, slowly) |
| `rss.py` | root-sum-of-squares, GPU-batched over frames |
| `utils.py` | I/O (`read_frames_cropped`, `load_*`, `load_and_gather_ksp`, `save_result`, ...), operator norms (`estimate_spectral_norm`, `check_operator_unitary`), `tsnr_report` (`python -m recon.utils tsnr`) |
| `studies.py` | the one-off `sweep`/`benchmark`/`validate` analyses (`python -m recon.studies ...`) |
| `demo.ipynb` | runs every recon type on `20260915ball/2_6x_2.4mm` |
| `demo_custom.ipynb` | own k-space (the `_preprocessed.h5` layout), own regularizer, on a synthetic dataset |

Outputs land in `<datdir>/recon/sense_<reg>[_b0|_b0r2star]/` and
`<datdir>/recon/rss/` (older runs used `sense_lowrank*/` -- `--reg mslr` was
`--reg lowrank` until 2026-09-28 -- `mslr_b0/`, `mslr_local*/`, `cs_b0*/`,
`cgsense*/`, `basic/`). `wavelet-tv` moved from sigpy's PDHG to mirtorch's
FBPD (`solvers.pdhg`), so its results are not identical to older `cs_b0*` runs.

**Data and operator scaling for the low-rank lambda weights (2026-09-26).**
Ong & Lustig (arXiv 1507.08751, Sec. IV eq. 3-4 and Sec. VI) set
`lambda_i ~ E[||G||*_(i)] = sqrt(m_i) + sqrt(n_i) + sqrt(log(MN/max(m_i, n_i)))`
for `G` a unit-variance i.i.d. Gaussian matrix -- i.e. the weights assume
unit-variance white noise in the matrix being decomposed. The paper only
decomposes fully observed matrices (its DCE-MRI example is fully sampled
image data); with an MRI forward model, `run_sense` meets that assumption
the way `../mslr-recon` does -- unit-variance k-space noise and a unit-norm
operator:
- **k-space noise**: `preprocess()` pushes the noise-scan readouts through
  the same whitening -> coil compression -> regridding -> odd/even phase
  correction as the EPI data (`grid_noise`) and records the result as
  the `noise_var` attr of `<seqname>_preprocessed.h5`; `run_sense` divides the
  k-space by `sqrt(noise_var)`. Whitening targets 1 -- measured 0.93
  (`2_6x_2.4mm`) and 1.05 (`1_1x_5.4mm`) on `20260915ball` -- so this is
  normally a few-percent correction. Files without the attr (no noise scan)
  are used as is.
  Estimating the noise from the acquired k-space itself doesn't work on these
  high-SNR datasets: the outer (ky, kz) shell and even the x-background of
  hybrid (x, ky, kz) space (where kx is fully sampled, so there's no aliasing)
  read E|n|^2 ~ 500-10000, dominated by signal leakage, not noise.
- **operator**: `mslr` divides A by `sigma1A` (`normalize_operator`,
  default on). `SENSE` with RSS-normalized smaps already has sigma1 ~ 1; the
  B0 operators measure ~1.2-1.9.
- Neither scaling is undone on the output (not quantitative imaging). The
  previous approach (dividing the data by std(A^H n), which made image-domain
  noise unit variance and so weakened lambda by ~sqrt(R)) is gone.
- lambda defaults (2026-12-02, user decision: one hard-coded multiplier) to
  `NOISE_FLOOR_MULTIPLIER` (2) x each scale's Monte Carlo noise floor
  (`regularizers.noise_floors`: top singular value of unit k-space noise through the
  run's own A^H, 99th percentile over non-overlapping patches). Measured on the
  20261123_mslr_validation testbed (no B0, R 6 and 10, converged with 300-400
  iterations): residual fluctuation and frame error were the same at 1, 2 and 3 x the
  floor (noise and incoherent aliasing are removed by the converged data consistency,
  not by the size of lambda), and a larger multiple only cost activation amplitude; on
  injected real data (R 10, POGM 100 iterations) 2 x kept less amplitude than 1 x
  (0.87 vs 0.91, 123 voxels) and left less fluctuation (4.2 vs 5.9%). Three
  mask-informed rules were tried and dropped there: lambda scaled by the residual
  (the real residual is ~290x thermal noise, model mismatch, and erased the
  activation), decreasing lambda (same solution, slower than POGM), and message-passing
  thresholds (the iterate's error is far less aliased by its own masks than by fresh
  ones, 0.11-0.32x). `--lambda-global` (Ong & Lustig's closed form) remains as an
  override; it defaulted to R until then, which erased small activations.

It started as a Python/PyTorch port of the companion Julia repo `../mslr-recon`
(multi-scale locally-low-rank fMRI reconstruction, Ong & Lustig 2016),
built on [mirtorch](https://github.com/guanhuaw/MIRTorch) in place of
MIRT.jl + LinearMapsAA, and consumes this repo's own `preprocess/` output
directly (`<seqname>_preprocessed.h5`'s `ksp_epi_zf`, `smaps`, `b0_map`,
`r2star_map`).

**All of `recon/` runs in `.venv-recon`** (the `recon` optional-dependency
group: torch, mirtorch, h5py, nibabel, PyWavelets, scipy, matplotlib,
ipykernel, nbclient), a dedicated venv since torch has no reason to share one with
GERecon's Python-3.10/numpy<2.0-locked `preprocessing` extra. Unlike
`.venv-preprocessing` it is built from `uv.lock` (`UV_PROJECT_ENVIRONMENT=
.venv-recon uv sync --extra recon --extra test`, 2026-09-29). It stays out of
`.venv` because `uv sync` is exact -- a plain `uv sync --extra test` would
uninstall torch from a shared environment -- and for the same reason anything
`uv pip install`ed into `.venv-recon` by hand (e.g. a different CUDA torch
build) is removed by the next sync; pin such a build in `pyproject.toml`
(`[[tool.uv.index]]` + `[tool.uv.sources]`) instead. There is no
longer a torch-free subset. Tests gate on `pytest.importorskip("torch")`/
`("mirtorch")`, so the main test suite still collects without it.

**Patch SVST** (`regularizers.py`, ported from `../mslr-recon/src/recon.jl`)
batches patches into one SVD call per memory-budgeted chunk rather than looping
per patch like the Julia original. Which SVD runs was measured on the lab
server (2026-10-19; see "Performance on the lab server" below): torch's batched
SVD does *not* parallelize over the batch on the CPU (216 x 120 patches:
5.9 ms/matrix with 32 threads, 3.4 with 1), so the CPU path is a thread pool of
single-threaded LAPACK calls (`_svd_cpu_pooled`, 0.15-0.8 ms/matrix), and on
the GPU the default driver (gesvdj, 5.3 ms/matrix, 3e-5 relative error against
float64) loses to cuSOLVER's `gesvda` (0.57 ms, 4e-7) for batches of moderate
matrices (`_svd`, `_uses_gesvda`). `gesvda` raises on exactly rank-deficient
input (zero or duplicated rows/columns), so `_svd` falls back to the default
driver on any raise or non-finite output; its workspace is 15-24x its input
(the default driver's is 2.6x), so its calls are capped at 96 MB of input
(`_svd_chunk_bytes`) however large `max_chunk_bytes` is. The single
whole-volume matrix of a global patch keeps the default driver (faster and
lighter there). The exact-zero shortcut is now a skip: patches with
`‖X‖_F <= beta` threshold to exactly zero, so they never reach the SVD (which
cuSOLVER cannot take as subnormal or all-zero input, and which is wasted work
on the noise-only background patches); a NaN patch is kept so it fails
loudly. The thresholded patch is rebuilt from the leading components only,
those with a singular value above beta. **`pogm_restart`**
(`solvers.py`, from `../mslr-recon/src/mirt_mod.jl`) is faithful in the
momentum/restart math but drops Julia's GPU-memory mechanics (manual buffer
aliasing, forced `GC.gc()`/`CUDA.reclaim()`); it is kept instead of
mirtorch's own `POGM`, which has no FPGM/PGM variants and different
restart/stopping rules.

**Unshrinking** (`recon/unshrink.py`, `--unshrink`, on by default; 2026-12-03, user
decision after reading the source): Mazumder, Hastie & Tibshirani, JMLR 2010, Section 7,
eq. 25 -- keep the converged solution's singular vectors, refit its singular values to
the data without the penalty (CG on the solver's own smooth term, real coefficients, at
most 30 iterations). The components refit are those the last prox kept, on its grid
(`MultiScaleLowRank.last_shifts`), so there is no rank cutoff. The solver's own image is
kept as `X_recon_shrunk` (`X_shrunk` with several scales; user decision: compare the
two first, drop it if storage becomes a problem), `--init` continues from it, and
`analyze --image X_recon_shrunk` / `postprocess` carry it (and `analyze.report`, from the summary's recorded `image`, since 2026-12-04; before, a shrunk report silently drew its time series from `X_recon`). Not eq. 26 (r x r per patch:
over-fitting risk, per the paper). Measured first in `20261123_mslr_validation` (study
script `debias_b0.py`, fixed grid, 0.02 lambda rank cut): injected 3% activation, R 10,
lambda 2 x floor, amplitude 0.87 / 0.66 -> 0.99 / 0.83 (123 / 19 voxels), t -8% / +9%.
Out of memory in unshrink (2026-12-04, user request after it cost a 20261117vis x-slab its
100 GPU iterations): the error used to reach `run_sense`'s fallback, which restarts the
*whole solve* on the next solver/device (the CPU redo ran at 2040 s/iteration vs 145 on the
GPU). Now `_solve_mslr` frees the solver's cached forward product before unshrink, catches
an out-of-memory error inside it and returns the shrunk solution (`unshrunk` False,
`unshrink_error`); the `.h5` stores the last prox's grid as `prox_shifts`, and
`--init FILE --niter 0` (the CLI's `--niter 0` used to mean the default) unshrinks FILE on
that grid, equal to unshrinking at the end of the solve
(`test_init_with_zero_iterations_unshrinks_a_saved_solve_on_its_grid`).

**Cycle spinning** (`MultiScaleLowRank(cycle_spin_seed=...)`, 2026-10-16, user request;
on by default with non-overlapping patches since 2026-12-01, user decision,
`--no-cycle-spin` / `cycle_spin_seed=None` for a fixed grid): one shift per
iteration, as in BART's `randshift` and Saucedo et al. (IEEE TMI, locally low
rank with random patch shifts), not several averaged. The convergence proof
(Kamilov et al., IEEE SPL 2014) needs a step shrinking as 1/sqrt(iteration); ours
is constant. Each prox moves every local scale's grid by a random shift
in `[0, stride)` per axis, thresholds a non-overlapping grid and moves back
(`shifted_patchSVST`), instead of averaging overlapping patches. Motivation,
measured on 20261006tap run A, all 660 frames, B0, one local scale, PGM, 3
iterations (a 48 GB card with another user's 3 GB on it): the solver state,
not the series, is what does not fit -- two scales (global + 6^3) ran out of
memory with PGM (44 GB), POGM does not fit even with one scale (PGM 33.4 GB,
FPGM 38 GB at 6^3 stride 6); the patch step scales as patches x (m n^2), so
9^3 patches at stride 3 (14,000 SVDs of 729 x 660) did not finish one
iteration in 57 min, stride 5 took 1377 s/iteration (27.8 GB) and a
non-overlapping grid is projected at about 6 min. The penalty changes every
call, so it is not one objective: `last_cost` and the cost trace are of the
call's own grid, early stopping and POGM's restart are not guaranteed meaningful (PGM
with `--conv-tol 0` is the conservative choice). Not checked: that it matches true overlap in
image quality.

**Mirrored patch-grid edges (2026-12-03, user decision, for 10^3 patches on the
216 x 216 x 48 20261117vis run).** Before, a patch size that did not divide an axis
got a last window shifted back to end on the edge, overlapping its neighbor and
averaged with it, and cycle spinning rolled the volume periodically, so edge patches
held the opposite side of the FOV (in z, where a slab-selective excitation fills the
FOV, the top and bottom slices of the brain). Now `shifted_patchSVST` mirror-pads
(`mirror_pad`, numpy's `'symmetric'`: `_mirror_pads` puts `shift` voxels in front and
as many at the back as the last window needs), thresholds an exact tiling and crops;
`cost`, `noise_floors` and `unshrink._ScaleBasis` use the same grid (the basis is the
crop of the padded synthesis; its adjoint embeds in zeros). A divisible, unshifted
grid is unchanged. Mirrored voxels count in the nuclear norm, so `cost(prox(X))`
differs slightly from `last_cost` where padding was needed. Zero padding was the
alternative (an exact prox of the smaller edge patch at the same lambda, relatively
stronger at the edge); mirroring keeps every patch's statistics like an interior one. `--init`
(`run_sense(fn_init=)`) starts `--reg mslr` from an earlier recon's `X` to run more
iterations; for PGM that is exactly the longer run (`test_run_sense_init_continues_a_pgm_run_exactly`).

**Running out of memory (2026-12-02, user decision).** `run_sense` with no
`device`/`mom` tries the GPU with POGM, FPGM, then PGM, then the CPU in the same
order (`_out_of_memory` catches torch's GPU and CPU allocation errors and numpy's
`MemoryError`), reusing a measured `sigma1A`; the command line's `--mom`/`--device`
default to `None` for that. Before, only the command line fell back, only between
solvers, and `run_sense`'s own default was FPGM. The recon `.h5` no longer stores
`omega` (it was the (Nx, Ny, Nz, Nt) bool mask, Nx-fold redundant and unread: 420 MB
for a 516-frame 136 x 136 x 44 run, a byte per voxel and frame), and the `.json`
records `volume_tr` (from the preprocessed file), the default of `analyze --tr`.

**Chunked data consistency** (`--dc-chunk FRAMES`, `solvers.ChunkedDataFidelity`,
2026-10-20, user request: 1.6 mm run C, 516 frames, 23 coils, 136 x 136 x 44, did
not fit one local scale of PGM on a card with 38 GB free to us -- other users held
9.6 GB -- on `e5a001c` either, #55's lighter SVD included, because the limit was not
the patch step: 9^3 and 13^3 patches both failed in the first iteration at the same
35.7 GB allocated). The data-consistency term held the series' k-space, A x and the
residual on the device, Nc / R = 2.3 image series each (7.7 GB). With `--dc-chunk` the
gathered k-space stays in host memory as (Nt, K, Nc) (page-locked on a GPU), and cost
and gradient come out of one pass over the frames, a chunk at a time (A is a
`BlockDiagonal`, so a frame needs only its own block): the one forward product per
iteration that #55 reuses is kept, holding the gradient instead of A x. Same result up
to the order the cost is summed (`tests/test_recon_chunked_dc.py`, with and without the
high-pass penalty). Speed does not depend on the chunk size, because A was applied
frame by frame anyway (8 frames of run C: 0.22 s/frame at chunks of 1, 2, 4 and
unchunked, 0.16 at 8, on a GPU shared with another job). **What it bought was smaller than first estimated:** about 20 GB was
predicted from 3 x 7.7 GB of k-space-sized buffers, but the 9^3 probe peaked at 35.9 GB
allocated, so the saving is the 7.7 GB of resident k-space plus some temporaries
(unchunked would have needed about 43 GB); the remaining peak is the solver's
image-sized state, about ten buffers of 3.4 GB. It fits 38 GB with about 2 GB to spare,
and a larger matrix or more frames would not. Run C 9^3 then ran 100 iterations in five
segments of 20 (`--init`, a new cycle-spin seed each), 4.0 h (143 s/iteration with the
setup of each segment),
because the GPU had to be free by a deadline and a segment is saved when it ends.

**X-slabs** (`recon/xslabs.py`, `--x-slabs N`, 2026-12-06, user request after the 20261117vis
1 mm run did not fit the A6000 whole): kx is fully sampled, so after an inverse FFT along kx the
data term is a sum over x and a slab is exactly that part of the problem (CG in slabs = whole to
3e-7; the separation of Lustig, Donoho & Pauly's 3D Cartesian CS, MRM 2007,
doi:10.1002/mrm.21391, whose per-plane penalty made it exact); only the 3D patches of `mslr`
couple across a cut. Slabs overlap by `--x-margin` (default two
patch widths), start on the patch grid (so their grids are the full volume's, shift for shift,
under cycle spinning: an off-grid start gave a different tiling, 8-18% apart), and get the full
volume's sigma1A and noise floors, measured once in a subprocess. Worst-x difference from the
whole-volume solve on synthetic data: 5-11% with no margin, 0.01-0.08% at two patch widths, 1e-6
at three. Every slab is solved in its own process: in one process the second slab ran out of
memory twice (20261117vis, Dec 4 and 5) with 22 GB cached but unused by PyTorch (checked on the
CPU: no tensor outlives a solve but the scatter buffer, so it was the allocator's cache, which
`main()` now empties). Not allowed: `full` patches, `wavelet-tv` (coarse wavelets span tens of
voxels and wrap), `--b0map`, `--init`. **On real data** (2026-12-07; 20261117vis frames 10-49, B0,
10^3 patches, PGM 60, 2 slabs vs whole volume, in-object): margin 20 differs 3.2e-5 overall, 5.9e-5
at the cut (x = 108), per voxel at most 1.8e-3; a ~3e-5 floor far from the cut is the same with
either margin (cause not isolated). With margin 0 on the left slab (the right one has 8 from the
patch alignment): 1.9% at x = 107, up to 14% in single voxels. So the default margin stays.

`SENSE_B0`/`SENSE_B0_R2star` add B0 off-resonance (and R2* decay) modeling on
top of `SENSE` -- see the "B0 off-resonance correction" subsection below for
the design and investigation history. `studies.py`'s `sweep` and `benchmark`
are the one-off analyses that produced the numbers cited there.

**`recon/operators.py`'s `SENSE`** is a custom `mirtorch.linear.
linearmaps.LinearMap` subclass, not `mirtorch.linear.mri.Sense` directly --
deliberately, despite `Sense` (with `norm='ortho'`) implementing
mathematically the exact same convention as `../mslr-recon/src/sense_gpu.jl`'s
`Asense_gpu` (verified by adjoint self-consistency in
`tests/test_recon_operators.py`: both apply
`fftshift(fftn(ifftshift(.)), norm='ortho')` forward and the mirror-image
adjoint, which -- since `fftshift`/`ifftshift` are permutation matrices,
`P^T = P^-1`, and ortho-normalized `fftn`/`ifftn` are mutually adjoint -- is
exactly the true adjoint for any grid size, odd or even, not a naively-
expected swapped-shift version). The reason for the custom subclass: mirtorch's
`Sense` returns a *dense* masked `(Nc,Nx,Ny,Nz)` k-space grid per frame, and
on this repo's real acquisition scale (240x240x45, 18 coils, 30 frames, R~9)
that OOMs a 49GB GPU on the very first gradient evaluation (measured: an
~11GB dense k-space tensor per intermediate, versus mslr-recon's own
memory budget which assumes the *gathered* `(K,Nc)` representation
`Asense_gpu` already uses, `K = Nx*Ny*Nz/R`). `SENSE` implements the
identical forward/adjoint math but gathers to the `K` sampled locations,
cutting every k-space-shaped tensor by the acceleration factor `R` -- this
was a real, measured fix, not a preemptive optimization (`build_sense` +
`utils.load_and_gather_ksp` are the two entry points; `.A[it].idx` on the
returned `mirtorch.linear.BlockDiagonal` exposes each frame's own flat
spatial sample indices for gathering a matching k-space target array).
Since 2026-10-19 the operator does not call `fftshift`/`ifftshift` at all
(they were half of every apply: 1.1 of 2.2 ms on the GPU, 61 of 134 ms on the
CPU, more than the FFT): shifting the input by `h = N // 2` is a phase
`exp(+2 pi i k h / N)` on the plain transform's output, and the output shift
picks index `(j - h) mod N`, so the forward gathers the plain `fftn` at
precomputed indices and multiplies by a precomputed phase (`SENSE._kidx`,
`_kphase`; exact for odd N, where the phase is not +-1; the adjoint uses the
conjugate phase and a process-wide shared zero buffer for the scatter,
`operators._zeroed_buffer`). `tests/test_recon_fast_paths.py` checks it against
the dense `fftshift` definition on even, odd and mixed sizes.

**Performance on the lab server (2026-10-19, user request: efficiency and peak
memory on CPU and GPU, then machine-specific).** The machine is shared (64
threads on an EPYC 9374F, 750 GB RAM, one RTX A6000 also used by others' Julia
and MATLAB jobs, load average ~30, 42 users), so CPU timings are noisy and
defaults stay at `torch.get_num_threads()` = 32 (FFT time is flat past 8
threads and worse at 64). Measured and kept: the SVD backends above (the SVD
was ~all of the mslr prox: 4.9 ms per 216 x 120 patch on the GPU, slower than
one CPU core's share); the shift-free `SENSE`; `forward` reuse in `_solve_mslr`
(cost and next gradient share A x, exact); a power iteration warm-started across
frames (its stopping rule leaves ~2e-4 relative uncertainty from any start, so
agreement with a cold start is checked to 5e-4; it finds a slightly higher,
closer-to-true norm, 1.3502 vs 1.3488 on real data); `iter_frames`; `vdot`
instead of elementwise temporaries in `cg`; `rss()` shifting only the image.
Real data, B0, mslr POGM, 124 frames, stride 3: 82.4 -> 62.5 s/iteration, 30.3
-> 10.1 GB, same costs, images equal to 1.2e-5. Measured and rejected:
`MKL_ENABLE_INSTRUCTIONS=AVX512` (no change, 117 GFLOP/s per core either way);
`gesvda` for the single whole-volume matrix (slower and heavier); the Gram-
matrix eigendecomposition for SVST (fast, but float32 loses singular values
below ~3e-4 of the largest, which is where beta sits on high-SNR data); 64 CPU
threads. Not done: pruning the (ky, kz) transform to the sampled lines, a
vectorized patch gather/scatter (~5% after the SVD fix), splitting SVD batches
between GPU and CPU.

Measured 2026-10-30 and left alone: a scratch-buffer `znew` in `pogm_restart` is bitwise
identical but does not lower the GPU peak (17.22 GB either way in a toy POGM with a cheap
prox), so that sum is not where the memory goes; the per-frame wavelet/TV loop is 3.6 ms
per frame against 4.8 ms for plain SENSE (43% of a no-B0 evaluation) but about 4% with
B0 at L = 16, so batching frames is not worth bitwise risk for production runs.

**`recon/utils.py`'s `read_frames_cropped` (behind `load_array`) reads chunked HDF5 datasets
chunk-by-chunk along the last axis, not via a single `d[()]` call.** Measured
on real `ArbEPI_epi_zf.h5` data (chunked one time-frame per chunk, ~373MB
each): a bare `d[()]` full-dataset read ran at ~7 MB/s (838M+ read syscalls
for 7.5GB -- an h5py/HDF5 chunk-cache pathology when the default cache
doesn't fit even one chunk), versus ~500 MB/s reading one same-sized chunk
slice at a time -- a two-orders-of-magnitude difference that made an 11GB
file's load alone take 15+ minutes before this fix (23s after).

**Validated against real `../mslr-recon` (Julia) output on real scanner
data** (2026-08-25, RTX A6000, `20260822ball_radial` and `20260822ball_laminar`
datasets -- the two `mask2epi` trajectory variants from the same acquisition,
see `../mslr-recon/experiments/20260822ball.jl`'s header -- both
`Nx,Ny,Nz,Nvc,Nt = 240,240,45,18,30`, `R~9`, all six run via
`recon/studies.py`, which re-derives every reconstruction
parameter from the Julia `.mat`'s own saved fields rather than
re-specifying them, so it always replicates exactly what the reference run
used):

| dataset | config | n_iters | dc_cost max rel diff | reg_cost max rel diff | X_recon rel L2 err | Pearson r | runtime (python vs julia) |
|---|---|---|---|---|---|---|---|
| radial | L (local only, `[15,15,15]`) | 55 | 5.9e-7 | 3.0e-6 | 1.6e-5 | 0.9999999998 | 309s vs 405s |
| radial | G (global only, whole volume) | 56 | 1.6e-6 | 8.1e-6 | 3.8e-5 | 0.9999999989 | 96s vs 134s |
| radial | G+L (both scales) | 101 | 1.6e-6 | 2.1e-4 | 2.1e-5 | 0.9999999997 | 597s vs 785s |
| laminar | L | 54 | 5.0e-7 | 2.7e-6 | 1.5e-5 | 0.9999999998 | 304s vs (not re-timed) |
| laminar | G | 55 | 1.6e-6 | 1.1e-5 | 3.3e-5 | 0.9999999993 | 95s vs (not re-timed) |
| laminar | G+L | 101 | 8.1e-7 | 1.2e-4 | 2.0e-5 | 0.9999999997 | 600s vs (not re-timed) |

All six configs converge to the *same* iteration count as the corresponding
Julia run (confirming `pogm_restart`'s gradient-restart and early-stopping
logic matches exactly, not just the final answer) and match to float32
summation-order noise -- the same class of ~1-ULP difference
`ge/`'s MATLAB validation documented against real MATLAB
output, just for a very different (iterative, GPU-batched-SVD-heavy)
numerical pipeline. `reg_cost[-1]`'s check gets a looser tolerance
(`rtol=5e-4` vs the default `1e-4`) specifically for the two-scale `G+L`
configs -- summing nuclear norms across scales, including a giant
whole-volume SVD, measurably accumulates more floating-point noise
(~1-2e-4) than any single-scale config (~1e-6 on both datasets), a real,
consistent pattern rather than a threshold picked to paper over one
failing run. Python also ran consistently faster than Julia on every
radial config (laminar wasn't independently re-timed, since it exercises
identical code paths to radial).

**Why Python is faster despite Julia's raw kernels being faster per call
(measured 2026-08-25, in-situ instrumentation of the real `scripts/
reconstruct.jl` on real data, not isolated microbenchmarks)**: two
overheads specific to `mslr-recon`'s Julia implementation, not a general
Julia-vs-Python effect --
1. **`GC.gc(true); CUDA.reclaim()`**, called once per iteration as the
   first line of `g_prox` (`mirt_mod.jl`'s docstring point 5: added to fit
   Julia's broadcast-allocates-a-new-array semantics under a 48GB VRAM
   budget), costs **0.86-1.85s per iteration** in steady state --
   comparable to or larger than the entire FFT forward+adjoint call
   (~0.67s) and several times the SVD cost for the `G` config (~0.28s).
   PyTorch's caching allocator needs no such call.
2. **Sequential, not batched, per-patch GPU SVD** for the `L`/`G+L`
   configs -- `recon.jl`'s own GPU dispatch path is deliberately serial
   ("sequential CUSOLVER calls, no `@threads`", since `CuArray`s can't use
   `@threads`): measured **5.2s for 4500 sequential 3375x30 SVDs** in situ,
   vs. `recon/regularizers.py`'s single batched `torch.linalg.svd` call over the
   same 4500 patches at **3.8s** -- cuSOLVER's batched routine amortizes
   per-call launch overhead that 4500 individual calls each pay.

Both were confirmed directly, not inferred: a scratch-instrumented copy of
`reconstruct.jl` (`@elapsed`-style timing wrapped around `dc_cost_grad`'s
`A' * (A * image_sum(X) - ksp)` and around `g_prox`'s `GC.gc`/`CUDA.reclaim`
and `patchSVST` sections) run for a few real iterations on the real
`20260822ball_radial` data reproduced the full per-iteration wall-clock
almost exactly by summing these pieces. Meanwhile isolated single-call
benchmarks confirm Fessler's expectation holds at the kernel level: Julia's
`Asense_gpu` forward/adjoint (0.298s / 0.361s) is genuinely faster than
`recon/operators.py`'s equivalent (0.480s / 0.549s) and the two configs'
whole-volume SVD costs are comparable (Julia 0.158s vs Python 0.170s for
the same `2592000x30` matrix) -- it's the two overheads above, not the
underlying linear algebra, that flip the net result. (Aside, found while
instrumenting: Julia's own bulk `h5read()` on `ArbEPI_epi_zf.h5` hits the
same HDF5 chunk-cache pathology `recon/utils.py`'s `read_frames_cropped` docs
above -- tiny-read-storm, not disk-speed-bound -- confirming that gotcha is
an HDF5-tooling issue in general, not Python/h5py-specific; irrelevant to
the runtime comparison above since `runtime_s` on both sides only measures
the solver loop, not data loading.)

Not yet ported from `../mslr-recon`: `src/activation.jl` (a standalone
GLM task-activation module, not wired into the main pipeline even in the
original) and `src/metrics.jl`/`scripts/report.jl` (tSNR maps and
convergence-plot reporting) -- both are QA/visualization, not required for
a working reconstruction path. `recon/utils.py`'s `save_result` writes
`ReconResult` to disk (`.h5` full-precision complex + solver trace,
`.nii.gz`+`.json` magnitude image + metadata, reusing
`preprocess/utils.py`'s `save_recon_nifti`) -- `recon/sense.py`'s
CLI is its production consumer.

### B0 off-resonance correction

Two-stage B0 correction on top of the plain `SENSE` encoding
operator, consuming the field map `b0_map` and per-sample `echo_times`
in `<seqname>_preprocessed.h5` (`preprocess/b0map.py`, `preprocess/preprocess.py`):

- **Static single-segment correction (formerly `demodulate_smaps`, removed in the
  2026-09-25 restructure; see git history)** -- static, single-
  segment correction: a per-voxel conjugate-phase phasor (evaluated at
  the nominal TE) pre-multiplied into `smaps` before the encoding operator
  is built, zero added per-iteration cost. Validated against a brute-force
  synthetic ground truth (the since-removed `tests/test_recon_b0_correction.py`): corrects
  the dominant geometric-shift component well in a small-phase-excursion
  regime (~98% forward-model error reduction), but only partially at this
  pipeline's *real* scale (B0 up to +-300-350 Hz over an ETL=60, ~72ms
  echo train -- tens of radians of phase drift, not a fraction of one):
  ~5% error reduction, since a single TE-centered phase term can't track
  how off-resonance phase keeps accruing differently across the echo
  train. That gap is why time-segmented correction exists as a second
  stage, not a redundant one.
- **`recon/operators.py`'s `SENSE_B0`** -- the fuller,
  time-segmented stage, via `mirtorch.linear.mri.mri_exp_approx` (the same
  min-max frequency-segmentation fit `mirtorch`'s own NUFFT-based
  `Gmri`/`GmriGram` use). `build_sense_b0(smaps, omega,
  b0_map, echo_times_yz, L, nbins)` solves the segmentation fit once
  against this pipeline's real per-frame-invariant ETL distinct echo
  times (not once per frame -- an earlier version did, which also OOM'd a
  real reconstruction by storing an independent per-frame copy of the
  shared `(L,*N)` `c_phasors` tensor). `estimate_spectral_norm` (power
  iteration) is required alongside it -- the B0-corrected operator's
  spectral norm has no closed form the way the plain SENSE operator's does.
  `SENSE_B0` subclasses `SENSE`,
  delegating to its `_apply`/`_apply_adjoint` for the per-segment
  FFT/gather and scatter/IFFT/coil-combine rather than duplicating that
  math a second time.

**Optional T2*/T1 amplitude-decay correction, layered on top of the
time-segmented stage.** `SENSE_B0_R2star` (its `segment_phasors` holds the
physics; built by `build_sense_b0_r2star(..., r2star_map, t_ref_s)`) generalize the real off-resonance field Δf(r) to a
complex field ψ(r) = i*2*pi*Δf(r) - R2*(r), reusing the same
`mri_exp_approx`-fit segment weights/placement (still solved from Δf(r)
alone -- valid as long as R2*'s own decay-time product stays much smaller
than Δf's bandwidth-time product, checked and printed at construction
time) so one L-segment machinery corrects magnitude decay alongside
phase. `build_sense_b0` is the phase-only operator; an all-zero R2* map reproduces it. R2* itself comes from
`preprocess/r2star.py`'s log-linear fit over the same dual-echo deGRE
data used for Δf(r) (a placeholder -- see `preprocess/CLAUDE.md`);
`recon/sense.py --R2star` reads it and the nominal-TE reference time
(`r2star_map`, attr `t_ref_s`) from `<seqname>_preprocessed.h5`, and saves
under a separate `sense_<reg>_b0r2star/` output directory so an
`--R2star` run never collides with a plain B0-only run.

**Sign convention diverges deliberately from the (unmerged, exploratory)
`worktree-lowres-calib-recon` branch's `recon/lowres_calib_recon_b0complex.py` (its path on that branch)
-- do not "fix" one to match the other.** That branch script is
adjoint-only (a fast, non-iterative reconstruction of just the
calibration region -- it never calls `.apply()`) and deliberately flips
the sign (its `psi_recon = i*2*pi*Δf(r) + R2*(r)`) because
`SENSE_B0._apply_adjoint` always conjugates `c_phasors`, and
conjugating a *real* quantity is a no-op -- without the flip, the
adjoint alone would re-apply the same decay attenuation instead of
undoing it (confirmed empirically there: the physical sign made tSNR get
monotonically *worse* through uncorrected -> phase-only -> complex-field).
`build_sense_b0_r2star` here is bidirectional, though --
`recon/sense.py`'s `run_sense` calls both `.apply()` and
`.adjoint()` through POGM, and `estimate_spectral_norm`'s power iteration
needs both too -- so it uses the PHYSICAL forward exponent
`psi = i*2*pi*Δf(r) - R2*(r)` (decaying, not growing, as t increases) and
leaves `_apply_adjoint`'s existing `.conj()` untouched: that conjugate
already *is* the true mathematical adjoint of a per-voxel diagonal
scaling for any complex `c_phasors`, decaying or not, so no compensating
sign trick is needed or correct here. Porting the branch's flipped sign
into this operator would make `.apply()` model signal *growth*
(unbounded as t grows) instead of decay -- wrong physically, and it would
inflate the power-iteration spectral-norm estimate and collapse POGM's
step size.
`tests/test_recon_operators.py`'s
`test_r2star_generalization_adjoint_is_self_consistent` locks this in via
an adjoint dot-product check (`<Ax,y> == <x,A^H y>`), which the branch's
sign convention fails and this one passes;
`test_r2star_zero_map_matches_phase_only_operator` locks in that an all-zero
R2* map reproduces the phase-only `SENSE_B0`; and
`test_r2star_forward_model_decays_away_from_reference_time` checks
`c_phasors`' magnitude directly (not via a forward FFT+gather energy
comparison -- a first attempt at that confounded a spatially-varying Δf
phase's k-space energy redistribution with the R2* attenuation itself).

**Sign convention and `mri_exp_approx`'s Hz/ms calling convention.**
Both stages share one convention, derived from Sutton, Noll, Fessler
("Fast, iterative image reconstruction for MRI in the presence of field
inhomogeneities," IEEE TMI 2003) and cross-checked against
`mirtorch.linear.mri.Gmri`'s own demo notebook, not just re-derived: the
forward operator needs `exp(+i 2*pi*b0_map(r)*t)` multiplied into the
image before the spatial-encoding FFT -- see `recon/operators.py`'s
module docstring for the full sign derivation. `mri_exp_approx(b0, bins,
lseg, t)` (read directly from mirtorch 0.3.1's own source, the pinned
dependency) expects `b0` in **Hz** and `t` in **milliseconds** (it divides
by 1000 internally, twice), and returns `tl` already in **seconds** -- so
`operators.py` passing `echo_times_s * 1000` against an unscaled-Hz
field map is correct, not a units bug, and `-b0_map` (not `+`) is what
composes correctly with `mri_exp_approx`'s own internal sign to reproduce
the physically-correct convention above (matching `Gmri`'s own
`zmap=-b0` call, which exists for the same reason).

**`L` (segment count): swept, not guessed.** The mirtorch-matching default
`L=6` was never validated against this pipeline's real bandwidth-time
product (`BT = Δf_range * T_readout ≈ 370 Hz * 0.072 s ≈ 27`) -- the one
test that seemed to validate a small `L` (`test_more_segments_reduces_
error_in_the_realistic_regime`'s "L=16 is ~exact" result) turned out to be
an artifact of its own synthetic grid having only 12 distinct echo times,
not evidence about the real `ETL=60` scale. `recon/studies.py`
reproduces the ground-truth construction at the real scale (`Ny=ETL=60`,
real field-map range/echo spacing) and sweeps `L` directly: there's a
sharp, Nyquist-like phase transition around `L≈27-32` (matching the
computed `BT`), not a gradual improvement curve -- `L=6` gives only ~35%
error reduction (barely better than no correction at all), while `L≈31-32`
is needed to get relative forward-model error under 1%. **Chose `L=32`**
as the production value (the smallest swept `L` clearing that 1% bar) --
`operators.py`'s `build_sense_b0`/`build_sense_b0_r2star` and
`sense.py`'s `run_sense`/`--L` all default to `L=32`
directly now, not overridden at each call site.

**`nbins`: the histogram width `mri_exp_approx` fits its segmentation
against, and a real signal-loss-plus-incoherent-noise bug in its own
right, independent of `L`.** `mri_exp_approx` builds its fit from an
*equal-width*, plain voxel-count histogram (mirtorch 0.3.1's
`_uniform_histogram` -- no magnitude weighting, unlike MIRT's original,
whose weight-vector argument mirtorch's port dropped) of `b0_map`'s
*entire* range, background included and unmasked. At this pipeline's real
scale (~half the volume near-zero background, in-object range wide and
asymmetric -- roughly -300 to +70 Hz, not symmetric around 0), mirtorch's
own `Gmri` default `nbins=20` puts nearly all the histogram's mass into
1-3 bins near zero, making the `(nbins, L)` least-squares fit severely
ill-conditioned everywhere else: measured per-sample `b_weights` row sums
(`operators.py`'s `_check_b_weight_row_sums` -- each row should sum to
~1.0 when well-conditioned) ranged `[0.12, 2.89]` at `nbins=20` vs.
`[0.9985, 1.0022]` at `nbins=100` on the same real data. `nbins=128`
(comfortably past that threshold) is the production default (and the map
is first clipped to its 0.1-99.9 percentile range, `clip_b0_outliers`, since
the histogram spans the whole range: review item 259); raise it
further before lowering it.

**Cost of that choice, measured not extrapolated**
(`recon/studies.py`, synthetic tensors at this repo's real scale
-- 240x240x45, 18 coils, 30 frames, `K≈288,000` samples/frame, on a free
RTX A6000): one forward+adjoint pass costs `L=6`: 5.78s, `L=32`: 30.63s,
`L=60` (`=ETL`, the accuracy ceiling): 57.40s -- essentially linear in `L`
(the encoding operator loops over segments rather than batching them, by
design, to keep peak memory at the single-segment footprint regardless of
`L`; memory is not the bottleneck at any of these `L`, topping out around
12.65GB at `L=60` on a 48GB GPU). Extrapolated to a full 101-iteration G+L
reconstruction using this repo's own measured non-encoding overhead
(~4.9s/iter): `L=6` ≈ 18 min, `L=32` ≈ 60 min, `L=60` ≈ 105 min --
`L=60` costs ~1.75x `L=32` for no measurable accuracy gain past the
`L≈32` threshold, so `L=32` is both the accuracy floor and the practical
sweet spot, not a compromise between two competing costs.

**Real reconstruction run**: the (since removed) `recon/run_recon.py mslr-ref` (`--L 32`; today
`recon/sense.py --reg mslr --B0 --patch full --patch ...`) reproduced
the existing G+L (multi-scale) config already validated against
`../mslr-recon` for the uncorrected case, saving to
`<datdir>/recon/mslr_b0/G+L_L<L>/<name>_recon.*` (one directory per `L`,
since `L` was under active investigation). `sigma1A` is measured fresh via
power iteration for the B0-corrected operator, not reused from the
uncorrected reference -- its spectral norm has no guaranteed relationship
to the uncorrected operator's.

**Field-map noise, not `L`, was the actual remaining artifact.** After
landing on `L=32`, the B0-corrected reconstruction still showed a
persistent salt-and-pepper speckle texture, distinguishable from this
phantom's *real* air-bubble signal voids (confirmed by
the deGRE QA figures, now `preprocess/utils.py`'s
`plot_gre_b0_diagnostics`, which show the dual-echo deGRE images next to
the field map --
the raw GRE images themselves are clean). Diagnosing this led to
`preprocess/julia/b0map.jl`'s `precon` fix below -- see that module's
docstring for the full mechanism (`:ichol`'s preconditioner shares the
same `CC` operator as the `l2b` regularization term, which numerically
cancels `l2b`'s effect on the NCG descent direction once `CC` dominates;
switching to `:diag` fixes it directly and is independently corroborated
by MRIFieldmaps.jl's own example docs). Re-running the L=32 reconstruction
with the `:diag`-preconditioned field map confirmed the fix at the image
level, not just the field-map level: image-domain roughness
(`mean|Laplacian(magnitude)|` over the object mask) excess *above* the
uncorrected baseline dropped from +61.1 (`:ichol`) to +19.5 (`:diag`) --
roughly a 3x reduction in B0-correction-induced speckle, while the
legitimate boundary-sharpening effect of B0 correction is preserved (both
still differ from the uncorrected baseline by a similar relative L2
amount, ~13-16%, since correcting real geometric distortion is supposed to
change the image).

**Sensitivity maps as b0map.jl's coil combine** (instead of MRIFieldmaps'
phase-contrast fallback): a real methodological improvement made available
at the same time, but *not* the fix for the above. Measured to make no difference to field-map roughness on this
phantom (whole-mask and by radial zone, including the low-SNR object
center this change specifically targets) once `precon=:diag` is already in
place, so it's infrastructure for future/noisier datasets, not something
this dataset's own results depend on.

**`grid_resize.py`'s voxel convention (centered-FFT since item 263: voxel
N // 2 is isocenter on both grids; earlier the edge-aligned `grid_mode=True`
alignment fix, review item 12; since item 258 an exact per-axis coordinate
map rather than a whole-voxel crop plus `zoom`) is directly load-bearing
here.**
`SENSE_B0.c_phasors` (and the removed static-stage phasor) are both
per-voxel functions of `b0_map`, which reaches the encoding operator
already resized onto the EPI grid by that same code path -- a
pixel-center-vs-edge alignment error there would silently mis-register
the field map against `smaps`/the image grid the operator actually
applies to, not just against the deGRE-grid diagnostics `grid_resize.py`'s
own docstring measures. Any future change to that resize convention needs
re-checking against a real B0-corrected reconstruction, not just the
grid-alignment unit test.
