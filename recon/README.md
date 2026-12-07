# recon/ — image reconstruction

Turns the zero-filled k-space written by `preprocess/` into images. There
are two kinds of reconstruction:

- **RSS** (`rss.py`): zero-filled inverse FFT per coil, then root-sum-of-squares
  over coils. Fast, no sensitivity maps, aliasing left in. A first look.
- **Iterative SENSE** (`sense.py`): solves

  $$\hat x = \arg\min_x \; \tfrac12 \|A x - y\|_2^2 + g(x)$$

  where $y$ is the acquired k-space, $A$ is the **encoding operator**
  (`operators.py`) and $g$ is a **regularizer** (`regularizers.py`). The
  regularizer determines which **solver** (`solvers.py`) is used.

**Start with a notebook:** [`demo.ipynb`](demo.ipynb) runs every reconstruction type on a real
dataset; [`demo_custom.ipynb`](demo_custom.ipynb) runs on a small synthetic one, on a CPU, and shows
how to bring your own k-space, use the Python API and plug in your own regularizer.

## Layout

| File | What it holds |
|---|---|
| `operators.py` | The encoding operators `SENSE`, `SENSE_B0`, `SENSE_B0_R2star` and their builders |
| `regularizers.py` | `MultiScaleLowRank`, `WaveletTV`, `SpatioTemporalWaveletTV` and `TemporalHighPass` (plus the pieces they're built from) |
| `solvers.py` | `pogm_restart` (POGM/FPGM/PGM), `pdhg` (primal-dual), `cg` |
| `sense.py` | `run_sense()` and the `python -m recon.sense` command line |
| `xslabs.py` | `--x-slabs`: solve overlapping slabs along x in separate processes and join them |
| `rss.py` | `run_rss()` and the `python -m recon.rss` command line |
| `utils.py` | File I/O, spectral-norm estimation and the tSNR report |
| `studies.py` | One-off studies behind the defaults (segment-count sweep, benchmark, comparison with the Julia code); nothing else uses them |
| `demo.ipynb` | Worked examples on a real scan |
| `demo_custom.ipynb` | Your own data and your own regularizer, on a synthetic dataset |

Tests mirror this: `tests/test_recon_<module>.py`.

## Setup

Everything in `recon/` runs in its own venv, `.venv-recon`, installed from the
same `uv.lock` as the main environment:

```bash
UV_PROJECT_ENVIRONMENT=.venv-recon uv sync --extra recon --extra test
```

It is kept separate from `.venv` because `uv sync` is exact: it removes any
package the requested extras don't list, so the `uv sync --extra test` used
for sequence work would uninstall torch from a shared environment. For the
same reason, anything installed into `.venv-recon` by hand (`uv pip install`)
is removed by the next sync. torch comes from the lockfile's PyPI wheel; if
that build doesn't fit your GPU, pin a different one in `pyproject.toml`
(a `[[tool.uv.index]]` for the PyTorch CUDA index plus a `[tool.uv.sources]`
entry for `torch`) and re-lock, rather than installing it by hand.

Notebooks use the plain `python3` kernel, and `ipykernel` is in
the `recon` extra (as is `nbclient`, for executing notebooks from a script), so an editor can use `.venv-recon/bin/python` as the kernel
directly. To run Jupyter itself, layer it on with `--with` rather than
installing it into the env (the next sync would remove it):

```bash
export UV_PROJECT_ENVIRONMENT=.venv-recon
uv run --extra recon --with jupyter jupyter lab recon/demo.ipynb
# or headless, e.g. to refresh the saved outputs
uv run --extra recon --with nbconvert jupyter nbconvert --to notebook --execute --inplace recon/demo.ipynb
```

Run everything from the repository root. Everything also runs on CPU, just much more slowly; the
device defaults to `cuda` when a GPU is available and `cpu` otherwise
(`--device` overrides it).

## Inputs

One file, `<datdir>/recon/<seq>_preprocessed.h5`, normally written by `preprocess/`:

| Dataset | Shape | Needed for |
|---|---|---|
| `ksp_epi_zf` | (Nx, Ny, Nz, Ncoils, Nframes) complex64; zero-filled k-space, kx fully sampled | everything |
| `omegas` | (Ny, Nz, Nframes) bool; the (ky, kz) sampling mask. Every frame has the same number of samples | everything |
| `smaps` | (Nx, Ny, Nz, Ncoils) complex64; sensitivity maps, in the coil space of the k-space. Renormalized to unit RSS on load | SENSE |
| `echo_times` | (Ny, Nz, Nframes), **s** since excitation of each sample | `--B0` |
| `b0_map` | (Nx, Ny, Nz), Hz | `--B0` |
| `r2star_map` | (Nx, Ny, Nz), 1/s | `--R2star` |

| Attribute | | Needed for |
|---|---|---|
| `fov` | (3,), **m** along x, y, z; only sets the voxel size of the output | the command line |
| `noise_var` | thermal-noise variance of a k-space sample | optional: scaling ([below](#scaling-so-that-λ-means-what-the-paper-says)) |
| `volume_tr` | s | `--hp-weight` (or `--volume-tr`; files from before 2026-12 don't have it) |
| `t_ref_s` | the nominal TE, s | `--R2star` |

It also holds `ksp_calib` (the fully sampled central calibration region), the
whitening/compression matrices and deGRE-grid QA volumes; see
[preprocess/README.md](../preprocess/README.md#outputs).

### Your own data

Nothing else is needed, so k-space from any source can be reconstructed by writing
that file. Conventions: x is the readout (fully sampled); arrays are in (x, y, z)
order with DC and the image center at index `N // 2` on every axis, for a centered,
orthonormal FFT, `fftshift(fftn(ifftshift(image), norm="ortho"))`; values at
unsampled locations are ignored. Chunk `ksp_epi_zf` by frame (it is read that way).
Whiten the coils and give `noise_var` if you use `--reg mslr`, whose weights assume
it. [`demo_custom.ipynb`](demo_custom.ipynb) writes such a file from a phantom.

## Quick start

```bash
export UV_PROJECT_ENVIRONMENT=.venv-recon
PY="uv run --extra recon python"
DAT=/path/to/session
SEQ=run1

# Root-sum-of-squares
$PY -m recon.rss $DAT $SEQ

# Iterative SENSE with no regularizer (conjugate gradient), B0-corrected
$PY -m recon.sense $DAT $SEQ --reg none --B0

# Locally low rank (6x6x6 patches, cycle spinning), B0 + R2* corrected
$PY -m recon.sense $DAT $SEQ --reg mslr --B0 --R2star --patch 6 6 6

# Global + local low rank (two scales)
$PY -m recon.sense $DAT $SEQ --reg mslr --B0 \
    --patch full --patch 15 15 15

# L1-wavelet + TV on the first 10 frames
$PY -m recon.sense $DAT $SEQ --reg wavelet-tv --B0 --frames 0-9

# Temporal stability (tSNR, drift, fluctuation) of any saved reconstruction
$PY -m recon.utils tsnr $DAT/recon/rss/${SEQ}_recon.nii.gz --tr <volume TR>
```

By default the warm-up frames are skipped: preprocessing records their count
(`n_frames_discard`, the approach to steady state) and keeps them in the k-space, and
`recon.sense` starts at the first frame after them (`--include-warmup` keeps them; the
first frame reconstructed is saved as `first_frame`). Use `--frames` (absolute indices,
e.g. `0-9` or `0,5,7`) and `--niter` to try settings quickly
before a full run. `--b0map <file.h5>` swaps in a different `b0_map` (and implies
`--B0`); its output goes to the same `sense_<reg>_b0/` directory, so it replaces a
run with the preprocessed map unless you move that first (or use `--tag`).

### Options of `recon.sense`

| Option | Default | |
|---|---|---|
| `--reg` | required | `none`, `mslr` or `wavelet-tv` |
| `--B0`, `--b0map FILE`, `--R2star` | off | the [encoding operator](#encoding-operators-operatorspy) |
| `--L`, `--nbins` | 32, 128 | B0 time segments, histogram bins |
| `--sigma1A` | measured | spectral norm of A. For the B0 operators the power iteration can take longer than the reconstruction, so pass the printed value to later runs with the same maps |
| `--niter` | none 150, mslr 200, wavelet-tv 100 | iterations |
| `--frames` | all | e.g. `0-9` or `0,5,7` |
| `--tag` | | suffix of the output directory, to keep runs apart |
| `--device` | cuda if available, then cpu | see [Running out of memory](#running-out-of-memory) |
| **`--reg mslr`**: `--patch`, `--stride` | `6 6 6`, the patch size | repeat for more scales; `--patch full` is the whole volume |
| `--lambda-global` | R | scales the weights |
| `--mom`, `--conv-tol` | pogm, then fpgm, then pgm; 1e-5 | solver and early stopping (0 = off); see [Running out of memory](#running-out-of-memory) |
| `--no-cycle-spin`, `--cycle-spin-seed` | on, 0 | [cycle spinning](#multi-scale-low-rank-multiscalelowrank) |
| `--init`, `--dc-chunk` | | continue a run; save GPU memory |
| `--noise-floor F ...` | measured | one noise floor per scale (λ = 2 × floor) instead of the Monte Carlo estimate |
| **`none`, `mslr`**: `--x-slabs N`, `--x-margin M`, `--keep-x-slabs` | off; two patch widths (`none`: 0); off | [solve in x-slabs](#x-slabs-when-the-series-does-not-fit) |
| **`--reg wavelet-tv`**: `--lamb-l1`, `--lamb-tv` | 0.005, 0.005 | weights |
| `--wave`, `--levels` | `db4`, 3 | wavelet |
| `--lamb-ttv`, `--joint`, `--trace-every` | 0, off, 5 | temporal TV; solve all frames together; cost trace |
| **any**: `--hp-weight`, `--hp-cutoff`, `--volume-tr` | 0, 0.15 Hz, from the file | [temporal high-pass](#temporal-regularization) |

### From Python

`sense.main(datdir, seq, reg, ...)` is the command line as a function (saves, returns the
output path without extension). `run_sense(fn_ksp=..., fn_smaps=..., reg=..., ...)` returns the
result in memory. Its arguments are the options with underscores, except: `fn_b0map=` (the file) for
`--B0`, `r2star_map=` and `t_ref_s=` for `--R2star`, `frames=` (a list), `niters`, `L_b0`,
`nbins_b0`, `patch_sizes`/`strides` (lists of 3-tuples; the volume's shape for `full`),
`cycle_spin_seed=None` for `--no-cycle-spin`, `fn_init`, `hp_cutoff_hz`, `volume_tr_s`. The
defaults are the command line's.
The pieces (operator, solver) are shown in `demo_custom.ipynb`.

### Running out of memory

With neither `--device` nor `--mom` given (`device=None`, `mom=None` in Python), a
reconstruction runs on the GPU when there is one, and if it runs out of memory, retries:
for `--reg mslr` with FPGM, then PGM (each keeps less solver state), and then the same
sequence on the CPU, which has far more memory but is much slower. A measured spectral
norm is reused, so a retry does not repeat the power iteration. Giving `--device` or
`--mom` keeps it to that device or that solver.

### GPU memory

In units of one complex image series, `8 · Nx · Ny · Nz · Nframes` bytes: `--reg none` a few;
`mslr` about 10 per scale with `--mom pgm` (more with `fpgm`, and `pogm`), plus three k-space-sized arrays of
Ncoils/R each (none of them with `--dc-chunk`); joint `wavelet-tv` about 35. Per-frame `wavelet-tv`
needs little. If it does not fit: fewer `--frames` at a time, `--dc-chunk`, `--mom pgm`, or
`--x-slabs` (below), which divides all of it by about the number of slabs.

### X-slabs, when the series does not fit

`--x-slabs N` (`--reg none` or `mslr`) splits the volume into N slabs along x, solves each in
its own process and joins them into the usual `<seq>_recon.h5` (`recon/xslabs.py`).

**Why x.** The readout kx is fully sampled in every 3D-EPI frame; only (ky, kz) are
undersampled, with the same pattern at every kx. After an inverse FFT along kx every factor of
the encoding operator acts on one x position at a time (coil maps and B0/R2* per voxel, FFT and
mask over y and z), so the data term is a sum over x and a slab is exactly that part of the full
problem: `A^H y` of a slab equals the full volume's on that range to 1e-7 (1e-3 with B0, where
each slab fits its own time segmentation), and an unregularized (CG) solve in slabs equals the
whole-volume solve to 3e-7. y and z are undersampled, so they cannot be split. This is the
separation Lustig, Donoho & Pauly used for 3D Cartesian compressed sensing ("Sparse MRI",
*MRM* 2007, [doi:10.1002/mrm.21391](https://doi.org/10.1002/mrm.21391)), there with a per-plane
penalty, so exactly; 3D patches need the margins below.

**What is not exact: patches that cross a cut.** A low-rank patch spans several x positions, so
each slab is solved with `--x-margin` extra voxels on each side, dropped at the join. Every slab
gets the full volume's spectral norm and noise floors (one λ and step size, measured once), and
starts on a multiple of the patch width, so its patch grid is the full volume's, shift for shift.
Difference from the whole-volume solve at the worst x position (synthetic data, 4³ patches,
cycle spinning, PGM 60 iterations):

| margin | 0 | 1 patch | 2 patches (default) | 3 patches |
|---|---|---|---|---|
| worst x | 5–11 % (at the cut) | 0.2–1.4 % | 0.01–0.08 % | 1e-6 |

On real data (20261117vis, 40 frames, B0, 10³ patches, cycle spinning, PGM 60 iterations, two
slabs cut at x = 108), with the default margin of 20 voxels the difference from the whole-volume
solve in the object is 3.2e-5 overall and 5.9e-5 at the cut, against about 3e-5 far from it. Per
voxel it is below 2.5e-4 for 99.9 % of the object and at most 1.8e-3. With no margin on the left
slab (the right one kept 8 voxels, from the patch alignment) it reaches 1.9 % at x = 107, and
14 % in single voxels.

Not allowed: a `full` patch (it couples every x), `wavelet-tv` (its coarse wavelets span tens of
voxels and wrap), `--b0map` and `--init` (not cut into slabs). Memory per slab scales with its
width (kept + 2 × margin); on 20261117vis (216 × 216 × 48, 320 frames, 10³ patches, B0) a
128-wide slab needed about 42 GB of an A6000 with `--mom pgm --dc-chunk 8`.

Each slab runs in a fresh process: solved one after the other in one process, the second slab
ran out of GPU memory twice, with 22 GB held by PyTorch's cache from the first.
(`main()` now empties that cache when it returns.) The work directory, `<output>_xslabs/`, holds
the slab inputs and solutions; a rerun skips what is done with the same settings, and it is
removed after the join unless `--keep-x-slabs`. The joined `.h5` keeps each slab's cost traces
(`trace/xs<i>_*`); its `dc_costs` are summed over the slabs, and it has no `prox_shifts`, so it
cannot be unshrunk later with `--init`.

```bash
python -m recon.sense $DAT $SEQ --reg mslr --B0 --patch 10 10 10 --x-slabs 2 \
    --mom pgm --dc-chunk 8 --conv-tol 0 --niter 100
```

## Outputs

| Command | Output |
|---|---|
| `recon.rss` | `<datdir>/recon/rss/<seq>_recon.{h5,nii.gz,json}` (the `.h5` holds only `X_recon`, real) |
| `recon.sense` | `<datdir>/recon/sense_<reg>[_b0\|_b0r2star]/<seq>_recon[_frames…].{h5,nii.gz,json}` |

- `.nii.gz` — magnitude image (Nx, Ny, Nz, Nframes), for viewing in FSLeyes,
  ITK-SNAP, etc.
- `.json` — every setting used (regularizer, λ, patch sizes, L, …), the volume TR
  (`volume_tr`, which `analyze/` reads), the
  acceleration factor R, $\sigma_1(A)$, runtime and final costs. `L_b0` is the number of
  B0 time segments (`--L`); `L` is the Lipschitz constant of the low-rank solver.
- `.h5` — the complex image `X_recon` (Nx, Ny, Nz, Nframes), the per-scale components `X`
  (Nx, Ny, Nz, Nframes, Nscales; one scale unless `--reg mslr`), and the per-iteration traces
  `dc_costs` (for CG: relative residuals), `reg_costs`, `restarts`,
  `rel_changes` (POGM), and under `trace/` the diagnostics of the other
  solvers: PDHG (`--reg wavelet-tv`) `iter`, `dc_cost`, `reg_cost` every
  `--trace-every` iterations (default 5; each evaluation costs one forward
  operator and one regularizer pass, about 6% of a run at 5) and `rel_change`
  (primal change per iteration), with a leading frame axis for the per-frame
  solver; CG `rel_residual`. The `.json` records `n_iters` (iterations run) and,
  where there is a stopping rule (POGM, CG), `converged`. The sampling mask is not
  repeated here (`omegas` in the preprocessed file; files from before 2026-12 also
  hold it, as `omega`, broadcast over kx). PDHG always runs its
  `--niter` iterations, so read its trace for convergence: the primal objective
  is not monotone in a primal-dual method, only its trend is meaningful.
- `--reg mslr` (unshrunk by default, see "Unshrinking" below): `X_recon` and `X`
  are the unshrunk solution; `X_recon_shrunk` (and `X_shrunk`, with more than one
  scale) the solver's own. `--init` continues from the shrunk one. `analyze` and
  `postprocess` read the shrunk image with `--image X_recon_shrunk` or a
  `<file>.h5::X_recon_shrunk` path.

Image intensities are **not quantitative**: the data and operator scalings
described below are not undone.

## The optimization problem

Every iterative method here solves one problem,

$$
\hat{x} \;=\; \arg\min_{x}\; \underbrace{\tfrac12\,\|A x - y\|_2^2}_{f(x)\ \text{data fidelity}} \;+\; \underbrace{g(x)}_{\text{regularizer}},
$$

where $x \in \mathbb{C}^{N_x \times N_y \times N_z \times N_t}$ is the image time
series, $y$ the acquired multi-coil k-space at the sampled locations, and $A$
the encoding operator. The three pieces are chosen independently: the
operator $A$ ([below](#encoding-operators-operatorspy)), the regularizer
$g$ (`--reg`), and the temporal terms that may be added to $g$.

### Data fidelity and the encoding operator

Frame $t$ is acquired at its own sampling set $\Omega_t$ (a new mask every
frame), so $A$ is block diagonal, $A = \operatorname{blkdiag}(A_1, \dots, A_{N_t})$,
and $f(x) = \tfrac12 \sum_t \|A_t x_t - y_t\|_2^2$. For the plain SENSE
operator, coil $c$ at k-space location $k \in \Omega_t$ is

$$
(A_t x_t)[k, c] \;=\; \sum_{r} s_c(r)\, x_t(r)\, e^{-i 2\pi\, k \cdot r},
$$

with $s_c$ the coil sensitivity maps. With the field map $\Delta f(r)$ and
R2\* map $R_2^*(r)$, sample $k$ is acquired at time $\tau_k$ (its echo time
from `schedules`) and carries

$$
(A_t x_t)[k, c] \;=\; \sum_{r} s_c(r)\, x_t(r)\,
e^{\psi(r)\,(\tau_k - t_{\mathrm{ref}})}\, e^{-i 2\pi\, k \cdot r},
\qquad
\psi(r) = i\,2\pi\,\Delta f(r) - R_2^*(r),
$$

(phase only when $R_2^* \equiv 0$). Evaluating the exponential per sample is
as expensive as a non-uniform FFT, so it is approximated by **time
segmentation**: $e^{\psi(r)(\tau - t_{\mathrm{ref}})} \approx \sum_{l=1}^{L}
b_l(\tau)\, e^{\psi(r)(t_l - t_{\mathrm{ref}})}$, which turns $A_t$ into $L$
ordinary SENSE transforms of phased images, combined per sample with weights
$b_l$ (see [Encoding operators](#encoding-operators-operatorspy)).

### The regularizers $g$

| `--reg` | Cost $g$ | Solver |
|---|---|---|
| `none` | $0$ | CG |
| `mslr` | $\displaystyle\sum_{k=1}^{K} \lambda_k \sum_{b} \big\|P_b(X_k)\big\|_*$, with $x = \sum_k X_k$ | POGM / FPGM / PGM |
| `wavelet-tv` | $\displaystyle\sum_{t} \big(\lambda_{\ell_1}\|W x_t\|_1 + \lambda_{TV}\|D x_t\|_1\big)$ | PDHG |

**No regularizer.** $\hat{x} = \arg\min_x \tfrac12\|Ax-y\|^2$, the
least-squares (CG-SENSE) solution, found from the normal equations
$A^H A\, x = A^H y$.

**Multi-scale low rank** (Ong & Lustig). The unknown becomes $K$ components
$X_1, \dots, X_K$, one per patch size, that sum to the image, so the problem is

$$
\min_{X_1,\dots,X_K}\;
\tfrac12\Big\|A\Big(\sum_{k} X_k\Big) - y\Big\|_2^2
\;+\; \sum_{k=1}^{K} \lambda_k \sum_{b \in \mathcal{B}_k} \big\|P_b(X_k)\big\|_* .
$$

$P_b$ extracts patch $b$ of scale $k$ as a (voxels in patch) $\times$ $N_t$
matrix, and $\|\cdot\|_*$ is its nuclear norm (the sum of singular values).
One small patch gives a locally low-rank prior; a whole-volume patch a
globally low-rank one. The weights, with $p_k$ voxels per patch and $N_{\mathrm{vox}}$
voxels per frame, are

$$
\lambda_k = \lambda_{\mathrm{global}}
\Big(\sqrt{p_k} + \sqrt{N_t} + \sqrt{\log\!\big(N_{\mathrm{vox}} N_t / \max(p_k, N_t)\big)}\Big),
$$

the expected spectral norm of a $p_k \times N_t$ matrix of unit-variance
Gaussian noise ([scaling below](#scaling-so-that-λ-means-what-the-paper-says)).

**Wavelet + total variation.** Each frame is regularized with an $\ell_1$
penalty on orthogonal 3D wavelet coefficients $W x_t$ and an anisotropic total
variation $\|Dx_t\|_1 = \sum_{d \in \{x,y,z\}} \|D_d x_t\|_1$, with $D_d$
the periodic finite difference along axis $d$:

$$
\min_{x}\;\tfrac12\|Ax-y\|_2^2
+ \sum_t \Big(\lambda_{\ell_1}\|W x_t\|_1 + \lambda_{TV}\|D x_t\|_1\Big).
$$

### Temporal terms (optional, any `--reg`)

These couple the frames, so the problem is solved for all of them at once.

$$
g(x) \;\leftarrow\; g(x)
\;+\; \underbrace{\tfrac{\mu}{2}\,\|P x\|_2^2}_{\texttt{--hp-weight}}
\;+\; \underbrace{\lambda_{TT}\,\|D_t x\|_1}_{\texttt{--lamb-ttv}\ (\text{wavelet-tv})}
$$

- **Temporal high-pass**: $P$ is the orthogonal projector onto temporal
  frequencies above the cutoff (`--hp-cutoff`, 0.15 Hz) in the DCT-II basis,
  $P = C^{T}\operatorname{diag}(\mathbb{1}[f_j > f_c])\,C$ with $f_j = j / (2 N_t\,\mathrm{TR})$.
  The penalty is exactly zero for content at or below the cutoff, so it cannot
  bias a BOLD-band signal.
- **Temporal TV**: $D_t$ is the non-periodic difference along time,
  $(D_t x)_t = x_{t+1} - x_t$, summed over voxels.

### Scaling

The weights $\lambda_k$ assume unit-variance noise and a unit-norm operator, so
before solving, `run_sense` replaces

$$
y \leftarrow y / \sigma_n,
\qquad
A \leftarrow A / \sigma_1(A),
$$

with $\sigma_n^2$ the measured noise variance (`noise_var`) and
$\sigma_1(A)$ the spectral norm from power iteration. Both are applied for
`mslr`; the wavelet-TV solve normalizes $A$ the same way and each frame's data by
its 99th-percentile magnitude. Neither is undone on the output (this is not
quantitative imaging).

### Solvers

- **Proximal gradient (POGM / FPGM / PGM)** for `mslr`:
  $x^{+} = \operatorname{prox}_{g/L}\!\big(x - \tfrac1L \nabla f(x)\big)$ with
  momentum (and gradient restart), $L = K(\sigma_1(A)^2 + \mu)$ for $K$ scales. The prox of the
  nuclear norm is singular-value soft-thresholding,
  $\operatorname{prox}_{\beta\|\cdot\|_*}(M) = U \max(\Sigma - \beta, 0) V^H$.
- **Primal-dual (PDHG / Condat-Vu)** for `wavelet-tv`: the problem is written
  $\min_x f(x) + h(Gx)$ with $G = [W;\, D;\, P]$, since the sum of a wavelet
  $\ell_1$ and a TV term has no closed-form prox, but each block does
  (soft-thresholding; a closed-form shrinkage for the quadratic $P$ block).
  Temporal TV is the proximable term, a 1D TV denoising per voxel.
- **CG** for `none`, on $A^H A x = A^H y$ (with $+\mu P$ added when
  `--hp-weight` is set).

`sense.py` shows a `tqdm` progress bar for all three (stderr; POGM and CG with
cost / relative change or residual, PDHG with the iteration count, labelled
`frame i/Nt` in the per-frame mode). Each bar disappears when its solve
finishes, leaving the printed summary. The solver functions take
`progress=False` by default, so library use and tests stay quiet.

## Encoding operators (`operators.py`)

Each operator maps one frame's image (Nx, Ny, Nz) to k-space at that frame's
**sampled locations only**, shape (K, Ncoils), rather than a zero-filled
grid. That is what keeps memory manageable: a dense k-space grid is R times
larger and ran out of GPU memory on real data. The builders
(`build_sense`, `build_sense_b0`, `build_sense_b0_r2star`) stack one operator
per frame into a mirtorch `BlockDiagonal` mapping (Nx, Ny, Nz, Nt) to
(K, Ncoils, Nt).

**`SENSE`** — multiply by each coil's sensitivity map, centered
ortho-normalized 3D FFT, keep the sampled points. With RSS-normalized
sensitivity maps it has $\sigma_1(A) \approx 1$.

**`SENSE_B0`** — also models off-resonance phase accrual. A k-space sample
acquired at time $t$ after excitation picks up phase
$e^{i 2\pi \Delta f(r) t}$ from the field map $\Delta f(r)$. Because $t$
varies along the echo train (~70 ms here), this is approximated with
**time segmentation**: $L$ segment images, each multiplied by a phasor
$e^{i 2\pi \Delta f(r) t_l}$, then transformed and combined per sample with
interpolation weights. The weights come from mirtorch's `mri_exp_approx`.
- `L = 32` segments. A sweep at the real echo-train length (`python -m
  recon.studies sweep`) shows a sharp transition around L ≈ 27–32. L = 6 barely
  helps; L = 32 is the smallest value with under 1% forward-model error.
- `nbins = 128` histogram bins for the fit. The mirtorch default of 20 made the
  fit ill-conditioned on real field maps, causing signal loss and speckle. A
  warning is printed if the fit looks ill-conditioned.
- The histogram spans the map's whole range, so the field map is first clipped
  to its 0.1–99.9 percentile range (`b0_clip_percentile`, `clip_b0_outliers`;
  0 disables). A few diverged voxels would otherwise make every bin kilohertz wide
  and disable the correction everywhere.
- Sign convention (Sutton, Noll & Fessler 2003): the forward model multiplies
  the image by $e^{+i 2\pi \Delta f(r) t}$ before the FFT.
- Each segment is a full SENSE transform, so cost grows linearly with L: one
  forward + adjoint over 30 frames of a 240×240×45, 18-coil dataset takes
  5.8 s at L = 6 and 30.6 s at L = 32 (`python -m recon.studies benchmark`).

**`SENSE_B0_R2star`** — also models magnitude decay. The field becomes complex,
$\psi(r) = i 2\pi \Delta f(r) - R_2^*(r)$, and each segment's phasor is
$e^{\psi(r)(t_l - t_{\text{ref}})}$. $t_{\text{ref}}$ is the nominal TE, so the
reconstruction target is "the image at TE". The R2* map is fit by preprocessing
(`preprocess/r2star.py`) on the dual-echo deGRE, whose two closely spaced echoes
make it a placeholder: a trustworthy map needs a true multi-echo GRE (see that
module's docstring). The physics lives in
`SENSE_B0_R2star.segment_phasors`, which is computed once and shared by every
frame (a separate copy per frame doesn't fit in GPU memory).

## Regularizers, solvers and λ

| `--reg` | $g(x)$ | Solver |
|---|---|---|
| `none` | 0 | `cg`: conjugate gradient on $A^H A x = A^H y$ |
| `mslr` | multi-scale low rank | `pogm_restart` (default POGM; `--mom fpgm` or `pgm` also available) |
| `wavelet-tv` | $\lambda_{\ell_1}\|Wx\|_1 + \lambda_{TV}\|Dx\|_1$, per frame (jointly with `--lamb-ttv`/`--hp-weight`/`--joint`) | `pdhg` (primal-dual) |

POGM needs a closed-form proximal operator for $g$; the low-rank regularizer
has one (singular-value soft-thresholding), TV does not, hence the
primal-dual solver for `wavelet-tv`. With no regularizer, CG converges much
faster than a gradient method.

### Multi-scale low rank (`MultiScaleLowRank`)

After Ong & Lustig, "Beyond low rank + sparse: multiscale low rank matrix
decomposition" (arXiv 1507.08751). The image series is written as a sum of
components, one per patch scale, $X = \sum_k X_k$, and each component is
penalized by the nuclear norm of its space × time patches:

$$g(X_1,\dots,X_K) = \sum_k \lambda_k \sum_{\text{patches } b} \|P_b(X_k)\|_*$$

- One `--patch` gives a **locally low-rank** prior; a whole-volume patch
  (`--patch full`) gives a **globally low-rank** one; both together give the
  global + local decomposition.
- `--stride` controls patch overlap (defaults to the patch size, i.e. no
  overlap).
- **Edges are mirrored.** Where the patch grid does not fit an axis exactly (a
  patch size that does not divide it, or a grid shifted by cycle spinning), the
  volume is extended past its edges by mirroring (the edge voxel repeated, as
  `numpy.pad`'s `'symmetric'`) up to the end of the last window, thresholded on
  that exact tiling and cropped back. Every patch is full size, none overlaps
  another, and a patch at one edge holds that edge's own voxels mirrored, never
  the opposite side of the field of view. The mirrored voxels count in the
  nuclear norm, so the cost of a prox output differs slightly from the prox's own
  record where padding was needed, and unshrink can keep a few more components in
  an edge patch than the threshold did.
- **Cycle spinning** is on by default (`--no-cycle-spin` keeps the grid fixed;
  `--cycle-spin-seed` sets the shifts). It moves every local scale's patch grid
  by one random shift in `[0, stride)` along each axis at every iteration
  (cycle spinning), so non-overlapping patches (the default stride, `1/p^3`
  of the SVDs of stride 1, about `1/8` of stride `p/2` per axis) stand in for
  overlapping ones without a fixed block boundary. The penalty is a
  different one every iteration, so the cost trace is noisy and `--conv-tol`
  and POGM's restart rule, which assume one fixed objective, are not guaranteed to
  be meaningful; `--mom pgm --conv-tol 0` is the conservative choice. One shift per
  iteration is what BART's `randshift` and Saucedo et al. (IEEE TMI) use; the
  convergence proof (Kamilov et al., 2014, for wavelets) needs a step size that
  shrinks as 1/sqrt(iteration), whereas the step here is constant. Global (whole-volume) scales are not shifted. The returned
  image is one prox output, so it carries the last iteration's grid.
- `--init RECON.h5` starts from that recon's `X` (same frames and scales) instead of
  A^H y, to run more iterations of an earlier result. PGM has no momentum, so a PGM
  continuation equals the longer run (tested); FPGM/POGM restart their momentum.
  With cycle spinning give a new `--cycle-spin-seed`, or the shifts repeat.
- `--dc-chunk FRAMES` (mslr) keeps the k-space in host memory and computes the
  data-consistency cost and gradient that many frames at a time
  (`solvers.ChunkedDataFidelity`), instead of holding the series' k-space, the
  prediction A x and the residual on the GPU: three tensors of Nc / R times an
  image series each (7.7 GB each for 516 frames of 23 coils at R = 10 on a
  136 x 136 x 44 grid). The result is the same up to the order the cost is
  summed. A is applied frame by frame
  either way, so the chunk size changes neither the result nor the speed; any value from
  1 to a few dozen will do. (A 516-frame, 23-coil, 136 x 136 x 44 run then just fits in
  38 GB; the rest of the peak is the solver's image-sized buffers.)
- **λ, by default:** each scale's $\lambda_k$ is 2 × its **Monte Carlo noise
  floor**: unit-variance complex noise on the sampled k-space points is pushed
  through this run's $A^H$ (its masks, coil maps and, with `--B0`, field map,
  normalized like the data), cut into non-overlapping patches of that scale, and
  the 99th percentile over patches of the top singular value is the floor (the
  top singular value of the whole matrix for a whole-volume scale). It costs one
  adjoint and one pass of patch SVDs, is seeded, and is printed and saved
  (`noise_floors` in the `.json`). The factor 2 is not a setting: nuclear-norm
  theory asks for λ ≥ 2 × the noise term (Negahban & Wainwright, *Ann. Stat.*
  2011, doi:10.1214/10-AOS850, Theorem 1), and on a known-truth testbed the
  converged reconstruction removed noise and incoherent aliasing alike at 1, 2
  and 3 × the floor, so a larger factor only cost activation amplitude (it does
  also remove more model-mismatch fluctuation on real data).
- `--lambda-global X` instead uses the paper's closed-form weights (eq. 4),
  $\lambda_k = X \big(\sqrt{p_k} + \sqrt{N_t} + \sqrt{\log(N_{\text{vox}} N_t / \max(p_k, N_t))}\big)$
  with $p_k$ the number of voxels per patch — the expected largest singular
  value of a unit-variance Gaussian noise patch, for a unitary operator.
- Early stopping: iterations stop when the relative change drops below
  `--conv-tol` (default 1e-5); `--conv-tol 0` always runs `--niter`.
- If it runs out of memory it falls back to FPGM, then PGM, then the CPU
  ([Running out of memory](#running-out-of-memory)).

### Unshrinking (`unshrink.py`, `--unshrink`, on by default)

Soft-thresholding singular values shrinks every kept component by λ, so a
low-rank solution is biased low, small activations most. After the solver,
`recon.unshrink` keeps the solution's singular vectors and refits its singular
values to the data without the penalty: Mazumder, Hastie & Tibshirani, "Spectral
regularization algorithms for learning large incomplete matrices", *JMLR* 11
(2010), Section 7, eq. 25 (<https://www.jmlr.org/papers/v11/mazumder10a.html>).

- The components refit are the ones the last thresholding step kept, on its own
  patch grid (its cycle-spinning shift is recorded): no rank cutoff to choose.
- The refit is linear least squares in real singular values (a negative value
  flips a component, as in the paper), solved by conjugate gradient from the
  shrunk values on the solver's own smooth term (data consistency, plus the
  temporal high-pass penalty if set): one forward and one adjoint operator per
  iteration, at most 30, stopping once the residual of the normal equations
  falls below 10⁻³ of its start.
- Not their eq. 26 (a full r × r matrix per patch): more parameters, and they
  warn it may over-fit.
- With overlapping patches the solver averages them, so patch ranks are not
  exact and the refit is approximate (a message says so); the default
  non-overlapping, cycle-spun grid has none of this.
- `--no-unshrink` turns it off. The `.json` records the iterations, the ratio of
  refit to shrunk singular values per scale, and the data cost before and after.
- **If unshrink runs out of memory**, the solver's (shrunk) solution is saved as
  `X_recon` with a warning, `unshrunk: false` and `unshrink_error` in the `.json`.
  The solve is not repeated: before, the error reached `run_sense`'s
  out-of-memory fallback, which restarted the whole solve on the next solver or
  device (on 20261117vis, 100 finished GPU iterations were redone on the CPU at
  14x the time). The solver's cached forward product is freed before unshrink
  starts. To unshrink later, in a fresh process (or on another device), run the
  same command with `--init <that recon's .h5> --niter 0`: the `.h5` stores the
  last prox's grid (`prox_shifts`), so the refit uses the same patches.

Measured before it was added (study `20261123_mslr_validation`: a real human run,
3% activation injected through the forward model, B0, POGM, λ = 2 × the noise
floor): amplitude of a 123-voxel / 19-voxel activation 0.87 / 0.66 → 0.99 / 0.83
at R = 10 and 0.91 / 0.75 → 0.99 / 0.94 at R = 6; GLM t of the large region down
8%, of the small one up 6–9%. It restores amplitude, not SNR.

### Scaling, so that λ means what the paper says

The paper's weights assume **unit-variance white noise** and, with an MRI
forward model, a **unit-norm operator**. `run_sense` arranges both:

1. **k-space noise.** `preprocess()` measures the thermal-noise variance of the
   final k-space by pushing the noise-scan readouts through the same whitening,
   coil compression and regridding as the EPI data, and records it as the
   `noise_var` attribute of `<seq>_preprocessed.h5`. `run_sense` divides the k-space
   by $\sqrt{\texttt{noise\_var}}$. Whitening already targets 1, so this is
   normally a few-percent correction (0.93–1.14 on the `20260915ball` and
   `20260918ball` datasets). Files without the attribute (no noise scan) are
   used as they are (a message says so).
   The noise level can't be estimated from the acquired k-space itself on
   these high-SNR datasets: every candidate region is dominated by signal
   leakage, not noise.
2. **Operator.** For `mslr`, $A$ is divided by its spectral norm
   $\sigma_1(A)$, estimated by power iteration. Plain SENSE already has
   $\sigma_1 \approx 1$; the B0 operators measure about 1.2–1.9.
3. **λ.** The default (2 × the measured noise floor, above) needs both
   scalings; so does `--lambda-global`, whose `1` is the paper's noise-only
   weighting. Earlier versions defaulted to `--lambda-global R` (until
   2026-12): that erased small activations (R = 10, a 2% activation in 123
   voxels kept 0.26 of its amplitude, versus 0.69 at 2 × the floor).

### L1-wavelet + TV (`WaveletTV`)

$W$ is a 3D orthogonal wavelet (`Wavelet3D`, default `db4`, 3 levels; each
axis is zero-padded to a multiple of $2^{\text{levels}}$) and $D$ is the
periodic finite difference along x, y and z (anisotropic TV). Each frame is
solved separately. The operator is divided by $\sigma_1(A)$ and each frame's
data by its 99th-percentile magnitude, so the default
`--lamb-l1 0.005 --lamb-tv 0.005` means the same on every dataset.

### Temporal regularization

Two optional terms couple the frames; any of them makes the solve joint
(all frames at once):

- **`--hp-weight MU`** (any `--reg`): $+\tfrac{\mu}{2}\|Px\|^2$, where $P$
  (`TemporalHighPass`) is the orthogonal projector onto temporal frequencies
  above `--hp-cutoff` (default 0.15 Hz), along t in the DCT-II basis. The
  penalty is exactly zero at and below the cutoff, so it can't bias a signal
  confined to that band (BOLD), and frequencies above it are shrunk by
  $1/(1+\mu)$ where the data don't constrain them. The DCT, not the DFT,
  because its even extension gives a slow drift no jump at the window edge,
  which would otherwise leak into the penalized band. $\mu$ is relative to the
  data term's curvature with $A$ normalized to unit norm, so it means the same
  for CG, MSLR and wavelet-TV. Needs the volume TR: `--volume-tr`, or the
  k-space file's `volume_tr` attr. How each solver takes it: CG adds $\mu P$
  to its normal equations (exact); wavelet-TV makes it a PDHG dual block with
  a closed-form prox, so the step size doesn't depend on $\mu$;
  MSLR adds it to the gradient, which cuts POGM's step to
  $1/(N_{scales}(1+\mu))$, so keep $\mu$ modest there or raise `--niter`.
- **`--lamb-ttv L`** (`wavelet-tv`): $+L\|D_t x\|_1$, temporal TV with a
  non-periodic difference, in `SpatioTemporalWaveletTV`. It penalizes
  frame-to-frame jumps at every frequency, and shrinks the amplitude of real
  changes too. It enters PDHG as the proximable term (`TemporalTVProx`: 1D TV
  denoising of each voxel's time series, a warm-started inner FISTA on its
  dual), not as a dual block of $G$: there its dual grows by
  $\sigma\|D_t x\|$ per iteration, tiny for a near-static image next to $L$,
  and in 100 iterations every $L$ above ~0.04 gave the same image.

With incoherent sampling (a new random mask every frame) the aliasing is
roughly white in time, so a temporal penalty above the cutoff removes only
the share of it outside the kept band; the in-band share looks exactly like a
slow signal to any temporal prior. `--joint` runs the joint wavelet-TV solver
without a temporal term (one data scale for all frames instead of one per
frame), the baseline for the temporal variants. `--tag` suffixes the output
directory so differently configured runs don't overwrite each other.

## Scoring a reconstruction against a known truth

Not part of `recon/`: `python -m analyze.score <truth.h5> <recon.h5>` (see
[analyze/README.md](../analyze/README.md#scoring-against-a-known-truth)) scores
a `<name>_recon.h5` against a file with a `truth` group, which
[`simulate_fmri/`](../simulate_fmri/README.md) writes -- from a simulated
session, or from a real fully sampled run with activation injected
(`python -m simulate_fmri.from_real`).

## Performance notes

- K-space is read and gathered one frame at a time, never as a dense
  (Nx, Ny, Nz, Ncoils, Nt) array; HDF5 datasets are read chunk by chunk
  (`utils.read_frames_cropped`), which is ~70× faster than a single read.
- Patch SVDs run in batches (`regularizers.patchSVST`). On the CPU a thread pool
  of single-threaded LAPACK calls (torch's batched SVD does not parallelize over
  the batch; the pool size is `torch.get_num_threads()`, so `OMP_NUM_THREADS`
  bounds it on a shared machine). On the GPU, cuSOLVER's `gesvda` for batches of
  moderate matrices, with a fallback to the default driver when it raises
  (rank-deficient patches); its workspace is ~20x its input, so those calls
  carry at most 96 MB of patches. Patches with a Frobenius norm below the
  threshold skip the SVD. Measured on 90x90x60, 6^3 patches at stride 3 (16k
  patches), 119 frames: prox 79 s and 22 GB peak -> 8 s and 2.7 GB (GPU); 12.7x
  on the CPU.
- The encoding operator has no `fftshift`/`ifftshift` copies (shifts are a
  precomputed phase and index at the sampled locations), halving `SENSE` and
  `SENSE_B0` apply/adjoint time. `--reg mslr` with PGM/POGM reuses A x between
  the cost and the next gradient (one of three operator applications per
  iteration). The power iteration for sigma1 starts each frame from the previous
  frame's vector. K-space frames are inflated by a pool of 8 threads
  (`utils.iter_frames`), 3.7x faster than h5py on gzip-compressed files.
- Real data (`20260930ballfat/1_10x_radial`, 124 frames, 13 coils, B0, mslr POGM,
  6^3 patches stride 3, sigma1A fixed): 82.4 -> 62.5 s/iteration and 30.3 -> 10.1
  GB peak GPU memory, same costs, images equal to 1.2e-5. Stride 6, 10 frames:
  2.83 -> 1.46 s/iteration; the power iteration of that run 257 -> 87 s.
- On the demo dataset (90×90×60, 14 coils, R = 6, RTX A6000): RSS of 60 frames
  ≈ 10 s; CG-SENSE of 2 frames, 20 iterations ≈ 0.5 s (plain) or 6 s (B0);
  wavelet-TV of 1 frame, 50 iterations ≈ 2–35 s depending on the operator.
  For B0 operators, the one-off power iteration for $\sigma_1$ often costs
  more than the reconstruction itself.

## Validation

- The low-rank solver, patch SVD and SENSE operator were ported from the Julia
  `../mslr-recon` and matched it on real data to float32 precision, with the
  same iteration counts (`python -m recon.studies validate <julia .mat>`, which
  disables the operator normalization to reproduce Julia).
- Tests cover operator adjoints and spectral norms, the B0 operators against a
  brute-force time-varying forward model, the R2* sign convention, the
  wavelet's adjoint and isometry, solver convergence, and end-to-end recovery
  for each `--reg`.

## Adding a regularizer

To try one, call a solver directly; [`demo_custom.ipynb`](demo_custom.ipynb) does, in a few lines:

- `solvers.pogm_restart(x0, fcost, fgrad, f_L, g_prox=prox, niter=...)` for a regularizer with
  a proximal operator `prox(v, step)` (a soft threshold, a projection, a denoiser).
- `solvers.pdhg` for one that is a function of a linear map, `h(Gx)`: it takes `G`, the prox of
  `h`, and a bound on $\|G\|^2$.
- Two things to do yourself that `run_sense` does: divide the k-space by
  `sqrt(noise_var)`, and `A` by its spectral norm (`utils.estimate_spectral_norm`), which makes
  `f_L = 1`.

To make it a `--reg` choice, edit `sense.py` in four places: the name in `REGULARIZERS`, its
options in `_cli`, a `_solve_*` function that builds the gradient and calls the solver (the
existing three are templates), and the dispatch in `run_sense`. The existing solve functions
call these methods of a regularizer object:

| | `_solve_mslr` (`MultiScaleLowRank`) | `_solve_wavelet_tv*` (`WaveletTV`, `SpatioTemporalWaveletTV`) |
|---|---|---|
| penalty | `prox(X, step)`, and `last_cost`, set by each `prox` call | `G`, `h_prox`, `G_norm_squared`; `f_prox` (joint, may be `None`) |
| cost | `cost(X)` | `cost(x)` |
| other | `synthesis` (components → image), `Nscales`, `lambdas` | |
