# CLAUDE.md: `preprocess/`

Design notes for `preprocess/`, loaded when working in this folder. The documentation
site shows these sections by heading (`docs/design_*.md`), so keep the headings
in step with those markers. Repository-wide rules are in the root `CLAUDE.md`.

### `preprocess/` -- raw scanner data -> one reconstruction-ready file per sequence, ported from `../epi-preprocessing`

User-facing documentation (setup, usage, outputs, the pipeline stages and their
measured numbers) is `preprocess/README.md`, with a worked example and the
settings table in `preprocess/demo.ipynb`; this section keeps the design
history behind it.

`preprocess(cfg, seqname)` (`preprocess/preprocess.py`) turns one sequence's raw
ScanArchives into `<outdir>/<seq>_preprocessed.h5`: zero-filled k-space, the
fully sampled calibration region, sensitivity/B0/R2* maps, `W`/`GCC` and
provenance attrs. Stage A (whitening, odd/even phase, per-frame gridding and
scatter on all physical coils, resumable) is cached in `<seq>_gridded.h5`;
coil compression, the deGRE maps and Stage B (output) run from that cache.
Restructured 2026-09-27 from a set of separate intermediate files
(`<seq>_epi_zf.h5`, `<seq>_gre.h5`, `smaps_<seq>_sigpy.h5`, `<seq>_b0map.h5`) and
modules (`config.py`, `raw_io.py`, `matio.py`, `nifti_io.py`,
`gre_diagnostics.py`, `run_b0map.py`, `r2star_map.py`, `cg_sense.py`); see git
history for those.

**Gridding method (2026-10-19, user request): `grid_method='spline'` (default)
or `'nufft'`** (`--grid-method`), the latter hmriutils' `rampsamp2cart.m`
spline branch as fixed by HarmonizedMRI/utils ca7e9f6 (2x oversampled grid with
DC at index N/2, zero outside the sampled kx instead of cubic extrapolation,
deapodization). The "20x faster" of that commit is against MATLAB's per-column
Gmri loop; sigpy's NUFFT is vectorized, so here the speedup comes from
noticing every step is linear: the whole path is one cached `[nx, nr]` matrix
per trajectory, applied as a GEMM (10x: 0.096 -> 0.009 s per frame at 90 x 104
samples, ETL 54, 10 shots, 32 coils; ~10 s saved per 119 frames, a small part of
Stage A). Measured on synthetic data only (no real-data comparison yet); against a known object
the spline path was closer than the NUFFT (0.24% vs 2-3% on the real POPE
trajectories), and its noise gain is 0.965 vs 0.925. Needs even Nx. The
library functions default to `'spline'` too since 2026-12-02 (user decision: much
faster at a minimal accuracy cost; before, their `'nufft'` default made
`preprocess/demo.ipynb` calibrate differently from the pipeline).
`simulate_fmri/session.py`'s `gridding_noise_gain` models the NUFFT only. The
cache records `grid_method` and refuses to be reused with the other one.

**Raw ScanArchive reading needs GE's proprietary Orchestra SDK (`GERecon`).**
`h5dump -H` on a real ScanArchive shows the k-space payload is an opaque
`H5T_STD_U8LE` byte blob, and even `ge_to_ismrmrd` links Orchestra's own
libraries to decode it, so reimplementing it isn't realistic. `GERecon` is not
pip-installable, not committed (proprietary, ~100MB), and ABI-locked to Python
3.10 / `numpy<2.0.0`, hence the separate `.venv-preprocessing`. It is imported
only inside `utils.ArchiveReader.__init__`, so the rest of `preprocess/`, its
tests and `recon/` (which imports `preprocess.utils` from `.venv-recon`) work
without it. `ArchiveReader` also reads the simulated archives
`simulate_fmri/session.py` writes (plain HDF5 with an explicit marker), with
h5py, so `preprocess()` runs on a simulated session without GERecon -- see
`simulate_fmri/CLAUDE.md`. `Archive.NextFrame()`'s exhaustion (`RuntimeError` containing "No
next frame available") becomes `StopIteration`. Tests replace
`utils.read_archive`/`utils.ArchiveReader` with in-memory fakes
(`tests/test_preprocess_pipeline.py`), which is why `preprocess.py` calls them
through the `utils` module rather than importing the names.

**BART and hmriutils/MIRT are dropped, replaced by plain numpy + sigpy**
(explicit user decision, not forced by unavailability): whitening and
compression are a few lines of numpy, ESPIRiT is `sigpy.mri.app.EspiritCalib`,
and the ramp-sample regridding (`epi_gridding.py`, from hmriutils'
`rampsampepi2cart.m`/`reconecho.m`) uses `sigpy.nufft_adjoint` with the same
`|diff(kx)|` density compensation. No numerical parity with BART/MIRT is
claimed; verification is algorithm-invariant (synthetic round trips, known
ground truth), the same philosophy as the sequence side. The gridding's absolute
scale was fixed on 2026-09-21 (an extra 1/sqrt(nx): sigpy's adjoint already
carries 1/sqrt(nx), reconecho.m divides by nx), because recon's noise-calibrated
low-rank weights need it; files written before that are off by ~sqrt(nx) (the
`20260915ball` `2_6x_2.4mm_epi_zf.h5` on disk is one).

**Validated end to end against real data, twice.** (1) Before the restructure,
preprocess -> RSS on `wb_2.4mm` (GE_UHP) matched a MATLAB/BART reference
(`wb_2.4mm_recon_rss.mat`) to 0.19% relative L2 (r = 0.999997, after one global
scale), with `Nvcoils`/`Nframes`/matrix size/TR matching. (2) After it, on
`20260915ball/2_6x_2.4mm`: configured with the previous choices (global PCA, 14
virtual coils, `a` from whitened + compressed cal data), the new pipeline
matched frames computed by the previous `preprocessing/` code from the raw
archives to 1.1e-7 (float32), with identical `noise_var`, `omegas` and
`echo_times`; the new default `a` changed the k-space by 6.8e-4; the new B0 map
correlated 0.9994 with the previous one and the smaps support agreed (Dice
0.991). The scatter step has a location-encoding test (each (shot, echo)
carries a decodable value), as does `unflatten_gre_echoes` (each (echo, iY, iZ)
of the deGRE's echo-fastest, then iY, then iZ order, with the iZ=0
receive-gain block dropped). Every MATLAB `permute`/`reshape` is translated
mechanically (`permute(A,[p...])` -> `A.transpose(p_0based...)`,
`reshape(A,dims)` -> `A.reshape(dims, order='F')`), never re-derived.

**Why compression runs after the cache, and whitening is not optional.**
Gridding, the odd/even correction (one phase per echo and x, identical across
coils) and the scatter are linear and coil-independent, so any coil-mixing
matrix commutes with them -- including GCC's per-x matrices, because the
sampling mask depends only on (ky, kz) (`test_gcc_kspace_compression_matches_
compressed_maps_forward_model`). What does not commute is estimating from coil
data: `getoephase` is a power-weighted, nonlinear coil average, PCA/GCC and the
coil count depend on the basis, and ESPIRiT is at best unitary-equivariant.
Those always use whitened, uncompressed data. The user originally asked for
whitening to be optional too; it is mandatory whenever a noise scan exists
(user-approved), because it is lossless (`W` stored) and every consumer assumes
it: `noise_var` ~ 1, recon's lambdas, PCA/GCC SNR-optimality, ESPIRiT (Kellman &
McVeigh, MRM 2005), and SENSE without a noise covariance. Measured on
`20260915ball`, the coil basis used for the odd/even estimate (raw, whitened,
whitened+compressed) moved `a` by <= the half-split noise of the estimate
(e.g. `2_6x`: da0 3e-4 rad vs noise 3e-4; da1 2e-3 vs 9e-3 rad/FOV); the
32-channel noise was already nearly white (mean |corr| 0.006).

**Coil compression: GCC, and how many virtual coils.** The previous rule
(global PCA, 90% energy, floor 2R) kept 14 of 32 coils on `2_6x_2.4mm` and,
measured per object voxel at R = 1, kept 0.965 of the SNR at the median but
0.843 at the 5th percentile. The whole-volume coil spectrum is flat (90% energy
needs 14, 99% needs 26), but only a few coils see any one readout position, so
GCC (Zhang et al., MRM 2013) keeps 0.986 at the 5th percentile with 10 coils.
Things learned choosing the rule, all measured: the paper gives no R-based rule
("thresholding the singular values" or nRMSE; its nRMSE is SSOS over the whole
FOV normalized by max-min, lenient -- 6 GCC coils pass its 0.01 here); a
noise-floor (Marchenko-Pastur) threshold keeps all 32 at deGRE SNR; the max over
x of per-x 99% counts swung 11 -> 17 -> 27 -> 31 with the object-mask definition
(one weak edge position needs 17). The chosen rule -- smallest Nv whose
eigenvalue energy summed over all x reaches `cc_energy_thresh` -- needs
no mask. The 2R floor was dropped (user decision; R-fold aliasing
arguments are weak for incoherent sampling with regularized recon), and
`cfg.Nvcoils` sets the count exactly. A first GCC measurement script used
`Vh[:nv]` instead of `conj(Vh[:nv])` for data rows c^T and looked *worse* than
PCA; `coils.gcc_compression` uses the u^H-of-sum-c-c^H eigenvector convention
(BART's `cc -A -M`) to avoid that. The global-PCA option (`cc_method='pca'`)
was removed on 2026-09-28 (user decision), and the compression matrices are
named `GCC` everywhere: the variable, and the output file's dataset (formerly
`T` in the code and `cc_matrix` on disk; files written before then still have
`cc_matrix`, which nothing in this repo reads). `coils.gcc_calibration` evaluates the
deGRE's inverse kx transform directly at the EPI's x positions, over the kx
samples inside the EPI readout band, so per-x matrices land on EPI x
positions even when the deGRE x-FOV is larger (with equal FOVs this is
exactly cropping/padding kx to the EPI Nx and inverse-FFTing, the original
implementation), and uses a central 24x24 (ky, kz) block (all of ky-kz gave the same
numbers). Caveat, measured by reconstruction (`2_6x_2.4mm`, R = 6,
unregularized CG-SENSE, 20 frames): the R = 1 retention metric understates the
loss under acceleration -- 0.99 (10 coils) gave tSNR 0.88 of the 32-coil
recon, 0.995 (12) 0.94, 0.999 (15) 0.98, the old PCA 14 0.84. So the default
is 0.999 (user decision after this measurement): 15 coils, ~2.2x faster CG than
32. The counts per threshold were identical on all four `20260915ball`
sequences (table in `preprocess/README.md`).

**The readout delay is calibrated in Stage A, not configured (review item
254).** `PreprocessConfig` has no `delay`: `calibrate_odd_even` sweeps it
(`sweep_delay`, −6..+6 samples by 0.05, then `select_best_delay`: zero
odd/even phase wraps, smallest linear term) on every sequence's own whitened,
uncompressed calibration scan, and stores the sweep as `delay_sweep/`. The old
fixed default −1.0 was 0.75–2 samples off on every session checked
(20260912–20260924) and wrapped the odd/even phase on 20260920ball and
20260924ball. The
standalone `calibrate_delay.py` was folded into `preprocess.py` (it imported
from it, so the reverse import would be circular).

**Odd/even frame (review item 251).** `compute_oephase` and `epiphasecorrect`
use the same centered-IFFT pairing along x, so `a` is estimated and applied in
one pixel frame; the old inline copy in `calibrate_delay.py` used MATLAB's
fftshift/ifftshift spelling, one pixel off for odd Nx (a0 biased by a1/Nx;
every dataset so far has even Nx). Note `rampsamp2cart` itself keeps MATLAB's
fftshift-both-sides forward FFT, so for odd Nx "the frame" is defined by the
estimate/apply pair agreeing, not by absolute position.

**Odd/even model: per echo pair, all echoes (review item 260).** `getoephase`
fits `a0 + a1·x` with `a0`, `a1` linear in echo-pair index, by one
signal-power-weighted least squares over every pair (central half of x), and
returns `a` as `(ETL//2, 2)`; `epiphasecorrect` applies pair j to even echo
2j+1 and still accepts the old `(2,)` form (`oephase_a` in older files). The
off-resonance accrual it removes first is now estimated from the odd echoes:
the even echoes carry the odd/even offset, so with a drifting offset the old
even-echo estimate absorbed half the drift. The ported getoephase.m fit only
pairs ETL/4..ETL/2-1, masked by echoes 3·ETL/4..ETL-1 at 10% of the train's
peak; on `20260930ballfat`'s 1x radial run (784 us echo spacing) that mask was
empty and `np.linalg.lstsq` silently returned `a = [0, 0]` -- no correction --
at every candidate delay, so the delay sweep also picked a wrong delay. No
signal is now a `ValueError`. Measured on that session's two fully sampled
runs, the drift is real (a0 −0.27 → −0.36 rad along the train) but correcting
it moved the FOV/2 ghost by under 0.1% of the object signal, so the change is
about robustness, not image quality.

**Per-acquisition scan parameters travel in `scan_info.mat`**, not a copied
script (MATLAB `run()`s a per-acquisition `params.m`; copying `params.py` would
drag pypulseq into the GERecon venv and tie a data record to changing code).
`utils.load_seq_params` reads it with h5py; `utils.read_mat_array` applies the
full transpose hdf5storage's axis reversal needs (verified: raw h5py gives
`(3, 60, 20, 30)` for `schedules`, `hdf5storage.loadmat` `(30, 20, 60, 3)`).
Snapshots from before the dual-echo deGRE lack `n_echoes_degre`/`TE_degre`
(defaults 1/None), since they are durable, non-regeneratable records. Files this
pipeline writes for machine use are plain numpy-order `.h5` (the `.h5`
extension signals they are *not* hdf5storage `.mat`); human-facing maps are
`.nii.gz` + JSON sidecar (magnitude only; diagonal affine, no orientation).

**B0 field map via MRIFieldmaps.jl** (Lin & Fessler, IEEE TCI 2020), not
ported: `preprocess/julia/` is a pinned Julia project run as a subprocess by
`b0map.py` (temp h5 in, temp h5 out; first-time setup `julia
--project=preprocess/julia -e 'import Pkg; Pkg.instantiate()'`). Choices, all
from measured problems (see the script's header): `precon=:diag`, not the
default `:ichol` -- with `:ichol` the preconditioner is built from the same
roughness operator as the gradient, so `l2b` had no effect over [-6, 28] and
the map was speckled; `:diag` made it ~4x smoother and cut B0-correction speckle
in reconstructions ~3x (+61.1 -> +19.5 excess roughness), and `l2b`/`niter` were
dropped from the CLI. The fit mask (magnitude > 0.1 x peak, AND ESPIRiT
eigenvalue > crop) is mandatory: an exactly-zero voxel gives 0/0 in the coil
combine and NaN everywhere. Its 6-connected components smaller than
`b0map_min_component` (64) voxels are dropped (review item 259): the roughness
penalty barely holds an isolated voxel and the data term is periodic in 1/dTE,
so on 20260922xiaokai (a head; 600-1300 mask components) 4-8 island voxels
diverged to up to -4.7 MHz, and through `mri_exp_approx`'s whole-range
histogram that disabled the B0 correction for the whole volume (B0 vs no-B0
recon differed 80%, vs 15-27% on 20260920ball). Outside the fit mask the map
is `b0map.extend_harmonic`'s harmonic extension of the fit, not the 0 Hz
MRIFieldmaps returns (review item 261): the recon applies `b0_map` over the
whole smaps support, 18% larger than the fit mask, and with laminar ordering
(echo time linear in ky, so B0 is a pure y shift) a 0 Hz background next to a
tens-of-Hz edge folds the image and made the B0-SENSE inverse nearly singular
there -- static hotspots 3.6-5.2x the 99.9th percentile in the unregularized
and MSLR recons on 20260930ballfat (wavelet-TV hid them). Nearest-value fill
removed them equally but its steps made the cubic resize overshoot the fitted
range. Radial ordering decorrelates echo time from ky, so it was unaffected. Two safety nets on top:
`b0map.reset_diverged` resets voxels the fit moved > 2 wraps from `finit`
(not 0.5: the fit legitimately moves voxels ~1 wrap where ROMEO unwrapped
wrong -- 27-232 per map on 20260922xiaokai/20260929ballfat, up to 1.26 wraps,
each agreeing with its neighbours to 8-46 Hz while `finit` was 240-310 Hz
off; a half-wrap reset would have broken them), and recon's
`clip_b0_outliers` clips the map to its 0.1-99.9 percentile range before
building the B0 operators. `finit` is ROMEO-unwrapped (Dymerska et al., MRM
2021): NCG only finds the local optimum near its start (207 Hz RMSE from a
wrapped start vs < 60 Hz on a +-450 Hz synthetic field); the unwrapped array is
the phase-contrast combine's echo 2, `y2 conj(y1)/sos` -- its echo 1 is
identically real, which a first attempt unwrapped with no effect. HDF5.jl reverses
axes relative to h5py, so `b0map.jl` permutes on read and write. The julia tests
skip without `julia` on PATH.

**`zero_pad_z` (`PreprocessConfig.zero_pad_z`, `batch_preprocess.py`'s flag;
review items 196, 203, 258).** `grid_resize.resize_to_epi_grid` normally raises
when the EPI z-FOV exceeds the deGRE slab's (the deGRE must cover the EPI FOV).
With `zero_pad_z=True` it instead zeroes the target slices the source does not
fully cover (rounded inward: a partly covered slice is zeroed), for an EPI
resolution whose rounded z-FOV slightly overshoots the slab (e.g. 5.4 mm, 144 mm
onto 135 mm). x and y still raise. Every resize of a deGRE map must pass the
flag (`process_smaps`, `b0map.py`'s fit mask and field map, the R2* map), or
that step still raises (item 205's `run_b0map` bug). The outer slices then
carry zero sensitivity and no B0/R2* estimate, so the recon sees no object
there.

**R2* is a placeholder with the current deGRE** (`r2star.py`): its echo spacing
is set for B0 (2.24 ms vs T2* ~47 ms on `2_6x_2.4mm`; echo ratio 0.953), so the
fit is noise-dominated. The user considered it "basically a no-op"; strictly two
points determine a monoexponential, the problem is dTE << T2*. The fit already
spans all echoes; the missing piece is a multi-echo GRE (`docs/TODO.md`).
