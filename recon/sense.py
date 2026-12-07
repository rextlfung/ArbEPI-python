"""Iterative SENSE reconstruction: min_x f(x) + g(x).

f(x) = 0.5 * ||A x - y||^2 is data consistency, with A one of the encoding
operators in recon/operators.py (SENSE, or SENSE_B0 / SENSE_B0_R2star with
--B0 / --R2star). g(x) is the regularizer (recon/regularizers.py), and it
decides the solver (recon/solvers.py):

    --reg none        g = 0                        -> conjugate gradient
    --reg mslr     multi-scale low-rank         -> POGM (or FPGM / PGM)
    --reg wavelet-tv  L1-wavelet + TV, per frame   -> PDHG (primal-dual)

Temporal regularization (all frames reconstructed jointly):
    --lamb-ttv L      wavelet-tv only: + L ||D_t x||_1, temporal TV (PDHG)
    --hp-weight MU    any reg: + (MU/2) ||P x||^2, P the projector onto temporal
                      frequencies above --hp-cutoff (0.15 Hz); zero penalty below
    --joint           wavelet-tv: joint solver even without a temporal term
MU is relative to the data term's curvature (A normalized to unit norm), so it
means the same for every reg.

    UV_PROJECT_ENVIRONMENT=.venv-recon uv run --extra recon python -m recon.sense <datdir> <seqname> --reg mslr \\
        --patch 6 6 6 [--B0 [--R2star]] [--frames 0,1,2] [--niter 200]

Reads <datdir>/recon/<seqname>_preprocessed.h5 (preprocess/'s output: k-space,
sensitivity, B0 and R2* maps) and writes <datdir>/recon/sense_<reg>[_b0|_b0r2star]/
<seqname>_recon.{h5,nii.gz,json}.

--x-slabs N solves N overlapping slabs along x (the readout, fully sampled, so the
data term separates exactly) in separate processes and joins them (recon/xslabs.py):
for a series whose solver state does not fit the GPU.
"""

import argparse
import inspect
import os
import re
import time
from dataclasses import dataclass, field

import h5py
import numpy as np
import torch
from tqdm import tqdm

from recon.operators import build_sense, build_sense_b0, build_sense_b0_r2star, release_scratch
from recon.regularizers import (
    MultiScaleLowRank,
    SpatioTemporalWaveletTV,
    TemporalHighPass,
    WaveletTV,
    noise_floors,
)
from recon.solvers import ChunkedDataFidelity, cg, pdhg, pogm_restart
from recon.unshrink import unshrink as unshrink_svs
from recon.utils import (
    estimate_spectral_norm,
    load_and_gather_ksp,
    load_and_gather_ksp_host,
    load_array,
    load_echo_times,
    load_normalized_smaps,
    load_omega,
    read_fov,
    resolve_device,
    save_result,
)

REGULARIZERS = ("none", "mslr", "wavelet-tv")

# mslr's default lambda for each scale: this many times the scale's Monte Carlo noise floor
# (regularizers.noise_floors). 2 is the lower bound of Negahban & Wainwright (Ann. Stat. 2011,
# doi:10.1214/10-AOS850, Theorem 1). On a known-truth testbed (2026-12) the converged solution
# removed noise and incoherent aliasing alike at 1, 2 and 3 times the floor, and a larger
# multiple only cost activation amplitude; on real data a larger multiple also removes more
# model-mismatch fluctuation. Not a user setting (a design decision); --lambda-global overrides it.
NOISE_FLOOR_MULTIPLIER = 2.0


@dataclass
class ReconResult:
    X: torch.Tensor  # (Nx,Ny,Nz,Nt,Nscales); Nscales=1 unless reg='mslr'
    X_recon: torch.Tensor  # (Nx,Ny,Nz,Nt)
    dc_costs: list[float]  # per iteration; CG: relative residual norms
    R: float
    sigma1A: float
    runtime_s: float
    # What only some solvers have (empty, or nan, when they don't):
    reg_costs: list[float] = field(default_factory=list)
    restarts: list[bool] = field(default_factory=list)  # POGM gradient restarts (mslr)
    rel_changes: list[float] = field(default_factory=list)
    L: float = float("nan")  # Lipschitz constant used for the step size (mslr only)
    lambdas: list[float] = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    # name -> array of per-iteration diagnostics beyond the lists above (PDHG: iter, dc_cost,
    # reg_cost, rel_change; CG: rel_residual). Per-frame solvers: leading frame axis.
    trace: dict = field(default_factory=dict)
    # mslr with unshrink: the solution before its singular values were refit (X and X_recon
    # are then the unshrunk ones); X_shrunk only with more than one scale.
    X_recon_shrunk: torch.Tensor | None = None
    X_shrunk: torch.Tensor | None = None


def _build_operator(smaps_chw, omega, grid, frames, device, fn_ksp, fn_b0map, r2star_map,
                    t_ref_s, L_b0, nbins_b0):
    """The encoding operator A of run_sense: plain SENSE, SENSE_B0 with fn_b0map's field
    map and fn_ksp's per-sample echo times, or SENSE_B0_R2star with r2star_map as well."""
    Nx, Ny, Nz = grid
    if fn_b0map is None:
        return build_sense(smaps_chw, omega)
    print(f"  Loading B0 field map from {fn_b0map} (L={L_b0}, nbins={nbins_b0})...")
    with h5py.File(fn_b0map, "r") as f:  # files from before 2026-09-28 say b0map_hz
        b0_key = next((k for k in ("b0_map", "b0map_hz") if k in f), None)
    if b0_key is None:
        raise ValueError(f"{fn_b0map} has no 'b0_map' (was estimate_b0=False / --no-b0?)")
    b0_map = torch.from_numpy(load_array(fn_b0map, b0_key).astype(np.float32)).to(device)
    assert tuple(b0_map.shape) == (Nx, Ny, Nz), (
        f"b0_map shape {tuple(b0_map.shape)} doesn't match k-space dims ({Nx},{Ny},{Nz})"
    )
    echo_times_yz = load_echo_times(fn_ksp, device)[..., frames]
    # an x-slab (recon.xslabs) holds a map already clipped with the full map's range
    with h5py.File(fn_b0map, "r") as f:
        clip = {"b0_clip_percentile": 0.0} if f.attrs.get("b0_map_clipped", False) else {}
    if r2star_map is None:
        return build_sense_b0(smaps_chw, omega, b0_map, echo_times_yz, L=L_b0, nbins=nbins_b0,
                              **clip)
    print(f"  R2* correction enabled (t_ref_s={t_ref_s * 1000:.3f} ms)...")
    r2star_map = torch.as_tensor(r2star_map).to(device)
    assert tuple(r2star_map.shape) == (Nx, Ny, Nz), (
        f"r2star_map shape {tuple(r2star_map.shape)} != k-space grid ({Nx},{Ny},{Nz})"
    )
    return build_sense_b0_r2star(
        smaps_chw, omega, b0_map, echo_times_yz, r2star_map, t_ref_s, L=L_b0, nbins=nbins_b0,
        **clip,
    )


def _make_highpass(hp_weight, hp_cutoff_hz, volume_tr_s, fn_ksp, Nt, device):
    """The TemporalHighPass of run_sense's quadratic penalty, or None without one."""
    if hp_weight <= 0:
        return None
    if volume_tr_s is None:
        with h5py.File(fn_ksp, "r") as f:
            if "volume_tr" not in f.attrs:
                raise ValueError(
                    f"hp_weight needs the volume TR and {fn_ksp} has no 'volume_tr' attribute: "
                    "pass --volume-tr (volume_tr_s in Python), scan_info.mat's volume_tr in s"
                )
            volume_tr_s = float(f.attrs["volume_tr"])
    hp = TemporalHighPass(Nt, volume_tr_s, hp_cutoff_hz, device)
    print(
        f"  temporal high-pass penalty: mu={hp_weight}, cutoff {hp_cutoff_hz} Hz, TR "
        f"{volume_tr_s:.4f} s: {hp.keep} of {Nt} DCT components left unpenalized"
    )
    return hp


def _check_patches(patch_sizes, strides):
    """reg='mslr' scales, validated before anything expensive: (patch_sizes, strides)."""
    if not patch_sizes:
        raise ValueError("reg='mslr' needs patch_sizes, e.g. [(6, 6, 6)]")
    strides = list(strides or [])
    strides += list(patch_sizes)[len(strides):]  # default: no overlap
    if len(strides) != len(patch_sizes):
        raise ValueError(f"{len(strides)} strides for {len(patch_sizes)} patch sizes")
    for p, s in zip(patch_sizes, strides):
        if len(p) != 3 or len(s) != 3 or min(*p, *s) < 1:
            raise ValueError(f"patch {p} / stride {s}: expected three positive integers each")
        if any(si > pi for pi, si in zip(p, s)):
            raise ValueError(f"stride {s} > patch {p} leaves uncovered voxels")
    return list(patch_sizes), strides


def run_sense(**kwargs) -> ReconResult:
    """Reconstruct the frames of fn_ksp with regularizer `reg`.

    frames: absolute frame indices of fn_ksp to reconstruct. None (default): every
    frame from n_frames_discard on, the warm-up frames preprocess() records but keeps
    in the k-space (the approach to steady state); with include_warmup, every frame.
    The first frame reconstructed is recorded as meta['first_frame'].

    fn_b0map: an .h5 with a 'b0_map' (normally fn_ksp itself); when given, A models B0
    phase accrual (SENSE_B0), using fn_ksp's per-sample 'echo_times'. With
    r2star_map (1/s, EPI grid) as well, A also models R2* decay relative to
    t_ref_s, the nominal-TE echo time (SENSE_B0_R2star).

    lamb_ttv (wavelet-tv only): temporal TV weight. hp_weight: weight mu of the
    quadratic penalty (mu/2)||P x||^2 on temporal frequencies above
    hp_cutoff_hz (TemporalHighPass), relative to the curvature of the data term
    with A normalized to unit norm; needs volume_tr_s (default: fn_ksp's
    'volume_tr' attr). joint (wavelet-tv): reconstruct all frames together, with
    one data scale, even with no temporal term (implied by lamb_ttv/hp_weight).
    trace_every (wavelet-tv): evaluate the cost every this many PDHG iterations
    for ReconResult.trace (each evaluation costs one forward operator and one
    regularizer pass; the relative change is recorded every iteration).

    device: None (default) runs on the GPU when there is one and, if that runs out of
    memory, on the CPU (much slower). mom (mslr): "pogm", "fpgm" or "pgm"; None
    (default) tries them in that order on each device, falling back on running out
    of memory (each keeps less solver state). Give either to use only that one.
    sigma1A: spectral norm of A; measured by power iteration when None.
    noise_floor_values (mslr): one noise floor per scale to use instead of measuring
    them (recon.xslabs gives every slab the full volume's).

    Scaling (not undone on the output, which is not quantitative):
    - the k-space is divided by sqrt(noise_var), the post-preprocessing
      thermal-noise variance preprocess() records in fn_ksp; ~1 when
      whitening works, and skipped for files written before it was recorded
      (or with normalize_noise=False, which recon.studies.validate uses to
      compare against the unnormalized Julia reference).
    - mslr: A is divided by sigma1A (normalize_operator), so A is
      unit-norm like the unitary operator the lambda formula assumes.

    lambda_global (mslr): None (default): each scale's lambda is NOISE_FLOOR_MULTIPLIER
    times its Monte Carlo noise floor (regularizers.noise_floors: the top singular
    value unit k-space noise alone produces in a patch of A^H n, through this run's
    operator). A number instead scales the Ong & Lustig closed-form weights, which
    assume a unitary operator and unit-variance noise (1 = the paper's weighting).

    cycle_spin_seed (mslr): every prox shifts each local scale's patch grid by one
    random shift (cycle spinning, `MultiScaleLowRank`), seeded by this; on by
    default (seed 0). None keeps the grid fixed. patch_sizes/strides are then meant
    to be non-overlapping (stride = patch).

    unshrink (mslr, default on): after the solver, keep the singular vectors of the
    solution and refit its singular values to the data without the penalty
    (recon.unshrink; Mazumder, Hastie & Tibshirani, JMLR 2010, eq. 25), which undoes
    the soft threshold's shrinkage. X / X_recon are then the unshrunk solution, and
    X_recon_shrunk (and X_shrunk with several scales) the solver's own. If unshrink runs
    out of memory, the solver's solution is returned as X / X_recon instead (meta
    unshrink_error, unshrunk False) and no other device or solver is tried: the solve is
    not repeated. meta prox_shifts (also saved as the .h5's prox_shifts) is the patch grid
    of the last prox, so fn_init with niters=0 unshrinks a saved solution on that grid.

    fn_init (mslr): a recon .h5 of the same frames and scales to start from instead
    of A^H y, i.e. to run more iterations of an earlier result: its shrunk solution
    (X_shrunk, or X_recon_shrunk for one scale, or X if neither). PGM has no
    momentum, so a PGM continuation equals the longer run; FPGM/POGM restart their
    momentum.

    dc_chunk (mslr): when set, k-space stays in host memory and the data-consistency
    cost and gradient are computed this many frames at a time
    (`solvers.ChunkedDataFidelity`), instead of holding the series' k-space, the
    prediction A x and the residual on the device (three tensors of Nc / R times an
    image series each). Same result up to float summation order; the chunk size
    only trades copy calls against memory, since A is applied frame by frame either way.
    """

    kw = dict(kwargs)
    device, mom = kw.pop("device", None), kw.pop("mom", None)
    if device is not None:
        devices = [resolve_device(device)]
    else:
        devices = [torch.device("cuda")] if torch.cuda.is_available() else []
        devices.append(torch.device("cpu"))
    moms = [mom] if (mom is not None or kw.get("reg", "mslr") != "mslr") else ["pogm", "fpgm", "pgm"]
    measured = {}
    attempts = [(d, m) for d in devices for m in moms]
    for n, (dev, m) in enumerate(attempts):
        if "sigma1A" in measured and kw.get("sigma1A") is None:
            kw["sigma1A"] = measured["sigma1A"]  # no second power iteration
        try:
            return _run_sense_once(device=dev, mom=m, _measured=measured, **kw)
        except Exception as e:
            if not _out_of_memory(e) or n == len(attempts) - 1:
                raise
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            nxt = attempts[n + 1]
            print(f"  out of memory on {dev.type}" + (f" with mom={m}" if m else "")
                  + f": retrying on {nxt[0].type}" + (f" with mom={nxt[1]}" if nxt[1] else ""))
    raise AssertionError("unreachable")


def resolve_frames(fn_ksp: str, frames=None, include_warmup: bool = False) -> list[int]:
    """The absolute frame indices run_sense reconstructs: `frames` as given, else every
    frame from the file's n_frames_discard on (with include_warmup, every frame)."""
    with h5py.File(fn_ksp, "r") as f:
        nt = f["ksp_epi_zf"].shape[-1]
        n_warmup = int(f.attrs.get("n_frames_discard", 0))
    if frames is None:
        first = 0 if include_warmup else n_warmup
        if first >= nt:
            raise ValueError(f"{fn_ksp}: all {nt} frames are warm-up frames")
        if first:
            print(f"Skipping the {first} warm-up frame(s) (n_frames_discard); "
                  "include_warmup=True / --include-warmup keeps them")
        frames = range(first, nt)
    frames = list(frames)
    if not frames or not all(0 <= t < nt for t in frames):
        raise ValueError(f"frames {frames} not within the {nt} frames of {fn_ksp}")
    return frames


def _out_of_memory(e: BaseException) -> bool:
    """Whether e is torch (GPU or CPU) or numpy running out of memory."""
    return isinstance(e, (torch.OutOfMemoryError, MemoryError)) or (
        isinstance(e, RuntimeError) and "allocate" in str(e))


def _run_sense_once(
    *,
    fn_ksp: str,
    fn_smaps: str,
    reg: str = "mslr",
    frames: list[int] | None = None,
    include_warmup: bool = False,
    device: torch.device | str | None = None,
    fn_b0map: str | None = None,
    r2star_map: torch.Tensor | None = None,
    t_ref_s: float = 0.0,
    L_b0: int = 32,
    nbins_b0: int = 128,
    niters: int = 200,
    sigma1A: float | None = None,
    _measured: dict | None = None,
    # mslr (patch_sizes required; strides default to them)
    patch_sizes: list[tuple[int, int, int]] | None = None,
    strides: list[tuple[int, int, int]] | None = None,
    lambda_global: float | None = None,
    mom: str | None = None,
    conv_tol: float = 1e-5,
    cycle_spin_seed: int | None = 0,
    unshrink: bool = True,
    fn_init: str | None = None,
    dc_chunk: int | None = None,
    noise_floor_values: list[float] | None = None,
    normalize_operator: bool = True,
    normalize_noise: bool = True,
    # wavelet-tv
    lamb_l1: float = 0.005,
    lamb_tv: float = 0.005,
    wave: str = "db4",
    levels: int = 3,
    # none (CG)
    cg_tol: float = 1e-6,
    # temporal regularization
    lamb_ttv: float = 0.0,
    hp_weight: float = 0.0,
    hp_cutoff_hz: float = 0.15,
    volume_tr_s: float | None = None,
    joint: bool = False,
    trace_every: int = 5,
) -> ReconResult:
    if reg not in REGULARIZERS:
        raise ValueError(f"reg={reg!r}, expected one of {REGULARIZERS}")
    if dc_chunk is not None and reg != "mslr":
        raise ValueError("dc_chunk is only implemented for reg='mslr'")
    if lamb_ttv > 0 and reg != "wavelet-tv":
        raise ValueError("lamb_ttv (temporal TV) is only implemented for reg='wavelet-tv'")
    if r2star_map is not None and fn_b0map is None:
        raise ValueError("r2star_map requires fn_b0map (R2* is modeled on top of B0)")
    device = resolve_device(device)
    if reg == "mslr":
        patch_sizes, strides = _check_patches(patch_sizes, strides)

    print("Loading sensitivity maps...")
    smaps, smaps_chw = load_normalized_smaps(fn_smaps, device)
    print(f"  Sensitivity maps: {tuple(smaps.shape)}")
    Nx, Ny, Nz, Nvc = smaps.shape

    with h5py.File(fn_ksp, "r") as f:
        ksp_shape = f["ksp_epi_zf"].shape  # cheap metadata peek, no data read
        n_warmup = int(f.attrs.get("n_frames_discard", 0))
    assert ksp_shape == (Nx, Ny, Nz, Nvc, ksp_shape[-1]), (
        f"smaps shape {tuple(smaps.shape)} doesn't match k-space dims {ksp_shape[:4]}"
    )
    frames = resolve_frames(fn_ksp, frames, include_warmup)
    Nt = len(frames)

    omega = load_omega(fn_ksp, Nx, Ny, Nz, ksp_shape[-1], device)[..., frames]
    R = (Nx * Ny * Nz) / omega[:, :, :, 0].sum().item()
    print(f"Acceleration factor R ~ {R:.2f}")
    counts = omega.sum(dim=(0, 1, 2))
    assert torch.all(counts == counts[0]), "Frames have differing sample counts"

    print("Building encoding operator...")
    A = _build_operator(smaps_chw, omega, (Nx, Ny, Nz), frames, device, fn_ksp, fn_b0map,
                        r2star_map, t_ref_s, L_b0, nbins_b0)

    hp = _make_highpass(hp_weight, hp_cutoff_hz, volume_tr_s, fn_ksp, Nt, device)

    if sigma1A is None and (reg != "none" or hp is not None):
        print("  sigma1A not supplied -- measuring via power iteration...")
        x0 = torch.randn(Nx, Ny, Nz, dtype=torch.complex64, device=device)
        sigma1A = estimate_spectral_norm(A, x0)
        print(f"    sigma1A = {sigma1A:.6f}")
        if _measured is not None:  # kept for a retry after running out of memory
            _measured["sigma1A"] = sigma1A
        del x0

    print("Loading k-space (gathered per frame, never materializing the dense array)...")
    if dc_chunk is None:
        ksp = load_and_gather_ksp(fn_ksp, A, device, frames=frames)  # (K,Nc,Nt)
    else:  # host memory, (Nt,K,Nc): the data-consistency term takes it dc_chunk frames at a time
        ksp = load_and_gather_ksp_host(fn_ksp, A, device, frames=frames)
    with h5py.File(fn_ksp, "r") as f:
        noise_var = f.attrs.get("noise_var")
        whitened = f.attrs.get("whitened", True)
    if not whitened:
        print(
            "  WARNING: this k-space was not noise-whitened (no noise scan); the mslr "
            "lambda weights assume white unit-variance noise"
        )
    if not normalize_noise:
        print("  normalize_noise=False: k-space left unscaled")
    elif noise_var is None:
        print(
            "  no 'noise_var' recorded in the k-space file; assuming whitened unit-variance noise"
        )
    else:
        print(
            f"  thermal-noise variance {noise_var:.4f} (recorded by preprocessing) "
            f"-- dividing k-space by {np.sqrt(noise_var):.4f}"
        )
        # In place: a copy would not be page-locked (chunked) and, dense, would
        # briefly hold a second copy of the k-space series. The loaders return
        # a fresh tensor, so nothing else sees the old scale.
        ksp.div_(float(np.sqrt(noise_var)))
    if device.type == "cuda":
        torch.cuda.empty_cache()
        free_gb, total_gb = (x / 1e9 for x in torch.cuda.mem_get_info())
        print(f"  VRAM free after loading gathered k-space: {free_gb:.2f} / {total_gb:.2f} GB")

    del omega  # A holds the sampling pattern
    common = dict(R=R, sigma1A=float("nan") if sigma1A is None else sigma1A)
    frame_meta = dict(first_frame=frames[0], n_frames_discard=n_warmup)
    temporal = dict(hp_weight=hp_weight, hp_cutoff_hz=hp_cutoff_hz if hp else None,
                    volume_tr_s=volume_tr_s if hp else None, hp_keep=hp.keep if hp else None)
    if reg == "none":
        result = _solve_cg(A, ksp, (Nx, Ny, Nz, Nt), niters, cg_tol, common, hp, hp_weight,
                           sigma1A, temporal)
    elif reg == "wavelet-tv" and (joint or lamb_ttv > 0 or hp is not None):
        result = _solve_wavelet_tv_joint(
            A, ksp, (Nx, Ny, Nz, Nt), sigma1A, lamb_l1, lamb_tv, lamb_ttv, wave, levels,
            niters, hp, hp_weight, common, temporal, trace_every,
        )
    elif reg == "wavelet-tv":
        result = _solve_wavelet_tv(
            A, ksp, (Nx, Ny, Nz, Nt), sigma1A, lamb_l1, lamb_tv, wave, levels, niters, common,
            trace_every,
        )
    else:
        result = _run_mslr(A, ksp, (Nx, Ny, Nz, Nt), sigma1A, patch_sizes, strides,
                           lambda_global, mom, niters, conv_tol, normalize_operator, common, hp,
                           hp_weight, temporal, cycle_spin_seed, fn_init, dc_chunk, unshrink,
                           device, noise_floor_values)
    result.meta.update(frame_meta)
    return result


def _run_mslr(A, ksp, shape, sigma1A, patch_sizes, strides, lambda_global, mom, niters,
              conv_tol, normalize_operator, common, hp, hp_weight, temporal, cycle_spin_seed,
              fn_init, dc_chunk, unshrink, device, noise_floor_values=None) -> ReconResult:
    Nx, Ny, Nz, Nt = shape
    init_X, init_shifts = None, None
    if fn_init is not None:
        with h5py.File(fn_init, "r") as f:
            if "prox_shifts" in f:  # the grid of the run's last prox, for an unshrink-only rerun
                init_shifts = [tuple(int(v) for v in s) for s in f["prox_shifts"][()]]
            if "X_shrunk" in f:
                init_X = torch.from_numpy(f["X_shrunk"][()]).to(device)
            elif "X_recon_shrunk" in f and len(patch_sizes) == 1:
                init_X = torch.from_numpy(f["X_recon_shrunk"][()]).to(device)[..., None]
            else:
                init_X = torch.from_numpy(f["X"][()]).to(device)
        if tuple(init_X.shape) != (Nx, Ny, Nz, Nt, len(patch_sizes)):
            raise ValueError(
                f"{fn_init}: X has shape {tuple(init_X.shape)}, expected "
                f"{(Nx, Ny, Nz, Nt, len(patch_sizes))} (same frames and scales)"
            )
    return _solve_mslr(
        A,
        ksp,
        (Nx, Ny, Nz, Nt),
        sigma1A,
        patch_sizes,
        strides,
        lambda_global,
        mom,
        niters,
        conv_tol,
        normalize_operator,
        common,
        hp,
        hp_weight,
        temporal,
        cycle_spin_seed,
        init_X,
        dc_chunk,
        unshrink,
        init_shifts,
        noise_floor_values,
    )


def _solve_cg(
    A, ksp, shape, niters, tol, common, hp=None, hp_weight=0.0, sigma1A=None, temporal=None
) -> ReconResult:
    print(f"\nRunning CG-SENSE ({niters} iterations max, tol={tol})...")
    reg_normal = None
    if hp is not None:
        mu = hp_weight * sigma1A**2  # A is not normalized here; scale mu to match
        reg_normal = lambda x: mu * hp.apply(x)  # noqa: E731
    t_start = time.time()
    X, residuals = cg(A, ksp, shape, num_iter=niters, tol=tol, reg_normal=reg_normal,
                     progress=True)
    runtime_s = time.time() - t_start
    print(
        f"Done in {runtime_s:.1f} s ({len(residuals) - 1} iterations, final relative residual "
        f"{residuals[-1]:.3e})."
    )
    return ReconResult(
        X=X.unsqueeze(-1),
        X_recon=X,
        dc_costs=residuals,
        runtime_s=runtime_s,
        meta=dict(niters=niters, tol=tol, iterations_run=len(residuals) - 1,
                  converged=bool(residuals[-1] < tol), **(temporal or {})),
        trace={"rel_residual": np.asarray(residuals)},
        **common,
    )


def _solve_mslr(
    A,
    ksp,
    shape,
    sigma1A,
    patch_sizes,
    strides,
    lambda_global,
    mom,
    niters,
    conv_tol,
    normalize_operator,
    common,
    hp=None,
    hp_weight=0.0,
    temporal=None,
    cycle_spin_seed=None,
    init_X=None,
    dc_chunk=None,
    unshrink=False,
    init_shifts=None,
    noise_floor_values=None,
) -> ReconResult:
    blocks, op_scale = A.A, 1.0  # the unscaled per-frame operators, for the chunked path
    if normalize_operator:
        print(f"  Normalizing A by 1/sigma1A = 1/{sigma1A:.4f}")
        A = (1.0 / sigma1A) * A
        op_scale = 1.0 / sigma1A
        sigma1A = 1.0
    floors = None
    if lambda_global is None and noise_floor_values is not None:  # e.g. a slab: the full volume's
        if len(noise_floor_values) != len(patch_sizes):
            raise ValueError(
                f"{len(noise_floor_values)} noise floors for {len(patch_sizes)} scales")
        floors = [float(f) for f in noise_floor_values]
        print(f"  noise floors given {[round(f, 4) for f in floors]}; "
              f"lambda = {NOISE_FLOOR_MULTIPLIER:g} x floor")
    elif lambda_global is None:
        floors = noise_floors(blocks, op_scale, tuple(shape[:3]), patch_sizes)
        print(f"  Monte Carlo noise floors {[round(f, 4) for f in floors]}; "
              f"lambda = {NOISE_FLOOR_MULTIPLIER:g} x floor")
    g = MultiScaleLowRank(
        patch_sizes, strides, shape, 1.0 if lambda_global is None else lambda_global,
        cycle_spin_seed,
        lambdas=None if floors is None else [NOISE_FLOOR_MULTIPLIER * f for f in floors],
    )
    S = g.synthesis  # (Nx,Ny,Nz,Nt,Nscales) -> (Nx,Ny,Nz,Nt)
    Nscales = g.Nscales
    # f(X) = 0.5||A S X - y||^2 [+ (mu/2)||P S X||^2]; mu relative to ||A||^2, so
    # mu * sigma1A^2 once A is normalized (sigma1A = 1) or not.
    mu = hp_weight * sigma1A**2 if hp is not None else 0.0
    L = Nscales * (sigma1A**2 + mu)  # Lipschitz constant of grad f
    print(f"Regularization weights lambdas = {[round(lam, 6) for lam in g.lambdas]}")

    # PGM and POGM evaluate the cost of an iterate and, next iteration, the gradient
    # at that same iterate: the forward product A x (L FFTs per coil with B0) is
    # computed once. dc_cost leaves (X, X's version, x, A x) here and dc_grad takes
    # it, whether or not it matches, so A x is never held through the prox.
    forward = []

    if dc_chunk is None:

        def dc_cost(X):
            x = S.apply(X)
            Ax = A.apply(x)
            c = 0.5 * (Ax - ksp).norm().item() ** 2
            forward[:] = [(X, X._version, x, Ax)]
            return c + hp.cost(x, mu) if mu else c

        def dc_grad(X):
            hit = forward.pop() if forward else None
            if hit is not None and hit[0] is X and hit[1] == X._version:
                x, Ax = hit[2:]
            else:
                x = S.apply(X)
                Ax = A.apply(x)
            del hit
            r = A.adjoint(Ax - ksp)
            del Ax
            return S.adjoint(r + mu * hp.apply(x) if mu else r)

        def adjoint_data():
            return A.adjoint(ksp)

    else:
        # ksp is in host memory; the series' k-space, prediction and residual are never on the
        # device together. Cost and gradient come from the same pass over the frames, so the
        # one forward product per iteration is kept (the gradient, not A x, is what is held).
        dc = ChunkedDataFidelity(blocks, ksp, op_scale, dc_chunk)
        print(f"  data consistency: {dc_chunk} frame(s) of host k-space at a time")

        def _cost_and_grad(x):
            c, gx = dc.cost_and_grad(x)
            if mu:
                c += hp.cost(x, mu)
                gx += mu * hp.apply(x)
            return c, gx

        def dc_cost(X):
            c, gx = _cost_and_grad(S.apply(X))
            forward[:] = [(X, X._version, gx)]
            return c

        def dc_grad(X):
            hit = forward.pop() if forward else None
            if hit is not None and hit[0] is X and hit[1] == X._version:
                gx = hit[2]
            else:
                gx = _cost_and_grad(S.apply(X))[1]
            del hit
            return S.adjoint(gx)

        def adjoint_data():
            return dc.adjoint_data(
                torch.empty(shape, dtype=torch.complex64, device=blocks[0].smaps.device)
            )

    print("Initializing X0...")
    X0 = init_X if init_X is not None else S.adjoint(adjoint_data() / Nscales)
    g.last_cost = g.cost(X0)

    dc_costs, reg_costs, restarts, rel_changes = [], [], [], []

    def logger(it, xk, yk, is_restart, fcostnew, rel_change):
        dc_costs.append(fcostnew)
        reg_costs.append(g.last_cost)
        restarts.append(is_restart)
        rel_changes.append(rel_change)

    print(
        f"\nIteratively reconstructing ({niters} iterations, {Nscales} scale(s), "
        f"mom={mom}, conv_tol={conv_tol})..."
    )
    t_start = time.time()
    X, _ = pogm_restart(
        X0, dc_cost, dc_grad, L, mom=mom, niter=niters, g_prox=g.prox, fun=logger, conv_tol=conv_tol,
        progress=True,
    )
    runtime_s = time.time() - t_start
    forward.clear()  # the solver's cached A x / gradient: an image series unshrink does not use
    if X.is_cuda:
        torch.cuda.empty_cache()
    X_recon = S.apply(X)
    print(f"Wall-clock: {runtime_s:.1f} s, {runtime_s / max(len(dc_costs) - 1, 1):.2f} s/iter")
    if niters == 0 and init_shifts is not None:
        g.last_shifts = init_shifts  # no prox ran: unshrink on the grid the init run ended on
    prox_shifts = [list(s) for s in getattr(g, "last_shifts", [(0, 0, 0)] * Nscales)]
    shrunk, unshrink_meta = {}, {}
    if unshrink:
        if any(s != p for s, p in zip(g.strides, g.patch_sizes)):
            print("  unshrink: overlapping patches are averaged, so their ranks are not exact; "
                  "the refit is approximate")
        print("Unshrinking: refitting the kept singular values to the data (recon.unshrink)...")
        t_u = time.time()
        try:
            X_u, unshrink_meta = unshrink_svs(X, g, dc_grad)
        except Exception as e:
            # Keep the finished solve: an error raised from here would send run_sense's
            # out-of-memory fallback back to the start of the solve on the next device.
            if not _out_of_memory(e):
                raise
            X_u = None
            if X.is_cuda:
                torch.cuda.empty_cache()
            unshrink_meta = dict(unshrink_error=f"out of memory: {str(e).splitlines()[0][:200]}")
            print("  WARNING: unshrink ran out of memory; keeping the solver's (shrunk) solution. "
                  "Unshrink it later with --init <this recon's .h5> --niter 0 (the same grid).")
        if X_u is not None:
            unshrink_meta["unshrink_s"] = time.time() - t_u
            unshrink_meta["dc_cost_shrunk"] = dc_cost(X)
            unshrink_meta["dc_cost_unshrunk"] = dc_cost(X_u)
            forward.clear()
            print(f"  {unshrink_meta['unshrink_iterations']} CG iterations, "
                  f"{unshrink_meta['unshrink_s']:.1f} s; singular values x "
                  f"{[round(r, 3) for r in unshrink_meta['unshrink_sv_ratio']]}; data cost "
                  f"{unshrink_meta['dc_cost_shrunk']:.4g} -> "
                  f"{unshrink_meta['dc_cost_unshrunk']:.4g}")
            shrunk = dict(X_recon_shrunk=X_recon, X_shrunk=X if Nscales > 1 else None)
            X, X_recon = X_u, S.apply(X_u)

    return ReconResult(
        X=X,
        X_recon=X_recon,
        dc_costs=dc_costs,
        reg_costs=reg_costs,
        restarts=restarts,
        rel_changes=rel_changes,
        L=L,
        lambdas=g.lambdas,
        runtime_s=runtime_s,
        meta=dict(
            niters=niters,
            mom=mom,
            conv_tol=conv_tol,
            iterations_run=len(dc_costs) - 1,
            converged=len(dc_costs) - 1 < niters,
            lambda_global=lambda_global,
            lambda_rule="noise floor" if floors else "Ong-Lustig",
            noise_floors=floors,
            noise_floor_multiplier=NOISE_FLOOR_MULTIPLIER if floors else None,
            patch_sizes=g.patch_sizes,
            strides=g.strides,
            normalize_operator=normalize_operator,
            cycle_spin_seed=cycle_spin_seed,
            dc_chunk=dc_chunk,
            unshrink=bool(unshrink),
            unshrunk=bool(shrunk),
            prox_shifts=prox_shifts,
            **unshrink_meta,
            **(temporal or {}),
        ),
        **shrunk,
        **common,
    )


def _solve_wavelet_tv(
    A, ksp, shape, sigma1A, lamb_l1, lamb_tv, wave, levels, niters, common, trace_every=5
) -> ReconResult:
    """Frame by frame. The operator is normalized to unit spectral norm and
    each frame's data to O(1) (its 99th-percentile magnitude), so lamb_l1/
    lamb_tv mean the same thing on every dataset; both scalings are undone on
    the returned image."""
    Nx, Ny, Nz, Nt = shape
    g = WaveletTV((Nx, Ny, Nz), lamb_l1, lamb_tv, wave=wave, levels=levels)
    X = torch.zeros(shape, dtype=torch.complex64, device=ksp.device)
    dc_costs, reg_costs, traces = [], [], []
    print(
        f"\nReconstructing {Nt} frame(s) with L1-wavelet + TV (lamb_l1={lamb_l1}, "
        f"lamb_tv={lamb_tv}, {niters} PDHG iterations, operator normalized by 1/{sigma1A:.4f})..."
    )
    t_start = time.time()
    for it in range(Nt):
        t_frame = time.time()
        A_t = (1.0 / sigma1A) * A.A[it]
        y = ksp[:, :, it]
        # numpy, not torch.quantile, which rejects inputs over ~16M elements
        scale = 1.0 / float(np.percentile(y[y != 0].abs().cpu().numpy(), 99))
        y_s = y * scale

        def dc_grad(x, A_t=A_t, y_s=y_s):
            return A_t.adjoint(A_t.apply(x) - y_s)

        x0 = torch.zeros(Nx, Ny, Nz, dtype=torch.complex64, device=ksp.device)

        def trace_fun(x, A_t=A_t, y_s=y_s):
            return dict(dc_cost=0.5 * (A_t.apply(x) - y_s).norm().item() ** 2, reg_cost=g.cost(x))

        x, tr = pdhg(dc_grad, 1.0, g.h_prox, g.G, g.G_norm_squared, x0, niter=niters,
                     trace_fun=trace_fun, trace_every=trace_every,
                     progress=f"frame {it + 1}/{Nt}")
        traces.append(tr)
        dc_costs.append(0.5 * (A_t.apply(x) - y_s).norm().item() ** 2)
        reg_costs.append(g.cost(x))
        X[..., it] = x / scale / sigma1A
        tqdm.write(f"  frame {it + 1}/{Nt} done in {time.time() - t_frame:.1f}s")
    runtime_s = time.time() - t_start
    print(f"Wall-clock: {runtime_s:.1f}s ({runtime_s / Nt:.1f}s/frame)")
    return ReconResult(
        X=X.unsqueeze(-1),
        X_recon=X,
        dc_costs=dc_costs,
        reg_costs=reg_costs,
        lambdas=[lamb_l1, lamb_tv],
        runtime_s=runtime_s,
        meta=dict(niters=niters, iterations_run=niters, wave=wave, levels=levels,
                  trace_every=trace_every),
        trace=({k: traces[0][k] if k == "iter" else np.stack([t[k] for t in traces])
               for k in traces[0]} if traces else {}),
        **common,
    )


def _solve_wavelet_tv_joint(
    A, ksp, shape, sigma1A, lamb_l1, lamb_tv, lamb_ttv, wave, levels, niters, hp, hp_weight,
    common, temporal, trace_every=5,
) -> ReconResult:
    """All frames at once: min_x 0.5||A x - y||^2 [+ (mu/2)||P x||^2] +
    SpatioTemporalWaveletTV(x), by PDHG. Same normalization as the per-frame
    solver (unit-norm operator, data scaled to O(1) by its 99th-percentile
    magnitude), but with one scale for all frames, as a temporal term needs:
    per-frame scales would themselves vary in time. With lamb_ttv = mu = 0 it
    differs from the per-frame solver only by that scale."""
    Nx, Ny, Nz, Nt = shape
    mu = hp_weight if hp is not None else 0.0
    g = SpatioTemporalWaveletTV(shape, lamb_l1, lamb_tv, lamb_ttv, wave=wave, levels=levels,
                                hp=hp, hp_weight=mu)  # the penalty is a dual block of g
    A_n = (1.0 / sigma1A) * A
    yv = ksp[ksp != 0].abs()
    # numpy, not torch.quantile, which rejects inputs over ~16M elements
    scale = 1.0 / float(np.percentile(yv[:: max(1, yv.numel() // 10_000_000)].cpu().numpy(), 99))
    y_s = ksp * scale

    def dc_grad(x):
        return A_n.adjoint(A_n.apply(x) - y_s)

    print(
        f"\nReconstructing {Nt} frames jointly with L1-wavelet + TV (lamb_l1={lamb_l1}, "
        f"lamb_tv={lamb_tv}, lamb_ttv={lamb_ttv}, hp_weight={mu}), {niters} PDHG iterations, "
        f"operator normalized by 1/{sigma1A:.4f}..."
    )
    t_start = time.time()
    x0 = torch.zeros(shape, dtype=torch.complex64, device=ksp.device)
    def trace_fun(x):
        return dict(dc_cost=0.5 * (A_n.apply(x) - y_s).norm().item() ** 2, reg_cost=g.cost(x))

    x, trace = pdhg(dc_grad, 1.0, g.h_prox, g.G, g.G_norm_squared, x0, niter=niters,
                    prox_g=g.f_prox, trace_fun=trace_fun, trace_every=trace_every,
                    progress=True)
    runtime_s = time.time() - t_start
    dc = 0.5 * (A_n.apply(x) - y_s).norm().item() ** 2
    reg = g.cost(x)  # includes the high-pass penalty
    X = x / scale / sigma1A
    print(f"Wall-clock: {runtime_s:.1f}s ({runtime_s / Nt:.1f}s/frame)")
    return ReconResult(
        X=X.unsqueeze(-1),
        X_recon=X,
        dc_costs=[dc],
        reg_costs=[reg],
        lambdas=[lamb_l1, lamb_tv, lamb_ttv],
        runtime_s=runtime_s,
        meta=dict(niters=niters, iterations_run=niters, wave=wave, levels=levels, joint=True,
                  lamb_ttv=lamb_ttv, trace_every=trace_every, data_scale=scale, **temporal),
        trace=trace,
        **common,
    )



# help(run_sense) shows the options, not **kwargs
run_sense.__signature__ = inspect.signature(_run_sense_once).replace(
    parameters=[p for p in inspect.signature(_run_sense_once).parameters.values()
                if p.name != "_measured"],
    return_annotation=ReconResult,
)

# ---------------------------------------------------------------- command line


def main(
    datdir: str,
    seqname: str,
    reg: str,
    *,
    B0: bool = False,
    fn_b0map: str | None = None,
    R2star: bool = False,
    tag: str | None = None,
    x_slabs: int | None = None,
    x_margin: int | None = None,
    fn_pre: str | None = None,
    fn_out: str | None = None,
    **kwargs,
) -> str:
    """Reconstruct <datdir>/recon/<seqname>_preprocessed.h5 and save the
    result to <datdir>/recon/sense_<reg>[_b0|_b0r2star][_<tag>]/ (tag keeps
    differently configured runs apart). kwargs go to run_sense, which falls back to less
    memory-hungry settings when one runs out of memory (see its docstring).
    x_slabs: solve that many overlapping x-slabs, x_margin voxels of overlap on each
    side, in separate processes, and join them (recon.xslabs.run_x_slabs).
    fn_pre / fn_out: another input file / output path (without extension) than the
    ones named from datdir and seqname (recon.xslabs uses them for its slabs).
    Returns the output path without extension."""
    B0 = B0 or fn_b0map is not None
    if R2star and not B0:
        raise ValueError("R2star correction requires B0 correction")
    fn_pre = fn_pre or preprocessed_path(datdir, seqname)
    fn_out = fn_out or output_path(datdir, seqname, reg, B0, R2star, tag, kwargs.get("frames"))
    if x_slabs:
        from recon.xslabs import run_x_slabs

        return run_x_slabs(fn_pre, fn_out, reg, x_slabs, x_margin, B0=B0, fn_b0map=fn_b0map,
                           R2star=R2star, seqname=seqname, **kwargs)
    if B0 and fn_b0map is None:
        fn_b0map = fn_pre
    device = resolve_device(kwargs.get("device"))

    fov = read_fov(fn_pre)
    with h5py.File(fn_pre, "r") as f:
        volume_tr = f.attrs.get("volume_tr")
        if R2star:
            r2_key = "r2star_map" if "r2star_map" in f else "r2star"  # older files: r2star
            if r2_key not in f:
                raise ValueError(f"{fn_pre} has no R2* map (was estimate_r2star=False?)")
            t_ref_s = float(f.attrs["t_ref_s"])
            r2 = f[r2_key][()]
            print(f"R2* map from preprocessing (TE_nominal={t_ref_s * 1000:.3f} ms)")
            kwargs.update(r2star_map=torch.from_numpy(r2).to(device), t_ref_s=t_ref_s)

    result = run_sense(fn_ksp=fn_pre, fn_smaps=fn_pre, reg=reg, fn_b0map=fn_b0map, **kwargs)
    save_outputs(fn_out, result, fov, volume_tr, seqname=seqname, reg=reg, B0=B0, R2star=R2star,
                 L_b0=kwargs.get("L_b0", 32))
    # Hand the memory back for a next solve in this process: no tensor outlives a solve but
    # the scatter buffers, but PyTorch keeps the freed blocks cached, and a second slab solved
    # in one process (20261117vis, 2026-12-05) ran out of memory with 22 GB cached and unused.
    del result
    release_scratch()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return fn_out


def preprocessed_path(datdir: str, seqname: str) -> str:
    return os.path.join(datdir, "recon", f"{seqname}_preprocessed.h5")


def output_path(datdir, seqname, reg, B0=False, R2star=False, tag=None, frames=None) -> str:
    """<datdir>/recon/sense_<reg>[_b0|_b0r2star][_<tag>]/<seqname>_recon[_frames...], no
    extension; the directory is created."""
    suffix = "_b0r2star" if R2star else ("_b0" if B0 else "")
    out_dir = os.path.join(datdir, "recon", f"sense_{reg}{suffix}" + (f"_{tag}" if tag else ""))
    os.makedirs(out_dir, exist_ok=True)
    frame_tag = "" if frames is None else "_frames" + _format_frames(frames)
    return os.path.join(out_dir, f"{seqname}_recon{frame_tag}")


def save_outputs(fn_out, result, fov, volume_tr, *, seqname, reg, B0, R2star, L_b0=32,
                 **extra_attrs) -> None:
    """save_result with the settings main records in the .json."""
    save_result(
        fn_out,
        result,
        fov=fov,
        seqname=seqname,
        reg=reg,
        b0_corrected=B0,
        r2star_corrected=R2star,
        L_b0=L_b0 if B0 else None,
        **({} if volume_tr is None else {"volume_tr": float(volume_tr)}),
        **extra_attrs,
    )


def _parse_frames(text: str) -> list[int]:
    """'0,2,5' or '0-9' or '0-4,10' -> list of frame indices."""
    frames = []
    if not re.fullmatch(r"\d+(-\d+)?(,\d+(-\d+)?)*", text):
        raise ValueError(f"frames {text!r}: expected e.g. 0,2,5 or 0-9")
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        frames += list(range(int(lo), int(hi) + 1)) if hi else [int(lo)]
    return frames


def _format_frames(frames: list[int]) -> str:
    """Inverse of _parse_frames, compact: [0..9] -> '0-9', [0, 2] -> '0,2'."""
    if len(frames) > 1 and list(frames) == list(range(frames[0], frames[-1] + 1)):
        return f"{frames[0]}-{frames[-1]}"
    return ",".join(map(str, frames))


def _parse_patches(patches, strides, shape):
    """--patch/--stride values -> (patch_sizes, strides). 'full' = whole volume.
    A patch without a matching --stride gets stride = patch (no overlap)."""

    def parse(v):
        if v == ["full"]:
            return tuple(shape)
        if len(v) != 3 or not all(n.isdigit() for n in v):
            raise ValueError(f"{' '.join(v)!r}: expected three integers or 'full'")
        return tuple(int(n) for n in v)

    patch_sizes = [parse(p) for p in patches]
    strides = [parse(s) for s in (strides or [])]
    strides += patch_sizes[len(strides) :]
    return patch_sizes, strides


def _cli() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("datdir")
    p.add_argument("seqname")
    p.add_argument("--reg", choices=REGULARIZERS, required=True)
    p.add_argument("--B0", action="store_true", help="model B0 phase accrual (b0_map)")
    p.add_argument(
        "--b0map", default=None,
        help=".h5 with a 'b0_map' to use instead of the preprocessed one (implies --B0)",
    )
    p.add_argument("--R2star", action="store_true", help="also model R2* decay (needs --B0)")
    p.add_argument("--L", type=int, default=32, dest="L_b0", help="B0 time segments")
    p.add_argument("--nbins", type=int, default=128, dest="nbins_b0", help="B0 histogram bins")
    p.add_argument(
        "--niter",
        type=int,
        default=None,
        help="iterations (default: none 150, mslr 200, wavelet-tv 100); mslr: 0 with --init "
             "only unshrinks the --init file's solution",
    )
    p.add_argument("--frames", default=None,
                   help="frame indices, e.g. 0,1,2 or 0-9 (default: all but the warm-up frames)")
    p.add_argument("--include-warmup", action="store_true",
                   help="also reconstruct the n_frames_discard warm-up frames (default: skip them)")
    p.add_argument("--device", default=None,
                   help="default: cuda if available, and cpu if that runs out of memory")
    lr = p.add_argument_group("mslr")
    lr.add_argument(
        "--patch",
        nargs="+",
        action="append",
        metavar="N",
        help="patch size 'NX NY NZ' or 'full'; repeat for more scales (default 6 6 6)",
    )
    lr.add_argument(
        "--stride",
        nargs="+",
        action="append",
        metavar="N",
        help="stride per --patch, same format (default: the patch size, no overlap)",
    )
    lr.add_argument(
        "--lambda-global", type=float, default=None,
        help="scale the Ong & Lustig closed-form weights instead (default: lambda = "
        f"{NOISE_FLOOR_MULTIPLIER:g} x each scale's Monte Carlo noise floor)"
    )
    lr.add_argument(
        "--cycle-spin",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="shift every local patch grid by one random shift each iteration",
    )
    lr.add_argument("--cycle-spin-seed", type=int, default=0,
                    help="seed of the shifts; give a new one when continuing with --init")
    lr.add_argument(
        "--unshrink",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="refit the kept singular values without the penalty after the solve (recon.unshrink); "
        "the shrunk image is saved too, as X_recon_shrunk",
    )
    lr.add_argument(
        "--init",
        default=None,
        metavar="RECON.h5",
        help="start from this recon's X (same frames/scales) to continue it",
    )
    lr.add_argument(
        "--dc-chunk",
        type=int,
        default=None,
        metavar="FRAMES",
        help="keep k-space in host memory and compute the data-consistency cost and gradient "
        "this many frames at a time (saves ~3 k-space series of GPU memory)",
    )
    lr.add_argument("--mom", choices=["pogm", "fpgm", "pgm"], default=None,
                    help="gradient method, from fastest converging to least memory (default: "
                    "pogm, then fpgm, then pgm if one runs out of memory)")
    lr.add_argument("--conv-tol", type=float, default=1e-5, help="<= 0 disables early stopping")
    wt = p.add_argument_group("wavelet-tv")
    wt.add_argument("--lamb-l1", type=float, default=0.005, help="wavelet l1 weight")
    wt.add_argument("--lamb-tv", type=float, default=0.005, help="spatial TV weight")
    wt.add_argument("--wave", default="db4", help="wavelet (PyWavelets name)")
    wt.add_argument("--levels", type=int, default=3, help="wavelet levels")
    wt.add_argument("--lamb-ttv", type=float, default=0.0, help="temporal TV weight (joint)")
    wt.add_argument("--joint", action="store_true", help="joint solver without a temporal term")
    tp = p.add_argument_group("temporal (any reg)")
    tp.add_argument("--hp-weight", type=float, default=0.0,
                    help="weight of the quadratic penalty on temporal frequencies > --hp-cutoff")
    tp.add_argument("--hp-cutoff", type=float, default=0.15, help="Hz (default 0.15)")
    tp.add_argument("--volume-tr", type=float, default=None,
                    help="s; default: the k-space file's 'volume_tr' attr")
    p.add_argument("--trace-every", type=int, default=5,
                   help="wavelet-tv: evaluate the cost every N PDHG iterations (default 5)")
    p.add_argument("--tag", default=None, help="suffix for the output directory")
    p.add_argument("--sigma1A", type=float, default=None,
                   help="spectral norm of A, if known (skips the power iteration)")
    xs = p.add_argument_group("x-slabs (none, mslr)")
    xs.add_argument("--x-slabs", type=int, default=None, metavar="N",
                    help="solve N overlapping slabs along x (the fully sampled readout) in "
                    "separate processes and join them: for series that do not fit in memory")
    xs.add_argument("--x-margin", type=int, default=None, metavar="VOXELS",
                    help="overlap on each side of a slab's kept range, discarded at the join "
                    "(default: mslr two patch widths, none 0)")
    xs.add_argument("--keep-x-slabs", action="store_true",
                    help="keep the slab inputs and solutions after the join")
    lr.add_argument("--noise-floor", type=float, nargs="+", default=None, metavar="F",
                    help="noise floor per scale instead of measuring it (lambda = "
                    f"{NOISE_FLOOR_MULTIPLIER:g} x floor; --x-slabs passes the full volume's)")
    a = p.parse_args()
    if a.R2star and not (a.B0 or a.b0map):
        p.error("--R2star requires --B0")
    for group, group_reg in ((lr, "mslr"), (wt, "wavelet-tv")):
        for action in group._group_actions:
            if a.reg != group_reg and getattr(a, action.dest) != action.default:
                p.error(f"{action.option_strings[0]} only applies to --reg {group_reg}")
    if (a.x_margin is not None or a.keep_x_slabs) and not a.x_slabs:
        p.error("--x-margin / --keep-x-slabs need --x-slabs")
    if a.x_slabs and a.reg == "wavelet-tv":
        p.error("--x-slabs: wavelet-tv couples x over tens of voxels; use none or mslr")
    fn_pre = os.path.join(a.datdir, "recon", f"{a.seqname}_preprocessed.h5")
    if not os.path.exists(fn_pre):
        p.error(f"{fn_pre} not found (preprocess writes it; see recon/README.md's Inputs)")
    try:
        frames = _parse_frames(a.frames) if a.frames else None
    except ValueError as e:
        p.error(str(e))

    kwargs = dict(
        device=a.device,
        L_b0=a.L_b0,
        nbins_b0=a.nbins_b0,
        niters=(a.niter if a.niter is not None  # --niter 0: no iterations (unshrink an --init)
                else {"none": 150, "mslr": 200, "wavelet-tv": 100}[a.reg]),
        frames=frames,
        include_warmup=a.include_warmup,
        sigma1A=a.sigma1A,
        hp_weight=a.hp_weight,
        hp_cutoff_hz=a.hp_cutoff,
        volume_tr_s=a.volume_tr,
        trace_every=a.trace_every,
    )
    if a.reg == "mslr":
        with h5py.File(fn_pre, "r") as f:
            shape = f["ksp_epi_zf"].shape[:3]
        try:
            patch_sizes, strides = _check_patches(
                *_parse_patches(a.patch or [["6", "6", "6"]], a.stride, shape))
        except ValueError as e:
            p.error(str(e))
        kwargs.update(
            patch_sizes=patch_sizes,
            strides=strides,
            lambda_global=a.lambda_global,
            mom=a.mom,
            conv_tol=a.conv_tol,
            cycle_spin_seed=a.cycle_spin_seed if a.cycle_spin else None,
            unshrink=a.unshrink,
            fn_init=a.init,
            dc_chunk=a.dc_chunk,
            noise_floor_values=a.noise_floor,
        )
    elif a.reg == "wavelet-tv":
        kwargs.update(lamb_l1=a.lamb_l1, lamb_tv=a.lamb_tv, wave=a.wave, levels=a.levels,
                      lamb_ttv=a.lamb_ttv, joint=a.joint)
    main(
        a.datdir,
        a.seqname,
        a.reg,
        B0=a.B0,
        fn_b0map=a.b0map,
        R2star=a.R2star,
        tag=a.tag,
        x_slabs=a.x_slabs,
        x_margin=a.x_margin,
        **({"keep_x_slabs": True} if a.keep_x_slabs else {}),
        **kwargs,
    )


if __name__ == "__main__":
    _cli()
