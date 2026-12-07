"""Reconstruct a series in overlapping slabs along x, each in its own process, and join them.

Why x: in 3D-EPI the readout (kx) is fully sampled in every frame; only (ky, kz) are
undersampled, with the same pattern at every kx. After an inverse FFT along kx (exact,
since kx is complete) every factor of the encoding operator is local to one x position:
coil sensitivities, B0 phase / R2* decay (per voxel, per echo time), and the FFT and
mask over (y, z). So the data at x depend only on the image at x, the data-consistency
term is a sum over x, and a slab of x positions is exactly the same problem as that
range of the full volume (`test_slab_data_term_is_exact`). The same separation along the fully
sampled readout is how Lustig, Donoho & Pauly ran their 3D Cartesian compressed-sensing
reconstructions ("Sparse MRI", Magn Reson Med 2007;58:1182-1195, doi:10.1002/mrm.21391: a 1D
Fourier transform along the readout "effectively creates ... separable ... 2D reconstructions");
their penalty acted within each plane, so their split was exact. Here the patches are 3D, hence
the margins below.

What is not separable is the regularizer: a local low-rank patch spans several x
positions, so neighbors couple across a cut whenever a patch straddles it (with cycle
spinning, every iteration somewhere). Each slab is therefore solved with `margin` extra
voxels on each side, discarded at the join; it starts on a multiple of the patch width, so
its patch grid is the full volume's, shift for shift (same cycle-spin seed); and every slab
gets the full volume's spectral norm (step size) and noise floors (lambda). The slabs then
solve the full volume's problem except for patches that reach past a slab's edge, where
the slab sees mirrored voxels instead of its neighbors'. Measured on synthetic data
(tests/test_recon_xslabs.py; 4^3 patches, cycle spinning, PGM 60 iterations, the same
lambda and step size), difference from the whole-volume solve, worst x position:

    margin 0: 5-11% (at the cut)   1 patch: 0.2-1.4%   2 patches (default): 0.01-0.08%
    3 patches: 1e-6 (float precision)

and with the slab start off the patch grid, 8-18% throughout the slab (a different
tiling, not a cut effect). Only methods whose
coupling along x is local are allowed: `none` (CG, exact with no margin) and `mslr`
with local patches (a whole-volume `full` patch couples every x). Wavelet-TV's coarse
wavelets span tens of voxels (and wrap periodically), so it is not offered.

Each slab runs in a fresh process (`python -m recon.xslabs solve SPEC`): run in one
process after another solve, a slab ran out of GPU memory both times it was tried
(20261117vis, 2026-12-04/05), and the full volume's spectral norm and floors are
measured in a process of their own too. A rerun skips slabs (and the measurement)
already done, as long as the settings match.

    run_x_slabs(fn_pre, fn_out, reg, n_slabs, margin, **run_sense_kwargs)

writes <fn_out>.h5 / .nii.gz / .json like an ordinary recon (the joined images,
each slab's cost trace under trace/<slab>_*), working in <fn_out>_xslabs/, removed
after the join unless keep_x_slabs.
"""

import json
import os
import shutil
import subprocess
import sys
import time

import h5py
import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGE_KEYS = ("X_recon", "X", "X_recon_shrunk", "X_shrunk")


def slab_ranges(nx: int, n_slabs: int, margin: int, align: int = 1
                ) -> list[tuple[int, int, int, int]]:
    """(x0, x1, k0, k1) per slab: solve x0:x1, keep k0:k1. The kept ranges tile 0:nx in
    near-equal parts; each solved range adds at least `margin` voxels on both sides, within
    0:nx, and starts on a multiple of `align` (the patch width: a slab's patch grid then
    coincides with the full volume's, shift for shift)."""
    if not 1 <= n_slabs <= nx:
        raise ValueError(f"n_slabs={n_slabs} for {nx} x positions")
    if margin < 0 or align < 1:
        raise ValueError(f"margin={margin}, align={align}")
    cuts = [round(i * nx / n_slabs) for i in range(n_slabs + 1)]
    return [(max(0, k0 - margin) // align * align, min(nx, k1 + margin), k0, k1)
            for k0, k1 in zip(cuts, cuts[1:])]


def _cdft_x(a: np.ndarray, inverse: bool) -> np.ndarray:
    """Centered orthonormal (i)DFT along axis 0, the convention of recon.operators.SENSE."""
    f = np.fft.ifft if inverse else np.fft.fft
    return np.fft.fftshift(f(np.fft.ifftshift(a, axes=0), axis=0, norm="ortho"), axes=0)


def write_slab(fn_pre: str, fn_out: str, x0: int, x1: int) -> str:
    """The x0:x1 slab of a preprocessed file: k-space by iDFT along kx, crop, DFT at the
    slab's width (exact: kx is fully sampled); smaps, R2* and B0 maps cropped (B0 first
    clipped with the full map's range, and marked so recon does not clip it again);
    sampling masks, echo times and every attribute copied (fov scaled along x)."""
    from recon.operators import clip_b0_outliers

    if os.path.exists(fn_out):
        return fn_out
    w = x1 - x0
    with h5py.File(fn_pre, "r") as f, h5py.File(fn_out + ".part", "w") as g:
        K = f["ksp_epi_zf"]
        Nx, Ny, Nz, Nc, Nt = K.shape
        for k, v in f.attrs.items():
            g.attrs[k] = v
        if "fov" in f.attrs:
            fov = np.array(f.attrs["fov"], dtype=float)
            fov[0] *= w / Nx
            g.attrs["fov"] = fov
        g.attrs["x_slab"] = [x0, x1]
        g.attrs["x_slab_of"] = os.path.abspath(fn_pre)
        for n in ("omegas", "omega", "echo_times"):
            if n in f:
                g.create_dataset(n, data=f[n][()])
        for n in ("smaps", "r2star_map", "r2star"):
            if n in f:
                g.create_dataset(n, data=f[n][x0:x1])
        b0_key = next((k for k in ("b0_map", "b0map_hz") if k in f), None)
        if b0_key is not None:
            b0 = clip_b0_outliers(torch.from_numpy(f[b0_key][()].astype(np.float32))).numpy()
            g.create_dataset(b0_key, data=b0[x0:x1])
            g.attrs["b0_map_clipped"] = True
        d = g.create_dataset("ksp_epi_zf", (w, Ny, Nz, Nc, Nt), np.complex64,
                             chunks=(w, Ny, Nz, Nc, 1))
        for t in range(Nt):
            d[..., t] = _cdft_x(_cdft_x(K[..., t], True)[x0:x1], False).astype(np.complex64)
    os.replace(fn_out + ".part", fn_out)
    print(f"Wrote {fn_out} (x {x0}:{x1} of {Nx})", flush=True)
    return fn_out


def measure_full(fn_pre: str, reg: str, frames=None, include_warmup=False, B0=False,
                 fn_b0map=None, R2star=False, L_b0=32, nbins_b0=128, device=None,
                 sigma1A=None, patch_sizes=None, lambda_global=None, hp_weight=0.0,
                 noise_floor_values=None,
                 **_ignored) -> dict:
    """The full volume's spectral norm sigma1A (unless given) and, for mslr with the
    noise-floor lambda rule, its noise floor per scale: what every slab is given."""
    from recon.regularizers import noise_floors
    from recon.sense import _build_operator, resolve_frames
    from recon.utils import (
        estimate_spectral_norm,
        load_normalized_smaps,
        load_omega,
        resolve_device,
    )

    device = resolve_device(device)
    frames = resolve_frames(fn_pre, frames, include_warmup)
    _, smaps_chw = load_normalized_smaps(fn_pre, device)
    with h5py.File(fn_pre, "r") as f:
        Nx, Ny, Nz, _, Nt = f["ksp_epi_zf"].shape
        r2, t_ref = None, 0.0
        if R2star:
            r2 = torch.from_numpy(f["r2star_map" if "r2star_map" in f else "r2star"][()]).to(device)
            t_ref = float(f.attrs["t_ref_s"])
    omega = load_omega(fn_pre, Nx, Ny, Nz, Nt, device)[..., frames]
    A = _build_operator(smaps_chw, omega, (Nx, Ny, Nz), frames, device, fn_pre,
                        (fn_b0map or fn_pre) if B0 else None, r2, t_ref, L_b0, nbins_b0)
    out = {}
    if sigma1A is None and (reg != "none" or hp_weight):
        sigma1A = estimate_spectral_norm(A, torch.randn(Nx, Ny, Nz, dtype=torch.complex64,
                                                        device=device))
    out["sigma1A"] = sigma1A
    if reg == "mslr" and lambda_global is None and noise_floor_values is None:
        scale = 1.0 / sigma1A
        out["noise_floors"] = [float(v) for v in noise_floors(
            A.A, scale, (Nx, Ny, Nz), [tuple(p) for p in patch_sizes])]
    print(f"full volume: {out}", flush=True)
    return out


def _settings_key(d: dict) -> str:
    return json.dumps(d, sort_keys=True, default=str)


def _run_worker(cmd: str, spec_file: str) -> None:
    """python -m recon.xslabs <cmd> <spec> in a fresh process (output to this one's)."""
    r = subprocess.run([sys.executable, "-u", "-m", "recon.xslabs", cmd, spec_file], cwd=REPO)
    if r.returncode:
        raise RuntimeError(f"recon.xslabs {cmd} {spec_file} failed (exit {r.returncode}); "
                           "rerun to resume: finished slabs are kept")


def run_x_slabs(fn_pre: str, fn_out: str, reg: str, n_slabs: int, margin: int | None = None,
                *, B0=False, fn_b0map=None, R2star=False, seqname=None, keep_x_slabs=False,
                **kwargs) -> str:
    """Solve fn_pre in n_slabs overlapping x-slabs (separate processes), join into fn_out.
    kwargs are run_sense's. margin default: mslr two patch widths along x, none 0."""
    from recon.sense import save_outputs
    from recon.utils import read_fov

    if reg not in ("none", "mslr"):
        raise ValueError(f"x-slabs: reg={reg!r} couples x non-locally; only 'none' and 'mslr'")
    if fn_b0map is not None:
        raise ValueError("x-slabs: --b0map is not cut into slabs; use the preprocessed B0 map")
    if kwargs.get("fn_init") is not None:
        raise ValueError("x-slabs: --init is not cut into slabs")
    with h5py.File(fn_pre, "r") as f:
        Nx, Ny, Nz = f["ksp_epi_zf"].shape[:3]
        volume_tr = f.attrs.get("volume_tr")
    px = 1
    if reg == "mslr":
        patches = [tuple(p) for p in kwargs.get("patch_sizes") or []]
        if any(p[0] >= Nx for p in patches):
            raise ValueError("x-slabs: a patch spanning all of x (e.g. 'full') cannot be split")
        px = max(p[0] for p in patches)
        margin = 2 * px if margin is None else margin
        if margin < px:
            print(f"  WARNING: x margin {margin} < patch width {px}: patches at the cuts see "
                  "mirrored, not real, neighbors")
    margin = 0 if margin is None else margin
    ranges = slab_ranges(Nx, n_slabs, margin, align=px if reg == "mslr" else 1)
    work = fn_out + "_xslabs"
    os.makedirs(work, exist_ok=True)
    plan = ", ".join(f"solve {x0}:{x1} keep {k0}:{k1}" for x0, x1, k0, k1 in ranges)
    print(f"x-slabs of {Nx}: {plan} -> {work}", flush=True)
    t0 = time.time()

    # the full volume's sigma1A and noise floors, measured once in a process of its own
    base = dict(kwargs, B0=B0, R2star=R2star)
    mkeys = ("frames", "include_warmup", "B0", "R2star", "L_b0", "nbins_b0", "sigma1A",
             "patch_sizes", "lambda_global", "hp_weight", "noise_floor_values")
    msettings = dict(fn_pre=os.path.abspath(fn_pre), reg=reg,
                     **{k: base.get(k) for k in mkeys})
    fn_meas = os.path.join(work, "full_volume.json")
    meas = json.load(open(fn_meas)) if os.path.exists(fn_meas) else {}
    if meas.get("settings") != json.loads(_settings_key(msettings)):
        spec = os.path.join(work, "measure_spec.json")
        json.dump(dict(fn_pre=fn_pre, reg=reg, out=fn_meas, settings=msettings,
                       kwargs=dict(base, device=kwargs.get("device"))),
                  open(spec, "w"), indent=1, default=str)
        _run_worker("measure", spec)
        meas = json.load(open(fn_meas))
    full = meas["result"]

    slab_kw = dict(kwargs, sigma1A=full["sigma1A"])
    if full.get("noise_floors") is not None:  # unless the caller gave them (then kept as given)
        slab_kw["noise_floor_values"] = full["noise_floors"]
    names = []
    for i, (x0, x1, k0, k1) in enumerate(ranges):
        name = f"xs{i}"
        names.append(name)
        fn_slab = os.path.join(work, f"{name}_preprocessed.h5")
        fn_slab_out = os.path.join(work, f"{name}_recon")
        settings = dict(x=[x0, x1], reg=reg, B0=B0, R2star=R2star, kwargs=slab_kw)
        fn_done = fn_slab_out + ".settings.json"
        if (os.path.exists(fn_slab_out + ".h5") and os.path.exists(fn_done)
                and json.load(open(fn_done)) == json.loads(_settings_key(settings))):
            print(f"slab {name}: done, skipped", flush=True)
            continue
        write_slab(fn_pre, fn_slab, x0, x1)
        spec = os.path.join(work, f"{name}_spec.json")
        json.dump(dict(fn_pre=fn_slab, fn_out=fn_slab_out, reg=reg, B0=B0, R2star=R2star,
                       seqname=f"{seqname}_{name}" if seqname else name, kwargs=slab_kw),
                  open(spec, "w"), indent=1, default=str)
        print(f"=== slab {name}: x {x0}:{x1}, keep {k0}:{k1}", flush=True)
        _run_worker("solve", spec)
        json.dump(json.loads(_settings_key(settings)), open(fn_done, "w"), indent=1)

    result = join_slabs([os.path.join(work, f"{n}_recon.h5") for n in names], ranges, names)
    result.sigma1A = full["sigma1A"] if full["sigma1A"] is not None else float("nan")
    result.runtime_s = time.time() - t0
    result.meta.update(x_slabs=[dict(name=n, solve=[x0, x1], keep=[k0, k1])
                                for n, (x0, x1, k0, k1) in zip(names, ranges)],
                       x_margin=margin, noise_floors_full_volume=full.get("noise_floors"))
    save_outputs(fn_out, result, read_fov(fn_pre), volume_tr, seqname=seqname, reg=reg, B0=B0,
                 R2star=R2star, L_b0=kwargs.get("L_b0", 32))
    if not keep_x_slabs:
        shutil.rmtree(work)
    return fn_out


def join_slabs(files: list[str], ranges, names):
    """One ReconResult from the slabs' saved solutions: every image (X_recon, X and the
    shrunk ones) is the kept x range of each slab, concatenated; each slab's cost trace
    goes to trace/<name>_*; dc_costs / reg_costs are summed over the slabs (the
    overlap counted in each), rel_changes is the largest of the slabs'."""
    from recon.sense import ReconResult

    parts = {k: [] for k in IMAGE_KEYS}
    trace, dcs, regs, rels, meta0, lambdas = {}, [], [], [], {}, []
    R = L = float("nan")
    for fn, (x0, _, k0, k1), name in zip(files, ranges, names):
        sl = slice(k0 - x0, k1 - x0)
        with h5py.File(fn, "r") as f:
            for k in IMAGE_KEYS:
                if k in f:
                    parts[k].append(f[k][sl])
            for k in ("dc_costs", "reg_costs", "rel_changes"):
                trace[f"{name}_{k}"] = f[k][()]
            for k in f.get("trace", {}):
                trace[f"{name}_{k}"] = f["trace"][k][()]
            R, L = float(f.attrs["R"]), float(f.attrs["L"])
            dcs.append(f["dc_costs"][()])
            regs.append(f["reg_costs"][()])
            rels.append(f["rel_changes"][()])
        meta = json.load(open(fn[:-3] + ".json"))
        if not meta0:
            meta0 = meta
            lambdas = meta.get("lambdas") or []
        trace[f"{name}_unshrink"] = np.asarray(
            [meta.get("unshrunk", False), meta.get("unshrink_iterations", 0) or 0])
    if any(len(v) not in (0, len(files)) for v in parts.values()):
        raise ValueError("slabs disagree on which images they saved (unshrink on some only?)")

    def joined(k):
        return torch.from_numpy(np.concatenate(parts[k], axis=0)) if parts[k] else None

    def summed(arrs, op=np.sum):
        n = min(len(a) for a in arrs)
        return list(op(np.stack([a[:n] for a in arrs]), axis=0)) if n else []

    keep = ("niters", "mom", "conv_tol", "iterations_run", "converged", "lambda_global",
            "lambda_rule", "noise_floors", "noise_floor_multiplier", "patch_sizes", "strides",
            "normalize_operator", "cycle_spin_seed", "dc_chunk", "unshrink", "first_frame",
            "n_frames_discard", "hp_weight", "hp_cutoff_hz", "volume_tr_s", "hp_keep", "cg_tol")
    meta = {k: meta0[k] for k in keep if k in meta0}
    meta["unshrunk"] = bool(parts["X_recon_shrunk"])
    meta["dc_costs_note"] = "summed over the x-slabs, each slab's overlap included"
    return ReconResult(X=joined("X"), X_recon=joined("X_recon"), dc_costs=summed(dcs),
                       reg_costs=summed(regs), rel_changes=summed(rels, np.max), R=R,
                       sigma1A=float("nan"), runtime_s=0.0, L=L, lambdas=lambdas, meta=meta,
                       trace=trace, X_recon_shrunk=joined("X_recon_shrunk"),
                       X_shrunk=joined("X_shrunk"))


def _worker(cmd: str, spec_file: str) -> None:
    spec = json.load(open(spec_file))
    kw = dict(spec["kwargs"])
    if kw.get("patch_sizes") is not None:
        kw["patch_sizes"] = [tuple(p) for p in kw["patch_sizes"]]
        kw["strides"] = [tuple(s) for s in kw["strides"]] if kw.get("strides") else None
    if cmd == "measure":
        res = measure_full(spec["fn_pre"], spec["reg"], **kw)
        json.dump(dict(settings=spec["settings"], result=res), open(spec["out"], "w"), indent=1)
    elif cmd == "solve":
        from recon.sense import main

        main(os.path.dirname(spec["fn_pre"]), spec["seqname"], spec["reg"], B0=spec["B0"],
             R2star=spec["R2star"], fn_pre=spec["fn_pre"], fn_out=spec["fn_out"], **kw)
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    _worker(*sys.argv[1:3])
