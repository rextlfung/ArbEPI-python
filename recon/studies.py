"""One-off studies behind recon/'s defaults; nothing in the production path uses them.

    sweep      forward-model error of SENSE_B0 against L, the number of time segments
    benchmark  time and GPU memory of the operators against L
    validate   comparison with a ../mslr-recon (Julia) reconstruction

    UV_PROJECT_ENVIRONMENT=.venv-recon uv run --extra recon python -m recon.studies <command> ...
"""

import argparse
import math
import os
import sys
import time

import h5py
import numpy as np
import torch
from mirtorch.linear.mri import mri_exp_approx

from recon.operators import SENSE, SENSE_B0, build_sense, build_sense_b0
from recon.sense import run_sense

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Real acquisition scale for the B0 studies below.
ETL = 60
DT_ECHO_S = 0.0012
B0_MIN_HZ, B0_MAX_HZ = -300.0, 70.0
TE_S = 0.030  # nominal TE the echo train is centered on; only shifts all t_per_ky uniformly
NBINS = 128  # production default


def _complex_randn(*shape, seed):
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    real = torch.randn(*shape, generator=g, device=DEVICE)
    imag = torch.randn(*shape, generator=g, device=DEVICE)
    return (real + 1j * imag).to(torch.complex64)


def _brute_force_time_varying_ksp(
    img: torch.Tensor, smaps: torch.Tensor, b0_map: torch.Tensor, t_per_ky: torch.Tensor
) -> torch.Tensor:
    """Exact time-varying B0 forward model (no segmentation): one full FFT per
    ky row with that row's phase, keeping only that row. (Nc,Nx,Ny,Nz)."""
    Nc, Nx, Ny, Nz = smaps.shape
    dims = (1, 2, 3)
    y_true = torch.zeros(Nc, Nx, Ny, Nz, dtype=torch.complex64, device=DEVICE)
    for iy in range(Ny):
        angle = (2 * math.pi * t_per_ky[iy].item()) * b0_map
        phasor = torch.exp(1j * angle).to(torch.complex64)
        demod = img * smaps * phasor
        k_full = torch.fft.fftshift(
            torch.fft.fftn(torch.fft.ifftshift(demod, dim=dims), dim=dims, norm="ortho"), dim=dims
        )
        y_true[:, :, iy, :] = k_full[:, :, iy, :]
    return y_true


def _setup_real_scale(seed: int = 100):
    """Small synthetic problem at the real echo-train length and field-map range,
    with its exact k-space. Returns (img, smaps, b0_map, t_per_ky, y_true_flat)."""
    Nx, Ny, Nz, Nc = 16, ETL, 8, 4  # Ny=ETL matches the real echo train exactly
    img = _complex_randn(Nx, Ny, Nz, seed=seed)
    smaps = _complex_randn(Nc, Nx, Ny, Nz, seed=seed + 1)
    smaps = smaps / (smaps.abs().pow(2).sum(0, keepdim=True).sqrt() + 1e-6)

    # Smooth field map over the real range, with a little curvature.
    yy = torch.linspace(0, 1, Ny, device=DEVICE).reshape(1, Ny, 1)
    zz = torch.linspace(-1, 1, Nz, device=DEVICE).reshape(1, 1, Nz)
    b0_map = (B0_MIN_HZ + (B0_MAX_HZ - B0_MIN_HZ) * yy + 15.0 * zz**2).expand(Nx, Ny, Nz)
    b0_map = b0_map.contiguous().clamp(B0_MIN_HZ, B0_MAX_HZ + 15.0)

    echo_idx = torch.arange(Ny, device=DEVICE, dtype=torch.float32)
    t_per_ky = TE_S + (echo_idx - (Ny - 1) / 2) * DT_ECHO_S

    y_true = _brute_force_time_varying_ksp(img, smaps, b0_map, t_per_ky)
    y_true_flat = y_true.reshape(Nc, -1).T  # (K,Nc), same flatten as SENSE
    return img, smaps, b0_map, t_per_ky, y_true_flat


def _build_operator(
    smaps: torch.Tensor, b0_map: torch.Tensor, t_frame_s: torch.Tensor, L: int, nbins: int
):
    """Fully sampled single-frame SENSE_B0 with the segmentation fit on every
    sample's time."""
    Nx, Ny, Nz = smaps.shape[1:]
    full_mask = torch.ones(Nx, Ny, Nz, dtype=torch.bool, device=DEVICE)
    idx = torch.nonzero(full_mask.reshape(-1), as_tuple=False).squeeze(-1)
    t_ms = (t_frame_s.reshape(-1)[idx] * 1000).to(torch.float32)
    b0_neg = (-b0_map).to(torch.float32)  # sign convention: see operators.py
    b, c, _tl = mri_exp_approx(b0_neg, nbins, L, t_ms)
    N = (Nx, Ny, Nz)
    c = c.transpose(0, 1).reshape((L,) + N).to(smaps.dtype)
    pos = torch.arange(b.shape[0], device=b.device)  # identity gather (see SENSE_B0)
    return SENSE_B0(smaps, full_mask, pos, b.to(smaps.dtype), c)


def sweep(L_values: list[int], nbins: int = NBINS):
    """Forward-model error of SENSE_B0 vs the exact time-varying model, per L.
    Returns (error without B0 correction, [(L, error), ...])."""
    img, smaps, b0_map, t_per_ky, y_true_flat = _setup_real_scale()
    Nx, Ny, Nz = smaps.shape[1:]
    t_frame = t_per_ky.reshape(1, Ny, 1).expand(Nx, Ny, Nz).contiguous()
    full_mask = torch.ones(Nx, Ny, Nz, dtype=torch.bool, device=DEVICE)

    err_uncorrected = (
        (SENSE(smaps, full_mask).apply(img) - y_true_flat).norm().item()
        / y_true_flat.norm().item()
    )

    results = []
    for L in L_values:
        A = _build_operator(smaps, b0_map, t_frame, L, nbins)
        y_hat = A.apply(img)
        err = (y_hat - y_true_flat).norm().item() / y_true_flat.norm().item()
        results.append((L, err))
    return err_uncorrected, results


def _cli_sweep() -> None:
    L_values = [1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 56, 60]
    err_uncorrected, results = sweep(L_values)

    print(f"ETL={ETL}, dt_echo={DT_ECHO_S * 1000:.2f} ms, "
          f"b0 range=[{B0_MIN_HZ:.0f}, {B0_MAX_HZ:.0f}] Hz, nbins={NBINS}")
    print(f"BT (bandwidth-time product) = {(B0_MAX_HZ - B0_MIN_HZ) * ETL * DT_ECHO_S:.1f}\n")
    print(f"uncorrected (no B0 correction): rel_error = {err_uncorrected:.4f}\n")

    err6 = dict(results).get(6)
    print(f"{'L':>4} {'rel_error':>10} {'vs uncorr':>10} {'vs L=6':>10}")
    for L, err in results:
        vs_uncorr = err / err_uncorrected
        vs_l6 = err / err6 if err6 else float("nan")
        marker = "  <- production default" if L == 32 else ""
        print(f"{L:>4} {err:>10.4f} {vs_uncorr:>9.2%} {vs_l6:>9.2%}{marker}")

    target = 0.01
    converged_L = next((L for L, err in results if err < target), None)
    print(f"\nSmallest swept L with rel_error < {target:.0%}: "
          f"{converged_L if converged_L is not None else 'none in this sweep'}")


# Real acquisition scale for the benchmark.
_BENCH_SHAPE = (240, 240, 45, 18, 30)  # Nx, Ny, Nz, Nc, Nt
_BENCH_R = 9


def _build_inputs():
    """Random operator inputs at _BENCH_SHAPE (cost depends only on shapes)."""
    Nx, Ny, Nz, Nc, Nt = _BENCH_SHAPE
    R = _BENCH_R
    torch.manual_seed(0)
    smaps = _complex_randn(Nc, Nx, Ny, Nz, seed=0)
    smaps = smaps / (smaps.abs().pow(2).sum(0, keepdim=True).sqrt() + 1e-6)

    # K = Nx*Ny*Nz/R random samples per frame.
    K = (Nx * Ny * Nz) // R
    omega = torch.zeros(Nx, Ny, Nz, Nt, dtype=torch.bool, device=DEVICE)
    for it in range(Nt):
        perm = torch.randperm(Nx * Ny * Nz, device=DEVICE)[:K]
        flat = torch.zeros(Nx * Ny * Nz, dtype=torch.bool, device=DEVICE)
        flat[perm] = True
        omega[..., it] = flat.reshape(Nx, Ny, Nz)

    b0_map = (
        -300.0 + 370.0 * torch.linspace(0, 1, Ny, device=DEVICE).reshape(1, Ny, 1)
    ).expand(Nx, Ny, Nz).contiguous()

    # ETL distinct echo times, the same set in every frame (as build_sense_b0 requires).
    distinct_t_ms = torch.linspace(5.0, 5.0 + (ETL - 1) * 1.2, ETL, device=DEVICE)
    yz_idx = (
        torch.arange(Ny, device=DEVICE).reshape(Ny, 1) * Nz
        + torch.arange(Nz, device=DEVICE).reshape(1, Nz)
    ) % ETL
    t_yz_s = (distinct_t_ms[yz_idx] / 1000.0)  # (Ny,Nz)
    # (Ny,Nz,Nt): build_sense_b0's compact contract, no Nx broadcast.
    echo_times_s = t_yz_s.reshape(Ny, Nz, 1).expand(Ny, Nz, Nt).contiguous()

    return smaps, omega, b0_map, echo_times_s, K


def _time_forward_adjoint(A, x0, y0):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = A.apply(x0)
    torch.cuda.synchronize()
    t_fwd = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = A.adjoint(y0)
    torch.cuda.synchronize()
    t_adj = time.perf_counter() - t0
    return t_fwd, t_adj


def benchmark(L_values: list[int]):
    """Time and GPU memory of one forward + adjoint of SENSE and of SENSE_B0 per L."""
    assert DEVICE == "cuda", "this benchmark is only meaningful on GPU"
    Nx, Ny, Nz, Nc, Nt = _BENCH_SHAPE
    smaps, omega, b0_map, echo_times_s, K = _build_inputs()
    x0 = _complex_randn(Nx, Ny, Nz, Nt, seed=1)
    y0 = _complex_randn(K, Nc, Nt, seed=2)

    print(f"scale: Nx,Ny,Nz,Nc,Nt={Nx},{Ny},{Nz},{Nc},{Nt}  K/frame={K}  "
          f"ETL={ETL}  nbins={NBINS}\n")

    # Baseline: plain SENSE
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    A0 = build_sense(smaps, omega)
    t_fwd, t_adj = _time_forward_adjoint(A0, x0, y0)
    peak0 = torch.cuda.max_memory_allocated() / 1e9
    del A0
    torch.cuda.empty_cache()
    row = "{:>18} {:>13} {:>14} {:>8} {:>8} {:>10}"
    print(row.format("config", "build_mem_GB", "peak_apply_GB", "fwd_s", "adj_s", "fwd+adj_s"))
    print(row.format("uncorrected", "-", f"{peak0:.2f}", f"{t_fwd:.3f}", f"{t_adj:.3f}",
                     f"{t_fwd + t_adj:.3f}"))

    results = []
    for L in L_values:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
        mem_before = torch.cuda.memory_allocated() / 1e9
        A = build_sense_b0(smaps, omega, b0_map, echo_times_s, L=L, nbins=NBINS)
        torch.cuda.synchronize()
        mem_after_build = torch.cuda.memory_allocated() / 1e9
        build_mem = mem_after_build - mem_before

        torch.cuda.reset_peak_memory_stats()
        t_fwd, t_adj = _time_forward_adjoint(A, x0, y0)
        peak_apply = torch.cuda.max_memory_allocated() / 1e9

        print(row.format(f"L={L}", f"{build_mem:.2f}", f"{peak_apply:.2f}", f"{t_fwd:.3f}",
                         f"{t_adj:.3f}", f"{t_fwd + t_adj:.3f}"))
        results.append((L, build_mem, peak_apply, t_fwd, t_adj))
        del A
        torch.cuda.empty_cache()

    return (t_fwd, t_adj), results


def _cli_benchmark() -> None:
    L_values = [1, 6, 32, 60]
    benchmark(L_values)


def read_julia_mat(path: str) -> dict:
    """Settings and results of a ../mslr-recon (Julia) run, from its v7.3 .mat.
    Arrays are stored axis-reversed and complex values as {real, imag}."""
    scalar_keys = ("R", "sigma1A", "L", "Nscales", "lambda_global", "Niters", "conv_tol")
    array_keys = ("dc_costs", "reg_costs", "lambdas")
    out = {}
    with h5py.File(path, "r") as f:
        for key in scalar_keys:
            out[key] = f[key][()].item()
        for key in array_keys:
            out[key] = np.asarray(f[key][()]).ravel()
        out["mom"] = f["mom"][()].tobytes().decode("utf-16-le").rstrip("\x00")
        raw = f["X_recon"][()]
        out["X_recon"] = (raw["real"] + 1j * raw["imag"]).astype(np.complex64).transpose()
        out["patch_sizes"] = [tuple(int(v) for v in f[ref][()]) for ref in f["patch_sizes"][()]]
        out["strides"] = [tuple(int(v) for v in f[ref][()]) for ref in f["strides"][()]]
    return out


def validate(fn_ksp: str, fn_smaps: str, fn_julia_mat: str) -> bool:
    """Re-run a ../mslr-recon (Julia) reconstruction with its own settings and
    compare costs, iteration count and image. Returns True if all checks pass.

    The Julia reference was measured on k-space as is, so this runs
    run_sense with normalize_noise=False (and normalize_operator=False):
    run_sense's default would divide the k-space by sqrt(noise_var) from
    fn_ksp, which changes dc_costs/reg_costs (review item 232)."""
    ref = read_julia_mat(fn_julia_mat)

    result = run_sense(
        reg="mslr",
        normalize_operator=False,  # Julia uses A as is
        normalize_noise=False,  # and the k-space as is
        fn_ksp=fn_ksp,
        fn_smaps=fn_smaps,
        patch_sizes=ref["patch_sizes"],
        strides=ref["strides"],
        niters=int(ref["Niters"]),
        sigma1A=float(ref["sigma1A"]),
        mom=ref["mom"],
        conv_tol=float(ref["conv_tol"]),
        lambda_global=float(ref["lambda_global"]),
        cycle_spin_seed=None,  # Julia's patch grid is fixed
        unshrink=False,  # nor does it refit
    )

    ok = True

    def check(name, got, want, rtol=1e-4):
        nonlocal ok
        rel = abs(got - want) / (abs(want) + 1e-30)
        status = "OK  " if rel <= rtol else "FAIL"
        ok &= rel <= rtol
        print(f"{status} {name}: python={got} julia={want} rel_diff={rel:.3e}")

    check("R", result.R, float(ref["R"]))
    check("sigma1A", result.sigma1A, float(ref["sigma1A"]))
    check("L", result.L, float(ref["L"]))
    check("n_iters (incl iter0)", len(result.dc_costs), len(ref["dc_costs"]), rtol=0)

    n = min(len(result.dc_costs), len(ref["dc_costs"]))
    dc_p, dc_j = np.array(result.dc_costs[:n]), np.array(ref["dc_costs"][:n])
    reg_p, reg_j = np.array(result.reg_costs[:n]), np.array(ref["reg_costs"][:n])
    check("dc_cost[-1]", dc_p[-1], dc_j[-1])
    # Multi-scale nuclear norms accumulate more float32 noise (~1-2e-4 measured).
    check("reg_cost[-1]", reg_p[-1], reg_j[-1], rtol=5e-4)
    dc_max_rel = float((np.abs(dc_p - dc_j) / np.abs(dc_j)).max())
    reg_max_rel = float((np.abs(reg_p - reg_j) / np.abs(reg_j)).max())
    print(f"     dc_cost max rel diff over all iters: {dc_max_rel:.3e}")
    print(f"     reg_cost max rel diff over all iters: {reg_max_rel:.3e}")
    ok &= dc_max_rel < 1e-3 and reg_max_rel < 1e-2

    Xj, Xp = ref["X_recon"], result.X_recon.cpu().numpy()
    rel_l2 = float(np.linalg.norm(Xj - Xp) / np.linalg.norm(Xj))
    pearson_r = float(np.corrcoef(np.abs(Xj).ravel(), np.abs(Xp).ravel())[0, 1])
    print(f"     X_recon relative L2 error: {rel_l2:.3e}")
    print(f"     X_recon Pearson r (magnitude): {pearson_r:.10f}")
    ok &= rel_l2 < 1e-2 and pearson_r > 0.999

    return ok


def _cli_validate() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("fn_julia_mat")
    parser.add_argument("--ksp", default=None)
    parser.add_argument("--smaps", default=None)
    args = parser.parse_args()

    # <recon_dir>/mslr/<subdir>/<name>.mat -> <recon_dir>/ArbEPI_preprocessed.h5
    recon_dir = os.path.dirname(os.path.dirname(os.path.dirname(args.fn_julia_mat)))
    fn_ksp = args.ksp or os.path.join(recon_dir, "ArbEPI_preprocessed.h5")
    fn_smaps = args.smaps or fn_ksp

    ok = validate(fn_ksp, fn_smaps, args.fn_julia_mat)
    sys.exit(0 if ok else 1)

_COMMANDS = {'sweep': _cli_sweep, 'benchmark': _cli_benchmark, 'validate': _cli_validate}


if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] not in _COMMANDS:
        sys.exit('usage: python -m recon.studies {' + ','.join(_COMMANDS) + '} ...')
    _cmd = sys.argv.pop(1)
    sys.argv[0] = f'{sys.argv[0]} {_cmd}'
    _COMMANDS[_cmd]()
