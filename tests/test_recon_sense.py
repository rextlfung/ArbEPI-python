"""End-to-end tests for recon/sense.py's run_sense: simulates a
small synthetic multi-coil Cartesian acquisition, writes it out in the same
.h5 layout preprocess/ produces (ksp_epi_zf, smaps), and checks that MSLR
reconstruction runs to completion with a monotonically-behaved cost and no
NaNs -- not a golden-output comparison (see the plan's real-data validation
for that), just confirmation the full pipeline (operators + mslr + solvers
+ I/O) is wired together correctly.
"""

import json
import os

import h5py
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mirtorch")

from recon.operators import build_sense  # noqa: E402
from recon.sense import run_sense  # noqa: E402
from recon.utils import load_omega  # noqa: E402
from tests._helpers import DEVICE, complex_randn  # noqa: E402


def _write_synthetic_dataset(tmp_path, Nx, Ny, Nz, Nc, Nt, R, fn_prefix="ksp"):
    smaps = complex_randn(Nc, Nx, Ny, Nz, seed=0)
    smaps = smaps / (smaps.abs().pow(2).sum(0, keepdim=True).sqrt() + 1e-8)

    x_true = complex_randn(Nx, Ny, Nz, Nt, seed=1)
    omega = torch.stack(
        [torch.rand(Nx, Ny, Nz, device=DEVICE) > (1 - 1 / R) for _ in range(Nt)], dim=-1
    )
    # Guarantee every frame samples the same count (run_sense asserts this),
    # and every frame includes at least one sample.
    counts = omega.sum(dim=(0, 1, 2))
    k = counts.min().item()
    assert k > 0
    omega = omega & (torch.cumsum(omega.reshape(-1, Nt), dim=0) <= k).reshape(Nx, Ny, Nz, Nt)

    A = build_sense(smaps, omega)
    ksp_gathered = A.apply(x_true)  # (K,Nc,Nt)

    # Real ksp_epi_zf.h5 files (this repo's own preprocess/ output, or
    # mslr-recon's sigpy-export path) are dense zero-filled arrays, not
    # gathered -- scatter back using each frame's own operator indices so
    # run_sense's internal gather_ksp() recovers exactly ksp_gathered.
    ksp_dense = torch.zeros(Nx, Ny, Nz, Nc, Nt, dtype=torch.complex64, device=DEVICE)
    ksp_dense_flat = ksp_dense.reshape(-1, Nc, Nt)
    for it in range(Nt):
        ksp_dense_flat[A.A[it].idx, :, it] = ksp_gathered[:, :, it]

    ksp_np = ksp_dense.cpu().numpy()
    smaps_np = smaps.permute(1, 2, 3, 0).contiguous().cpu().numpy()  # -> (Nx,Ny,Nz,Nc)

    fn_ksp = tmp_path / f"{fn_prefix}_epi_zf.h5"
    fn_smaps = tmp_path / f"{fn_prefix}_smaps.h5"
    with h5py.File(fn_ksp, "w") as f:
        f.create_dataset("ksp_epi_zf", data=ksp_np)
    with h5py.File(fn_smaps, "w") as f:
        f.create_dataset("smaps", data=smaps_np)
    return str(fn_ksp), str(fn_smaps)


def test_load_omega_prefers_omegas_dataset_over_exact_zero_inference(tmp_path):
    """A sample that rounds to exactly 0+0j after phase correction is still
    a real, acquired sample -- inferring the mask from `ksp != 0` would
    silently mark it 'not acquired'. Write a ksp_epi_zf.h5 with exactly
    this case (a sampled voxel whose k-space value is exact zero) alongside
    the authoritative 'omegas' dataset preprocess.py writes, and confirm
    load_omega trusts 'omegas' rather than being fooled by the exact
    zero."""
    Nx, Ny, Nz, Nc, Nt = 4, 3, 3, 2, 2
    ksp_np = complex_randn(Nx, Ny, Nz, Nc, Nt, seed=0).cpu().numpy()
    omegas_np = torch.zeros(Ny, Nz, Nt, dtype=torch.bool).numpy()
    omegas_np[0, 0, :] = True  # the one sampled location
    ksp_np[:, 0, 0, :, :] = 0.0  # ...whose k-space value happens to be exact zero

    fn_ksp = tmp_path / "ksp_with_omegas.h5"
    with h5py.File(fn_ksp, "w") as f:
        f.create_dataset("ksp_epi_zf", data=ksp_np)
        f.create_dataset("omegas", data=omegas_np)

    omega = load_omega(str(fn_ksp), Nx, Ny, Nz, Nt, DEVICE)
    assert omega[:, 0, 0, :].all(), "the sampled-but-zero-valued location must read as sampled"
    assert not omega[:, 1:, 1:, :].any()


def test_load_omega_falls_back_to_exact_zero_inference_without_omegas(tmp_path):
    """Recon files written before preprocess.py added 'omegas' must still
    work, via the `!= 0` fallback."""
    Nx, Ny, Nz, Nc, Nt = 4, 3, 3, 2, 2
    ksp_np = complex_randn(Nx, Ny, Nz, Nc, Nt, seed=1).cpu().numpy()

    fn_ksp = tmp_path / "ksp_no_omegas.h5"
    with h5py.File(fn_ksp, "w") as f:
        f.create_dataset("ksp_epi_zf", data=ksp_np)

    ksp0 = torch.from_numpy(ksp_np).to(DEVICE)
    omega = load_omega(str(fn_ksp), Nx, Ny, Nz, Nt, DEVICE)
    expected = ksp0[:, :, :, 0, :] != 0
    assert torch.equal(omega, expected)


def test_run_recon_smoke(tmp_path):
    """With lambda_global=1.0 (uncalibrated to this synthetic data's scale,
    unlike the real Ong & Lustig unit-noise-variance assumption), the very
    first prox step can legitimately zero the whole image -- FISTA/POGM only
    guarantee the *total* objective (dc_cost + reg_cost) is non-increasing,
    not dc_cost alone. So this only checks the actual guarantee plus basic
    well-formedness; see test_run_recon_recovers_signal_without_regularization
    for a real fidelity check."""
    Nx, Ny, Nz, Nc, Nt = 12, 12, 8, 4, 5
    fn_ksp, fn_smaps = _write_synthetic_dataset(tmp_path, Nx, Ny, Nz, Nc, Nt, R=3.0)

    result = run_sense(
        fn_ksp=fn_ksp,
        fn_smaps=fn_smaps,
        patch_sizes=[(Nx, Ny, Nz), (4, 4, 4)],
        strides=[(Nx, Ny, Nz), (2, 2, 2)],
        niters=15,
        sigma1A=1.0,
        device=DEVICE,
        mom="fpgm",
        conv_tol=0.0,
        lambda_global=1.0,
    )

    assert torch.isfinite(result.X_recon.abs()).all()
    dc = torch.tensor(result.dc_costs)
    reg = torch.tensor(result.reg_costs)
    assert torch.isfinite(dc).all() and torch.isfinite(reg).all()
    total = dc + reg
    assert total[-1] < total[0]
    assert len(result.dc_costs) == 16  # niters + 1 (iter 0 is logged too)
    assert result.X.shape == (Nx, Ny, Nz, Nt, 2)


def test_run_recon_recovers_signal_without_regularization(tmp_path):
    """lambda_global=0 reduces MSLR to unregularized per-frame SENSE, whose
    minimizer is unique and known: with A well-conditioned (moderate R),
    reconstruction should converge close to the ground-truth image used to
    simulate the k-space."""
    Nx, Ny, Nz, Nc, Nt = 10, 10, 6, 4, 4
    torch.manual_seed(42)
    smaps = complex_randn(Nc, Nx, Ny, Nz, seed=10)
    smaps = smaps / (smaps.abs().pow(2).sum(0, keepdim=True).sqrt() + 1e-8)
    x_true = complex_randn(Nx, Ny, Nz, Nt, seed=11)
    omega = torch.stack(
        [torch.rand(Nx, Ny, Nz, device=DEVICE) > 0.3 for _ in range(Nt)], dim=-1
    )
    counts = omega.sum(dim=(0, 1, 2))
    k = counts.min().item()
    omega = omega & (torch.cumsum(omega.reshape(-1, Nt), dim=0) <= k).reshape(Nx, Ny, Nz, Nt)

    A = build_sense(smaps, omega)
    ksp_gathered = A.apply(x_true)  # (K,Nc,Nt)
    ksp_dense = torch.zeros(Nx, Ny, Nz, Nc, Nt, dtype=torch.complex64, device=DEVICE)
    ksp_dense_flat = ksp_dense.reshape(-1, Nc, Nt)
    for it in range(Nt):
        ksp_dense_flat[A.A[it].idx, :, it] = ksp_gathered[:, :, it]
    ksp_np = ksp_dense.cpu().numpy()
    smaps_np = smaps.permute(1, 2, 3, 0).contiguous().cpu().numpy()

    fn_ksp = tmp_path / "ksp2.h5"
    fn_smaps = tmp_path / "smaps2.h5"
    with h5py.File(fn_ksp, "w") as f:
        f.create_dataset("ksp_epi_zf", data=ksp_np)
    with h5py.File(fn_smaps, "w") as f:
        f.create_dataset("smaps", data=smaps_np)

    sigma1A = 1.0  # full-rank random mask here is close to full sampling; over-estimate is safe
    result = run_sense(
        fn_ksp=str(fn_ksp),
        fn_smaps=str(fn_smaps),
        patch_sizes=[(1, 1, 1)],
        strides=[(1, 1, 1)],
        niters=300,
        sigma1A=sigma1A,
        device=DEVICE,
        mom="pogm",
        conv_tol=0.0,
        lambda_global=0.0,
    )

    rel_err = (result.X_recon - x_true).norm().item() / x_true.norm().item()
    assert rel_err < 0.05


def _write_dataset(tmp_path, smaps, omega, x_true, tag):
    """Dense zero-filled ksp_epi_zf.h5 + smaps.h5 for a known image, in the
    layout preprocess/ writes. smaps (Nc,Nx,Ny,Nz) must be RSS-normalized
    (run_sense normalizes whatever it loads)."""
    Nc, Nx, Ny, Nz = smaps.shape
    Nt = omega.shape[-1]
    A = build_sense(smaps, omega)
    ksp_g = A.apply(x_true)
    dense = torch.zeros(Nx * Ny * Nz, Nc, Nt, dtype=torch.complex64, device=DEVICE)
    for it in range(Nt):
        dense[A.A[it].idx, :, it] = ksp_g[:, :, it]
    fn_ksp, fn_smaps = tmp_path / f"{tag}_epi_zf.h5", tmp_path / f"{tag}_smaps.h5"
    with h5py.File(fn_ksp, "w") as f:
        f.create_dataset("ksp_epi_zf", data=dense.reshape(Nx, Ny, Nz, Nc, Nt).cpu().numpy())
    with h5py.File(fn_smaps, "w") as f:
        f.create_dataset("smaps", data=smaps.permute(1, 2, 3, 0).contiguous().cpu().numpy())
    return str(fn_ksp), str(fn_smaps)


def _phantom_setup(tmp_path, undersample=False, Nt=1):
    """Piecewise-constant block phantom, 4 smooth Gaussian coils."""
    nx, ny, nz = 16, 16, 4
    xs, ys = torch.meshgrid(torch.arange(nx), torch.arange(ny), indexing="ij")
    sens = torch.stack([torch.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * 10**2))
                        for cx, cy in [(3, 3), (3, 13), (13, 3), (13, 13)]])
    sens = sens[..., None].expand(-1, -1, -1, nz).to(torch.complex64).to(DEVICE)
    sens = sens / sens.abs().pow(2).sum(0, keepdim=True).sqrt()
    omega = torch.ones(nx, ny, nz, Nt, dtype=torch.bool, device=DEVICE)
    if undersample:
        omega[:, 1::2] = False
    x_true = torch.zeros(nx, ny, nz, Nt, dtype=torch.complex64, device=DEVICE)
    x_true[4:12, 4:12] = 1.0
    fn_ksp, fn_smaps = _write_dataset(tmp_path, sens, omega, x_true, "phantom")
    return x_true, fn_ksp, fn_smaps


def test_run_sense_wavelet_tv_converges_to_truth_as_lambda_shrinks_fully_sampled(tmp_path):
    x_true, fn_ksp, fn_smaps = _phantom_setup(tmp_path)
    errors = []
    for lamda in (1e-2, 1e-3, 1e-5):
        r = run_sense(fn_ksp=fn_ksp, fn_smaps=fn_smaps, reg="wavelet-tv", lamb_l1=lamda,
                      lamb_tv=lamda, niters=150, device=DEVICE)
        errors.append((r.X_recon - x_true).abs().max().item())
    assert errors[0] > errors[1] > errors[2]
    assert errors[-1] < 1e-2


def test_run_sense_wavelet_tv_handles_undersampled_multiframe_data(tmp_path):
    x_true, fn_ksp, fn_smaps = _phantom_setup(tmp_path, undersample=True, Nt=2)
    r = run_sense(fn_ksp=fn_ksp, fn_smaps=fn_smaps, reg="wavelet-tv", lamb_l1=1e-4, lamb_tv=1e-4,
                  niters=50, device=DEVICE, frames=[1])
    assert r.X_recon.shape == (16, 16, 4, 1)
    assert torch.isfinite(r.X_recon.abs()).all()


def test_wavelet_tv_solvers_record_a_per_iteration_trace(tmp_path):
    """Both PDHG solvers return the cost every `trace_every` iterations (and at the last) and
    the relative change at every one; save_result writes them under trace/ and n_iters is the
    iterations run, not the length of the cost list."""
    from recon.utils import save_result

    _, fn_ksp, fn_smaps = _phantom_setup(tmp_path, undersample=True, Nt=2)
    kw = dict(fn_ksp=fn_ksp, fn_smaps=fn_smaps, reg="wavelet-tv", lamb_l1=1e-4, lamb_tv=1e-4,
              niters=12, device=DEVICE, trace_every=5)
    per_frame = run_sense(**kw)
    joint = run_sense(joint=True, **kw)
    assert per_frame.trace["iter"].tolist() == [5, 10, 12]
    assert per_frame.trace["dc_cost"].shape == (2, 3)
    assert per_frame.trace["rel_change"].shape == (2, 12)
    assert joint.trace["iter"].tolist() == [5, 10, 12]
    assert joint.trace["dc_cost"].shape == (3,) and joint.trace["rel_change"].shape == (12,)
    assert np.isfinite(joint.trace["reg_cost"]).all() and joint.meta["data_scale"] > 0
    np.testing.assert_allclose(joint.trace["dc_cost"][-1], joint.dc_costs[-1], rtol=1e-4)
    save_result(str(tmp_path / "out"), joint, (1.0, 1.0, 1.0))
    with h5py.File(tmp_path / "out.h5") as f:
        assert f["trace/rel_change"].shape == (12,)
    assert json.load(open(tmp_path / "out.json"))["n_iters"] == 12


def test_run_sense_none_runs_cg_and_recovers_fully_sampled_image(tmp_path):
    x_true, fn_ksp, fn_smaps = _phantom_setup(tmp_path, Nt=2)
    r = run_sense(fn_ksp=fn_ksp, fn_smaps=fn_smaps, reg="none", niters=30, device=DEVICE)
    assert r.dc_costs[0] == 1.0 and r.dc_costs[-1] < 1e-5
    torch.testing.assert_close(r.X_recon, x_true, atol=1e-3, rtol=1e-3)


def test_run_sense_rejects_r2star_without_b0(tmp_path):
    _, fn_ksp, fn_smaps = _phantom_setup(tmp_path)
    with pytest.raises(ValueError, match="requires fn_b0map"):
        run_sense(fn_ksp=fn_ksp, fn_smaps=fn_smaps, reg="none", device=DEVICE,
                  r2star_map=torch.zeros(16, 16, 4, device=DEVICE))


def test_run_sense_reads_the_b0_map_under_its_current_and_old_names(tmp_path):
    """Preprocessed files written before 2026-09-28 store the field map as
    b0map_hz; it must still load, and give the same result as b0_map."""
    _, fn_ksp, fn_smaps = _phantom_setup(tmp_path)
    with h5py.File(fn_ksp, "a") as f:
        f.create_dataset("echo_times", data=np.full((16, 4, 1), 1e-3, np.float32))
    field = np.linspace(0, 5, 16 * 16 * 4, dtype=np.float32).reshape(16, 16, 4)
    results = []
    for key in ("b0_map", "b0map_hz"):
        fn_b0 = tmp_path / f"{key}.h5"
        with h5py.File(fn_b0, "w") as f:
            f.create_dataset(key, data=field)
        r = run_sense(fn_ksp=fn_ksp, fn_smaps=fn_smaps, reg="none", niters=10, device=DEVICE,
                      fn_b0map=str(fn_b0))
        results.append(r.X_recon)
    assert torch.isfinite(results[0].abs()).all()
    torch.testing.assert_close(results[0], results[1])


def test_run_sense_divides_kspace_by_recorded_noise_var(tmp_path):
    """preprocess() records the post-pipeline thermal-noise variance as the
    'noise_var' attr; run_sense divides the k-space by its square root (and
    does not undo it). CG on fully sampled data then returns x_true / 2 for
    noise_var = 4, and x_true itself when no noise_var is recorded."""
    x_true, fn_ksp, fn_smaps = _phantom_setup(tmp_path, Nt=1)
    r = run_sense(fn_ksp=fn_ksp, fn_smaps=fn_smaps, reg="none", niters=30, device=DEVICE)
    torch.testing.assert_close(r.X_recon, x_true, atol=1e-3, rtol=1e-3)
    with h5py.File(fn_ksp, "a") as f:
        f.attrs["noise_var"] = 4.0
    r = run_sense(fn_ksp=fn_ksp, fn_smaps=fn_smaps, reg="none", niters=30, device=DEVICE)
    torch.testing.assert_close(r.X_recon, x_true / 2, atol=1e-3, rtol=1e-3)
    # normalize_noise=False (what recon.studies.validate passes) skips the scaling
    r = run_sense(fn_ksp=fn_ksp, fn_smaps=fn_smaps, reg="none", niters=30, device=DEVICE,
                  normalize_noise=False)
    torch.testing.assert_close(r.X_recon, x_true, atol=1e-3, rtol=1e-3)


def test_run_sense_mslr_normalizes_operator_by_sigma1(tmp_path):
    """With normalize_operator (the default), mslr solves with A / sigma1A
    and doesn't undo it, so with no regularization it recovers
    sigma1A * x_true; normalize_operator=False recovers x_true."""
    x_true, fn_ksp, fn_smaps = _phantom_setup(tmp_path, Nt=2)
    common = dict(fn_ksp=fn_ksp, fn_smaps=fn_smaps, reg="mslr", patch_sizes=[(1, 1, 1)],
                  strides=[(1, 1, 1)], lambda_global=0.0, niters=100, conv_tol=0.0,
                  sigma1A=2.0, device=DEVICE)
    r = run_sense(**common)
    assert r.meta["normalize_operator"] is True and r.L == 1.0
    torch.testing.assert_close(r.X_recon, 2.0 * x_true, atol=1e-2, rtol=1e-2)
    r = run_sense(**common, normalize_operator=False)
    torch.testing.assert_close(r.X_recon, x_true, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("reg", ["none", "mslr", "wavelet-tv"])
def test_save_result_writes_h5_nifti_and_json_for_every_regularizer(tmp_path, reg):
    """CG's result has no regularizer cost; saving must still work."""
    pytest.importorskip("nibabel")
    from recon.utils import save_result

    _, fn_ksp, fn_smaps = _phantom_setup(tmp_path, Nt=2)
    extra = dict(patch_sizes=[(4, 4, 4)], strides=[(2, 2, 2)]) if reg == "mslr" else {}
    r = run_sense(fn_ksp=fn_ksp, fn_smaps=fn_smaps, reg=reg, niters=3, device=DEVICE, **extra)
    fn_base = str(tmp_path / f"out_{reg}")
    save_result(fn_base, r, fov=(0.2, 0.2, 0.05), seqname="test")
    for ext in (".h5", ".nii.gz", ".json"):
        assert (tmp_path / f"out_{reg}{ext}").exists()


def test_run_sense_init_continues_a_pgm_run_exactly(tmp_path):
    """PGM carries no momentum, so 10 iterations then 5 more from the saved X equal 15 in one go."""
    import h5py

    Nx, Ny, Nz, Nc, Nt = 12, 12, 8, 4, 3
    fn_ksp, fn_smaps = _write_synthetic_dataset(tmp_path, Nx, Ny, Nz, Nc, Nt, R=3.0)
    kw = dict(fn_ksp=fn_ksp, fn_smaps=fn_smaps, patch_sizes=[(4, 4, 4)], strides=[(4, 4, 4)],
              sigma1A=1.0, device=DEVICE, mom="pgm", conv_tol=0.0, lambda_global=0.05,
              cycle_spin_seed=None, unshrink=False)
    whole = run_sense(niters=15, **kw)
    first = run_sense(niters=10, **kw)
    fn_init = str(tmp_path / "first.h5")
    with h5py.File(fn_init, "w") as f:
        f["X"] = first.X.cpu().numpy()
    more = run_sense(niters=5, fn_init=fn_init, **kw)
    rel = (more.X_recon - whole.X_recon).norm() / whole.X_recon.norm()
    assert rel < 1e-5
    assert abs(more.dc_costs[0] - first.dc_costs[-1]) < 1e-3 * first.dc_costs[-1]
    with pytest.raises(ValueError, match="expected"):
        with h5py.File(fn_init, "w") as f:
            f["X"] = first.X.cpu().numpy()[..., :2, :]
        run_sense(niters=1, fn_init=fn_init, **kw)


def test_cycle_spinning_is_the_default(tmp_path, monkeypatch):
    """run_sense and the CLI shift the (non-overlapping) patch grid unless told not to."""
    import sys

    import recon.sense as rs

    fn_ksp, fn_smaps = _write_synthetic_dataset(tmp_path, 12, 12, 8, 4, 3, R=3.0)
    kw = dict(fn_ksp=fn_ksp, fn_smaps=fn_smaps, patch_sizes=[(4, 4, 4)], strides=[(4, 4, 4)],
              sigma1A=1.0, device=DEVICE, mom="pgm", conv_tol=0.0, lambda_global=0.05, niters=4)
    default, seeded = run_sense(**kw), run_sense(**kw, cycle_spin_seed=0)
    fixed = run_sense(**kw, cycle_spin_seed=None)
    assert torch.equal(default.X_recon, seeded.X_recon)
    assert not torch.equal(default.X_recon, fixed.X_recon)
    assert default.meta["cycle_spin_seed"] == 0

    os.makedirs(tmp_path / "recon")
    os.link(fn_ksp, tmp_path / "recon" / "s_preprocessed.h5")
    got = []
    monkeypatch.setattr(rs, "main", lambda *a, **k: got.append(k))
    for extra in ([], ["--no-cycle-spin"], ["--patch", "4", "4", "4"]):
        monkeypatch.setattr(sys, "argv", ["sense", str(tmp_path), "s", "--reg", "mslr", *extra])
        rs._cli()
    assert [k["cycle_spin_seed"] for k in got] == [0, None, 0]
    assert all(k["strides"] == k["patch_sizes"] for k in got)


def test_warmup_frames_are_skipped_unless_asked(tmp_path):
    """Frames before n_frames_discard (recorded by preprocess, kept in the k-space) are not
    reconstructed by default; include_warmup keeps them; explicit frames are absolute."""
    Nx, Ny, Nz, Nc, Nt = 12, 12, 8, 4, 5
    fn_ksp, fn_smaps = _write_synthetic_dataset(tmp_path, Nx, Ny, Nz, Nc, Nt, R=3.0)
    with h5py.File(fn_ksp, "r+") as f:
        f.attrs["n_frames_discard"] = 2
    kw = dict(fn_ksp=fn_ksp, fn_smaps=fn_smaps, reg="none", niters=3, device=DEVICE)
    default, everything = run_sense(**kw), run_sense(**kw, include_warmup=True)
    explicit = run_sense(**kw, frames=[1, 2])
    assert default.X_recon.shape[-1] == 3 and default.meta["first_frame"] == 2
    assert everything.X_recon.shape[-1] == 5 and everything.meta["first_frame"] == 0
    assert explicit.X_recon.shape[-1] == 2 and explicit.meta["first_frame"] == 1
    assert torch.equal(default.X_recon, run_sense(**kw, frames=[2, 3, 4]).X_recon)
    assert default.meta["n_frames_discard"] == 2


def test_default_lambda_is_a_multiple_of_the_monte_carlo_noise_floor(tmp_path):
    """By default lambda = NOISE_FLOOR_MULTIPLIER x the top singular value that unit noise alone
    gives a patch of A^H n (seeded), and reconstructing pure noise with it returns almost nothing."""
    import recon.sense as rs
    from recon.regularizers import noise_floors
    from recon.utils import load_normalized_smaps

    Nx, Ny, Nz, Nc, Nt = 12, 12, 8, 4, 16
    fn_ksp, fn_smaps = _write_synthetic_dataset(tmp_path, Nx, Ny, Nz, Nc, Nt, R=3.0)
    with h5py.File(fn_ksp, "r+") as f:  # unit complex noise on the sampled points, nothing else
        k = f["ksp_epi_zf"][()]
        rng = np.random.default_rng(0)
        noise = (rng.standard_normal(k.shape) + 1j * rng.standard_normal(k.shape)) / np.sqrt(2)
        f["ksp_epi_zf"][...] = np.where(k != 0, noise, 0).astype(k.dtype)
    kw = dict(fn_ksp=fn_ksp, fn_smaps=fn_smaps, patch_sizes=[(4, 4, 4)], strides=[(4, 4, 4)],
              sigma1A=1.0, device=DEVICE, mom="pogm", conv_tol=0.0, niters=60)
    r = run_sense(**kw)
    assert r.meta["lambda_rule"] == "noise floor"
    floor = r.meta["noise_floors"][0]
    assert r.lambdas[0] == pytest.approx(rs.NOISE_FLOOR_MULTIPLIER * floor)
    _, smaps = load_normalized_smaps(fn_smaps, DEVICE)
    A = build_sense(smaps, load_omega(fn_ksp, Nx, Ny, Nz, Nt, DEVICE))
    assert noise_floors(A.A, 1.0, (Nx, Ny, Nz), [(4, 4, 4)])[0] == pytest.approx(floor)
    unregularized = run_sense(**kw, lambda_global=1e-9)
    assert unregularized.meta["lambda_rule"] == "Ong-Lustig"
    assert r.X_recon.norm() < 0.05 * unregularized.X_recon.norm()


@pytest.mark.parametrize("kw, match", [
    (dict(reg="mslr"), "needs patch_sizes"),
    (dict(reg="mslr", patch_sizes=[(4, 4)]), "three positive integers"),
    (dict(reg="mslr", patch_sizes=[(4, 4, 4)], strides=[(6, 6, 6)]), "uncovered voxels"),
    (dict(reg="none", frames=[7]), "not within"),
])
def test_run_sense_rejects_bad_arguments_before_reconstructing(tmp_path, kw, match):
    _, fn_ksp, fn_smaps = _phantom_setup(tmp_path, Nt=2)
    with pytest.raises(ValueError, match=match):
        run_sense(fn_ksp=fn_ksp, fn_smaps=fn_smaps, device=str(DEVICE), **kw)


@pytest.mark.parametrize("args, match", [
    (["--reg", "wavelet-tv", "--patch", "6", "6", "6"], "--patch only applies to --reg mslr"),
    (["--reg", "none", "--init", "x.h5"], "--init only applies to --reg mslr"),
    (["--reg", "mslr", "--lamb-ttv", "1"], "--lamb-ttv only applies to --reg wavelet-tv"),
    (["--reg", "none"], "not found"),
])
def test_command_line_rejects_inapplicable_options(tmp_path, monkeypatch, capsys, args, match):
    from recon import sense

    monkeypatch.setattr("sys.argv", ["sense", str(tmp_path), "seq", *args])
    with pytest.raises(SystemExit):
        sense._cli()
    assert match in capsys.readouterr().err


def test_running_out_of_memory_falls_back_to_lighter_solvers_then_the_cpu(monkeypatch):
    """No device/mom given: GPU with POGM, FPGM, PGM, then the CPU likewise, keeping a
    measured sigma1A; a given device or mom is the only one tried."""
    import recon.sense as rs

    tried = []

    def fake(**kw):
        tried.append((kw["device"].type, kw["mom"], kw.get("sigma1A")))
        kw["_measured"]["sigma1A"] = 1.5
        if len(tried) < 4:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return "done"

    monkeypatch.setattr(rs, "_run_sense_once", fake)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert rs.run_sense(fn_ksp="k", fn_smaps="s", reg="mslr") == "done"
    assert tried == [("cuda", "pogm", None), ("cuda", "fpgm", 1.5), ("cuda", "pgm", 1.5),
                     ("cpu", "pogm", 1.5)]

    tried.clear()
    with pytest.raises(torch.OutOfMemoryError):
        rs.run_sense(fn_ksp="k", fn_smaps="s", reg="mslr", device="cuda", mom="fpgm")
    assert tried == [("cuda", "fpgm", None)]

    tried.clear()
    monkeypatch.setattr(rs, "_run_sense_once", lambda **kw: tried.append(kw["mom"]) or 1 / 0)
    with pytest.raises(ZeroDivisionError):  # other errors are not retried
        rs.run_sense(fn_ksp="k", fn_smaps="s", reg="none")
    assert tried == [None]


def test_recon_h5_has_no_mask_and_the_json_has_the_volume_tr(tmp_path):
    import json

    import h5py

    from recon import sense as rs

    fn_ksp, fn_smaps = _write_synthetic_dataset(tmp_path, 8, 8, 4, 2, 2, R=2.0)
    os.makedirs(tmp_path / "recon", exist_ok=True)
    pre = tmp_path / "recon" / "s_preprocessed.h5"
    os.link(fn_ksp, pre)
    with h5py.File(pre, "a") as f, h5py.File(fn_smaps) as g:
        g.copy("smaps", f)
        f.attrs["fov"], f.attrs["volume_tr"] = (0.08, 0.08, 0.04), 0.42
    out = rs.main(str(tmp_path), "s", "none", niters=2, device=DEVICE)
    with h5py.File(out + ".h5") as f:
        assert "omega" not in f and "X_recon" in f
    assert json.load(open(out + ".json"))["volume_tr"] == 0.42
