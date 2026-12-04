"""recon.unshrink: refitting the kept singular values of an mslr solution."""

import h5py
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mirtorch")

from recon.regularizers import MultiScaleLowRank  # noqa: E402
from recon.sense import run_sense  # noqa: E402
from recon.unshrink import _ScaleBasis  # noqa: E402
from tests._helpers import DEVICE, complex_randn  # noqa: E402
from tests.test_recon_sense import _write_synthetic_dataset  # noqa: E402


def test_synthesis_and_analysis_are_adjoint():
    """<T s, x> = <s, T^H x> (real part) on shifted and mirror-padded grids: CG solves the
    right equations."""
    shape, Nt = (8, 8, 8), 6
    comp = complex_randn(*shape, Nt, seed=1).to(DEVICE)
    for patch, stride, shift in (((4, 4, 4), (4, 4, 4), (1, 3, 2)), ((8, 8, 8), (8, 8, 8), (0, 0, 0)),
                                 ((3, 3, 3), (3, 3, 3), (2, 0, 1))):  # indivisible: mirror-padded
        b = _ScaleBasis(comp, patch, stride, shift, rel_tol=1e-5)
        s = torch.randn_like(b.s0)
        x = complex_randn(*shape, Nt, seed=2).to(DEVICE)
        lhs = float((b.synth(s) * x.conj()).sum().real)
        rhs = float((s * b.analysis(x)).sum())
        assert lhs == pytest.approx(rhs, rel=1e-4)
        # the SVD reproduces the component it was taken from
        assert torch.allclose(b.synth(b.s0), comp, atol=1e-4 * float(comp.abs().max()))


def _write_low_rank_dataset(tmp_path, Nx=12, Ny=12, Nz=8, Nc=4, Nt=10, R=2.0):
    """A rank-2 series (two spatial maps x two time courses), so every patch is rank <= 2,
    undersampled with a random mask per frame, noise-free. Returns (fn_ksp, fn_smaps, x_true)."""
    from recon.operators import build_sense

    smaps = complex_randn(Nc, Nx, Ny, Nz, seed=0)
    smaps = smaps / (smaps.abs().pow(2).sum(0, keepdim=True).sqrt() + 1e-8)
    x_true = complex_randn(Nx, Ny, Nz, 2, seed=1) @ complex_randn(2, Nt, seed=2)
    gen = torch.Generator(device=DEVICE).manual_seed(3)
    omega = torch.rand(Nx, Ny, Nz, Nt, device=DEVICE, generator=gen) > (1 - 1 / R)
    k = int(omega.sum(dim=(0, 1, 2)).min())
    omega = omega & (torch.cumsum(omega.reshape(-1, Nt), dim=0) <= k).reshape(Nx, Ny, Nz, Nt)
    A = build_sense(smaps, omega)
    y = A.apply(x_true)
    dense = torch.zeros(Nx * Ny * Nz, Nc, Nt, dtype=torch.complex64, device=DEVICE)
    for t in range(Nt):
        dense[A.A[t].idx, :, t] = y[:, :, t]
    fn_ksp, fn_smaps = str(tmp_path / "lr_epi_zf.h5"), str(tmp_path / "lr_smaps.h5")
    with h5py.File(fn_ksp, "w") as f:
        f["ksp_epi_zf"] = dense.reshape(Nx, Ny, Nz, Nc, Nt).cpu().numpy()
    with h5py.File(fn_smaps, "w") as f:
        f["smaps"] = smaps.permute(1, 2, 3, 0).contiguous().cpu().numpy()
    return fn_ksp, fn_smaps, x_true


def test_unshrink_undoes_the_shrinkage_on_low_rank_data(tmp_path):
    """Noise-free rank-2 series, undersampled: the soft threshold biases the solution low;
    refitting its singular values lowers the data cost and the error to the truth."""
    fn_ksp, fn_smaps, x_true = _write_low_rank_dataset(tmp_path)
    kw = dict(fn_ksp=fn_ksp, fn_smaps=fn_smaps, patch_sizes=[(4, 4, 4)], strides=[(4, 4, 4)],
              sigma1A=1.0, device=DEVICE, mom="pogm", conv_tol=0.0, niters=100, lambda_global=0.3,
              cycle_spin_seed=None)
    shrunk = run_sense(**kw, unshrink=False)
    un = run_sense(**kw, unshrink=True)
    assert torch.equal(un.X_recon_shrunk, shrunk.X_recon)  # the solver's own solution is kept
    assert un.X_shrunk is None  # one scale: X_recon_shrunk already is it
    assert un.meta["dc_cost_unshrunk"] < 0.5 * un.meta["dc_cost_shrunk"]
    assert un.meta["unshrink_sv_ratio"][0] > 1.0  # singular values grow back
    assert un.meta["unshrink_max_rank"][0] <= 4
    xt = x_true.to(un.X_recon)
    err = lambda x: float((x - xt).norm() / xt.norm())  # noqa: E731
    assert err(un.X_recon) < 0.5 * err(shrunk.X_recon)


def test_unshrunk_files_keep_the_shrunk_solution_and_continue_from_it(tmp_path):
    """save_result writes X_recon_shrunk; fn_init continues from it (the solver's own iterate)."""
    from recon.utils import save_result

    Nx, Ny, Nz, Nc, Nt = 12, 12, 8, 4, 3
    fn_ksp, fn_smaps = _write_synthetic_dataset(tmp_path, Nx, Ny, Nz, Nc, Nt, R=3.0)
    kw = dict(fn_ksp=fn_ksp, fn_smaps=fn_smaps, patch_sizes=[(4, 4, 4)], strides=[(4, 4, 4)],
              sigma1A=1.0, device=DEVICE, mom="pgm", conv_tol=0.0, lambda_global=0.05,
              cycle_spin_seed=None)
    first = run_sense(niters=10, **kw)
    base = str(tmp_path / "first")
    save_result(base, first, fov=(0.2, 0.2, 0.2))
    with h5py.File(base + ".h5") as f:
        assert "X_recon_shrunk" in f and "X_shrunk" not in f
    whole = run_sense(niters=15, unshrink=False, **kw)
    more = run_sense(niters=5, fn_init=base + ".h5", unshrink=False, **kw)
    assert float((more.X_recon - whole.X_recon).norm() / whole.X_recon.norm()) < 1e-5


def test_prox_records_its_grid():
    g = MultiScaleLowRank([(4, 4, 4)], [(4, 4, 4)], (8, 8, 8, 3), cycle_spin_seed=0)
    X = complex_randn(8, 8, 8, 3, seed=0).to(DEVICE)[..., None]
    g.prox(X, 0.1)
    assert len(g.last_shifts) == 1 and all(0 <= s < 4 for s in g.last_shifts[0])


def test_unshrink_out_of_memory_keeps_the_solve_and_does_not_rerun_it(tmp_path, monkeypatch):
    """An out-of-memory error inside unshrink returns the finished (shrunk) solve instead of
    reaching run_sense's fallback, which would restart the whole solve on another device
    (20261117vis, 2026-12-04: 100 GPU iterations lost, the CPU redo at 2040 s/iteration)."""
    import recon.sense as sense

    fn_ksp, fn_smaps, _ = _write_low_rank_dataset(tmp_path)
    kw = dict(fn_ksp=fn_ksp, fn_smaps=fn_smaps, patch_sizes=[(4, 4, 4)], strides=[(4, 4, 4)],
              sigma1A=1.0, conv_tol=0.0, niters=10, lambda_global=0.3, cycle_spin_seed=None)
    plain = run_sense(**kw, device=DEVICE, mom="pogm", unshrink=False)

    def oom(*a, **k):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 4.61 GiB")

    solves = []
    real = sense._run_sense_once
    monkeypatch.setattr(sense, "unshrink_svs", oom)
    monkeypatch.setattr(sense, "_run_sense_once",
                        lambda **k: solves.append(k["device"]) or real(**k))
    # device=None, mom=None: the whole fallback chain (POGM, FPGM, PGM on each device) is armed
    res = sense.run_sense(**kw, device=DEVICE if DEVICE == "cpu" else None, unshrink=True)
    assert len(solves) == 1  # solved once, on the first device
    assert torch.equal(res.X_recon, plain.X_recon) and res.X_recon_shrunk is None
    assert res.meta["unshrunk"] is False and "out of memory" in res.meta["unshrink_error"]


def test_init_with_zero_iterations_unshrinks_a_saved_solve_on_its_grid(tmp_path):
    """--init FILE --niter 0 refits FILE's singular values on the grid of its last prox
    (saved as prox_shifts): the same result as unshrinking at the end of the solve."""
    from recon.utils import save_result

    fn_ksp, fn_smaps, _ = _write_low_rank_dataset(tmp_path)
    kw = dict(fn_ksp=fn_ksp, fn_smaps=fn_smaps, patch_sizes=[(4, 4, 4)], strides=[(4, 4, 4)],
              sigma1A=1.0, device=DEVICE, mom="pgm", conv_tol=0.0, lambda_global=0.3,
              cycle_spin_seed=3)
    direct = run_sense(niters=10, unshrink=True, **kw)
    shrunk = run_sense(niters=10, unshrink=False, **kw)
    base = str(tmp_path / "shrunk")
    save_result(base, shrunk, fov=(0.2, 0.2, 0.2))
    with h5py.File(base + ".h5") as f:
        assert [list(v) for v in f["prox_shifts"][()]] == shrunk.meta["prox_shifts"]
    assert shrunk.meta["prox_shifts"] != [[0, 0, 0]]  # cycle spun: the grid matters
    later = run_sense(niters=0, unshrink=True, fn_init=base + ".h5", **kw)
    assert later.meta["prox_shifts"] == direct.meta["prox_shifts"]
    assert torch.allclose(later.X_recon_shrunk, direct.X_recon_shrunk)
    rel = float((later.X_recon - direct.X_recon).norm() / direct.X_recon.norm())
    assert rel < 1e-4
