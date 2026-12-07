"""recon.xslabs: reconstructing in overlapping x-slabs (the fully sampled readout axis).

The data term separates exactly along x, so a slab's operator is the full operator's
restriction (test_slab_data_term_is_exact) and an unregularized solve in slabs equals the
whole-volume solve. The low-rank patches couple neighbours across a cut, so an mslr solve in
slabs is only close to the whole-volume one, and closer with a larger margin. Slab solves
run in subprocesses (python -m recon.xslabs), so these tests exercise that path too."""

import json
import os

import h5py
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mirtorch")

from recon.operators import build_sense_b0  # noqa: E402
from recon.sense import _build_operator, main  # noqa: E402
from recon.utils import load_normalized_smaps, load_omega  # noqa: E402
from recon.xslabs import slab_ranges, write_slab  # noqa: E402

DEVICE = "cpu"  # the solves run in subprocesses; keep them off a shared GPU
SHAPE = (24, 12, 8)
NC, NT = 4, 8


def _write_preprocessed(datdir, seqname="run", b0=True, seed=0, R=3.0):
    """A small preprocessed file: random coils, a low-rank series with noise, one (ky, kz)
    mask per frame (the same at every kx, as in 3D-EPI), echo times along ky, a B0 map."""
    rng = np.random.default_rng(seed)
    Nx, Ny, Nz = SHAPE
    x, y, z = np.meshgrid(*(np.linspace(-1, 1, n) for n in SHAPE), indexing="ij")  # for B0
    # random coils: every voxel well determined, so CG converges in a few hundred iterations
    smaps = rng.standard_normal((*SHAPE, NC)) + 1j * rng.standard_normal((*SHAPE, NC))
    smaps /= np.sqrt((np.abs(smaps) ** 2).sum(-1, keepdims=True))
    maps = rng.standard_normal((3, *SHAPE)) + 1j * rng.standard_normal((3, *SHAPE))
    courses = np.vstack([np.ones(NT), np.sin(np.arange(NT)), np.cos(np.arange(NT) / 2)])
    x_true = np.einsum("rxyz,rt->xyzt", maps, courses).astype(np.complex64)
    K = int(Ny * Nz / R)
    omegas = np.zeros((Ny, Nz, NT), bool)
    for t in range(NT):
        omegas.reshape(-1, NT)[rng.choice(Ny * Nz, K, replace=False), t] = True
    echo = np.broadcast_to((20 + 0.5 * np.arange(Ny))[:, None, None] * 1e-3, (Ny, Nz, NT))
    b0_map = (30 * x + 20 * y * z).astype(np.float32) if b0 else np.zeros(SHAPE, np.float32)

    dev = torch.device(DEVICE)
    smaps_chw = torch.from_numpy(smaps.transpose(3, 0, 1, 2).astype(np.complex64)).to(dev)
    omega = torch.from_numpy(omegas).unsqueeze(0).expand(Nx, -1, -1, -1).to(dev)
    A = build_sense_b0(smaps_chw, omega, torch.from_numpy(b0_map),
                       torch.from_numpy(np.ascontiguousarray(echo, dtype=np.float32)), L=16,
                       nbins=64)
    y_g = A.apply(torch.from_numpy(x_true))  # (K, Nc, Nt)
    y_g = y_g + 0.05 * torch.complex(torch.randn_like(y_g.real), torch.randn_like(y_g.real))
    ksp = torch.zeros(Nx * Ny * Nz, NC, NT, dtype=torch.complex64)
    for t in range(NT):
        ksp[A.A[t].idx, :, t] = y_g[:, :, t]
    os.makedirs(os.path.join(datdir, "recon"), exist_ok=True)
    fn = os.path.join(datdir, "recon", f"{seqname}_preprocessed.h5")
    with h5py.File(fn, "w") as f:
        f["ksp_epi_zf"] = ksp.reshape(Nx, Ny, Nz, NC, NT).numpy()
        f["smaps"] = smaps.astype(np.complex64)
        f["omegas"] = omegas
        f["echo_times"] = np.ascontiguousarray(echo, dtype=np.float32)
        f["b0_map"] = b0_map
        f.attrs["fov"] = np.array([0.24, 0.12, 0.08])
        f.attrs["n_frames_discard"] = 0
    return fn


def test_slab_ranges_tile_x_and_add_the_margin_inside_the_volume():
    assert slab_ranges(216, 2, 20) == [(0, 128, 0, 108), (88, 216, 108, 216)]  # 20261117vis
    # starts on the patch grid (10^3 patches): xs1 from 80, not 88
    assert slab_ranges(216, 2, 20, align=10) == [(0, 128, 0, 108), (80, 216, 108, 216)]
    r = slab_ranges(25, 3, 4)
    assert [k0 for *_, k0, _ in r] == [0, 8, 17] and r[-1][3] == 25
    assert all(x0 == max(0, k0 - 4) and x1 == min(25, k1 + 4) for x0, x1, k0, k1 in r)
    with pytest.raises(ValueError):
        slab_ranges(10, 0, 2)


@pytest.mark.parametrize("b0", [False, True])
def test_slab_data_term_is_exact(tmp_path, b0):
    """A_slab^H y_slab equals (A^H y) on the slab's x range, frame by frame: kx is fully
    sampled, so every factor of A is local in x. With B0 the two operators fit their own time
    segmentation (to the slab's and the full map's histograms), the only difference."""
    fn = _write_preprocessed(str(tmp_path), b0=b0)
    x0, x1 = 5, 17
    fs = write_slab(fn, str(tmp_path / "slab.h5"), x0, x1)
    dev = torch.device(DEVICE)
    out = []
    for f in (fn, fs):
        _, smaps_chw = load_normalized_smaps(f, dev)
        Nx = smaps_chw.shape[1]
        om = load_omega(f, Nx, *SHAPE[1:], NT, dev)
        A = _build_operator(smaps_chw, om, (Nx, *SHAPE[1:]), list(range(NT)), dev, f,
                            f if b0 else None, None, 0.0, 32, 128)
        with h5py.File(f) as h:
            y = torch.from_numpy(h["ksp_epi_zf"][()]).reshape(-1, NC, NT)
        out.append(np.stack([A.A[t].adjoint(y[A.A[t].idx, :, t]).numpy() for t in range(NT)]))
    full, slab = out
    rel = np.linalg.norm(slab - full[:, x0:x1]) / np.linalg.norm(full[:, x0:x1])
    assert rel < (1e-3 if b0 else 1e-5), rel


def _recon(datdir, reg, B0=True, **kw):
    fn = main(datdir, "run", reg, B0=B0, device=DEVICE, **kw)
    with h5py.File(fn + ".h5") as f:
        return fn, f["X_recon"][()], dict(f.attrs)


def test_x_slabs_cg_equals_the_whole_volume_solve(tmp_path):
    """Converged, an unregularized solve in slabs is the whole-volume solve: the problem
    separates along x. (Random coils, so both CG runs converge to the same solution; with smooth
    coils, ill-conditioned, CG stopped at 1e-6 residual left the two 0.4% apart. Without B0,
    whose time segmentation each slab fits to its own field-map histogram.)"""
    datdir = str(tmp_path)
    _write_preprocessed(datdir, R=1.5)
    _, whole, _ = _recon(datdir, "none", B0=False, niters=100, tag="whole")
    fn, slabs, attrs = _recon(datdir, "none", B0=False, niters=100, tag="slabs", x_slabs=3)
    assert slabs.shape == whole.shape
    assert np.linalg.norm(slabs - whole) / np.linalg.norm(whole) < 1e-5  # 3e-7 measured
    meta = json.load(open(fn + ".json"))
    assert [s["keep"] for s in meta["x_slabs"]] == [[0, 8], [8, 16], [16, 24]]
    assert meta["x_margin"] == 0
    assert not os.path.exists(fn + "_xslabs")  # the work directory is removed after the join


def test_x_slabs_mslr_matches_the_whole_volume_away_from_the_cut(tmp_path, capfd):
    """With the same lambda, step size and cycle-spin seed, slab patch grids coincide with the
    whole volume's (slab starts on the patch grid), so the only difference is patches that
    reach past a slab's edge: large at the cut with no margin, gone with three patch widths."""
    datdir = str(tmp_path)
    _write_preprocessed(datdir, R=6, b0=False)
    kw = dict(B0=False, niters=60, mom="pgm", conv_tol=0.0, patch_sizes=[(4, 4, 4)],
              strides=[(4, 4, 4)], cycle_spin_seed=0, unshrink=False, noise_floor_values=[2.5])
    fn_w, whole, aw = _recon(datdir, "mslr", tag="whole", **kw)
    kw["sigma1A"] = float(aw["sigma1A"])

    def worst(x):  # largest relative difference of any x position
        e = np.linalg.norm((x - whole).reshape(SHAPE[0], -1), axis=1)
        return (e / np.linalg.norm(whole.reshape(SHAPE[0], -1), axis=1)).max()

    errs = {}
    for m in (0, 8, 12):
        fn, x, a = _recon(datdir, "mslr", tag=f"m{m}", x_slabs=2, x_margin=m,
                          keep_x_slabs=(m == 8), **kw)
        errs[m] = worst(x)
        lam = json.load(open(fn + ".json"))["lambdas"]
        assert lam == json.load(open(fn_w + ".json"))["lambdas"]
    assert errs[0] > 1e-2 and errs[8] < 2e-3 and errs[12] < 1e-5, errs
    # a rerun with the slabs kept skips their solves
    capfd.readouterr()
    _recon(datdir, "mslr", tag="m8", x_slabs=2, x_margin=8, keep_x_slabs=True, **kw)
    assert capfd.readouterr().out.count("done, skipped") == 2


@pytest.mark.parametrize("kw, match", [
    (dict(reg="wavelet-tv"), "only 'none' and 'mslr'"),
    (dict(reg="mslr", patch_sizes=[SHAPE], strides=[SHAPE]), "spanning all of x"),
])
def test_x_slabs_refuses_regularizers_that_couple_all_of_x(tmp_path, kw, match):
    datdir = str(tmp_path)
    _write_preprocessed(datdir)
    reg = kw.pop("reg")
    with pytest.raises(ValueError, match=match):
        main(datdir, "run", reg, x_slabs=2, device=DEVICE, **kw)
