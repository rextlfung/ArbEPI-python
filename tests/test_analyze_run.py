"""analyze.io / analyze.mask / analyze.run / CLI on a synthetic reconstruction."""

import json

import h5py
import nibabel as nib
import numpy as np
import pytest

from analyze import mask
from analyze.__main__ import main
from analyze.design import ExperimentParams, block_response
from analyze.io import read_recon
from analyze.run import analyze_recon

TR = 1.0
NT = 120
SHAPE = (12, 12, 8)
ONSETS = [10.0, 50.0, 90.0]
DUR = 20.0
ACTIVE = (slice(2, 5), slice(2, 5), slice(2, 5))


@pytest.fixture(scope="module")
def recon_file(tmp_path_factory):
    """Two-scale 'mslr' run: scale 0 a static background with a phase, scale 1 a
    zero-mean local component carrying the activation (+3%) in one corner."""
    rng = np.random.default_rng(0)
    d = tmp_path_factory.mktemp("recon")
    fn = str(d / "run_recon.h5")
    t = (np.arange(NT) + 0.5) * TR
    w = block_response(t, ONSETS, [DUR] * 3)
    w = w - w.mean()
    yy, xx = np.meshgrid(np.arange(12), np.arange(12), indexing="ij")
    obj = ((xx - 5.5) ** 2 + (yy - 5.5) ** 2 < 25).astype(float)[:, :, None] * np.ones(SHAPE)
    phase = np.exp(1j * 0.7)
    X0 = np.repeat((100 * obj * phase)[..., None], NT, -1)
    X1 = np.zeros(SHAPE + (NT,), complex)
    X1[ACTIVE] = 100 * 0.03 * w * phase * 1.0
    noise = 0.5 * (rng.standard_normal(SHAPE + (NT,)) + 1j * rng.standard_normal(SHAPE + (NT,)))
    X1 = X1 + noise * obj[..., None]
    X = np.stack([X0, X1], axis=-1).astype(np.complex64)
    with h5py.File(fn, "w") as f:
        f["X_recon"] = X.sum(-1)
        f["X"] = X
    with open(str(d / "run_recon.json"), "w") as f:
        json.dump({"fov": [0.012 * 2.0, 0.012 * 2.0, 0.008 * 3.0]}, f)  # 2, 2, 3 mm
    return fn


def test_read_recon_scales_and_voxel_size(recon_file):
    rec = read_recon(recon_file, scales=("all",), n_discard=4)
    assert set(rec.series) == {"sum", "scale0", "scale1"}
    assert rec.series["sum"].shape == SHAPE + (NT - 4,)
    assert rec.n_scales == 2
    assert np.allclose(rec.voxel_size_mm, (2.0, 2.0, 3.0))
    # component projections are real, and add up to the magnitude image where the phase is stable
    s = rec.series["scale0"] + rec.series["scale1"]
    assert np.allclose(s[5, 5, 4], rec.series["sum"][5, 5, 4], rtol=0.02)
    with pytest.raises(ValueError):
        read_recon(recon_file, scales=(5,))


def test_analyze_recon_finds_the_activation_in_the_dynamic_scale_only(recon_file, tmp_path):
    p = ExperimentParams.block(TR, ONSETS, DUR)
    brain = np.zeros(SHAPE, bool)
    brain[:, :, :] = True
    out = analyze_recon(recon_file, p, scales=("all",), brain=brain, out_dir=str(tmp_path))
    act = np.zeros(SHAPE, bool)
    act[ACTIVE] = True
    sum_t = out["sum"].t
    assert sum_t[act].mean() > 8
    assert abs(sum_t[~act & (out["sum"].t != 0)]).max() < 6
    # background/foreground separation: the global scale has no task response,
    # the local one has all of it
    assert np.abs(out["scale0"].t[act]).mean() < 3
    assert out["scale1"].t[act].mean() > 8
    # effect size in percent of the voxel's mean signal: 3% peak-to-mean
    assert 1.0 < out["scale1"].psc[act].mean() < 6.0
    assert out["sum"].n_fdr >= act.sum() * 0.8
    for label in ("sum", "scale0", "scale1"):
        for kind in ("t", "psc"):
            img = nib.load(str(tmp_path / f"run_recon_{label}_{kind}.nii.gz"))
            assert img.shape == SHAPE
            assert np.allclose(img.header.get_zooms(), (2.0, 2.0, 3.0))
    t_nii = np.asanyarray(nib.load(str(tmp_path / "run_recon_scale1_t.nii.gz")).dataobj)
    assert t_nii.min() < 0 < t_nii.max()  # signed
    summ = json.load(open(tmp_path / "run_recon_summary.json"))
    assert summ["design"][0] == "task" and summ["design"][-1] == "constant"
    assert summ["scales"]["sum"]["dof"] == NT - len(summ["design"])


def test_threshold_mask_and_mask_file(recon_file, tmp_path):
    rec = read_recon(recon_file)
    m = mask.brain_mask(rec.mean_signal, method="threshold")
    assert m.shape == SHAPE and m.dtype == bool and 0.3 < m.mean() < 0.9
    fn = str(tmp_path / "m.nii.gz")
    nib.save(nib.Nifti1Image(m.astype(np.uint8), np.eye(4)), fn)
    assert (mask.load_mask(fn) == m).all()
    out = analyze_recon(recon_file, ExperimentParams.block(TR, ONSETS, DUR), brain=fn)
    assert out["sum"].n_voxels <= int(m.sum())
    with pytest.raises(ValueError):
        mask.brain_mask(rec.mean_signal, method="nope")


def test_python_bet_returns_a_brain_sized_mask():
    pytest.importorskip("brainextractor")
    n = 40
    g = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"))
    r2 = ((g - n / 2) ** 2 / np.array([12, 14, 11]).reshape(3, 1, 1, 1) ** 2).sum(0)
    vol = np.where(r2 < 1, 100.0, 0.0) + np.random.default_rng(0).uniform(0, 3, (n,) * 3)
    m = mask.bet_python(vol, (3.0, 3.0, 3.0))
    truth = r2 < 1
    dice = 2 * (m & truth).sum() / (m.sum() + truth.sum())
    assert m.shape == vol.shape and dice > 0.8


def test_cli_writes_maps(recon_file, tmp_path, capsys):
    brain = np.ones(SHAPE, np.uint8)
    fn = str(tmp_path / "all.nii.gz")
    nib.save(nib.Nifti1Image(brain, np.eye(4)), fn)
    main(["--recon", recon_file, "--tr", str(TR), "--onsets", *map(str, ONSETS),
          "--duration", str(DUR), "--scales", "sum", "1", "--mask", fn,
          "--out", str(tmp_path / "o"), "--tag", "x"])
    assert (tmp_path / "o" / "x_scale1_psc.nii.gz").exists()
    assert (tmp_path / "o" / "x_sum_t.nii.gz").exists()
    assert not list((tmp_path / "o").glob("*_z.*"))
    assert "scale1: dof" in capsys.readouterr().out


def test_bad_inputs_are_loud(recon_file, tmp_path):
    with pytest.warns(UserWarning, match="outside the run"):
        analyze_recon(recon_file, ExperimentParams.block(TR, [*ONSETS, 1e5], DUR),
                      brain="threshold")
    import shutil

    bare = str(tmp_path / "bare_recon.h5")
    shutil.copy(recon_file, bare)  # without its .json
    with pytest.warns(UserWarning, match="no voxel size"):
        assert read_recon(bare).voxel_size_mm == (1.0, 1.0, 1.0)


def test_scales_all_without_components_is_the_sum(tmp_path):
    fn = str(tmp_path / "plain_recon.h5")
    with h5py.File(fn, "w") as f:
        f["X_recon"] = np.ones(SHAPE + (4,), np.float32)
    assert list(read_recon(fn, scales=("all",), voxel_size_mm=(1, 1, 1)).series) == ["sum"]


def test_tr_defaults_to_the_recons_volume_tr(recon_file, tmp_path):
    import os

    from analyze.__main__ import main as analyze_main
    from analyze.io import volume_tr_from_sidecar

    side = os.path.splitext(recon_file)[0] + ".json"
    meta = json.load(open(side)) if os.path.exists(side) else {}
    json.dump({**meta, "volume_tr": TR}, open(side, "w"))
    assert volume_tr_from_sidecar(recon_file) == TR
    analyze_main(["--recon", recon_file, "--onsets", *map(str, ONSETS), "--duration", str(DUR),
                  "--mask", "threshold", "--voxel-size", "2", "2", "3",
                  "--out", str(tmp_path / "maps")])
    summary = json.load(open(next((tmp_path / "maps").glob("*_summary.json"))))
    assert summary["tr"] == TR
    assert summary["image"] == "X_recon"


def test_read_recon_reads_the_shrunk_image(tmp_path):
    """'<file>::X_recon_shrunk' reads an mslr recon's image before unshrinking, and its
    components from X_shrunk (or, with one scale, the image itself)."""
    fn = str(tmp_path / "u_recon.h5")
    rng = np.random.default_rng(1)
    a = (rng.standard_normal(SHAPE + (6,)) + 1j).astype(np.complex64)
    with h5py.File(fn, "w") as f:
        f["X_recon"] = 2 * a
        f["X"] = (2 * a)[..., None]
        f["X_recon_shrunk"] = a
    plain, shrunk = read_recon(fn, scales=("all",)), read_recon(fn + "::X_recon_shrunk", scales=("all",))
    assert np.allclose(plain.series["sum"], 2 * shrunk.series["sum"])
    assert np.allclose(shrunk.series["scale0"], np.abs(a))
    with pytest.raises(ValueError, match="image must be"):
        read_recon(fn + "::X")


def test_report_is_built_from_the_t_map(recon_file, tmp_path):
    pytest.importorskip("matplotlib")
    from analyze.report import make_report

    out = tmp_path / "x"
    analyze_recon(recon_file, ExperimentParams.block(TR, ONSETS, DUR), brain=np.ones(SHAPE, bool),
                  out_dir=str(out), tag="x")
    gre = str(tmp_path / "gre.h5")
    with h5py.File(gre, "w") as f:
        f["degre/img_echoes"] = np.random.default_rng(1).uniform(1, 2, SHAPE + (2,)).astype(np.float32)
    paradigm = {"task_onset_s": ONSETS[0], "period_s": 40.0, "n_cycles": 3, "on_s": DUR}
    report = make_report(str(out), h5=recon_file, gre_h5=gre, base="x", paradigm=paradigm)
    text = open(report).read()
    assert "t of the FDR survivors" in text and "z of" not in text and "|z" not in text
    m = json.loads((out / "metrics.json").read_text())
    assert m["t_fdr"] > 0 and m["peaks"][0]["t"] > 8
    assert {"t_pearson", "t_fdr_odd"} <= set(m["split_half_odd_even"])
