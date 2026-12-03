"""params.load_params: keyword overrides reach the derived fields, and an (R, ETL) pair
whose samples don't divide is refused with values that do."""

import re

import numpy as np
import pytest

from params import load_params


def test_overrides_reach_the_derived_fields():
    p = load_params(N=(72, 72, 48), res=3e-3, R=8, duration=20, volume_tr=0.5, Ncoils=8)
    assert (p.Nx, p.Ny, p.Nz, p.Nshots, p.Nframes, p.Ncoils) == (72, 72, 48, 8, 40, 8)
    np.testing.assert_allclose(p.fov, [0.216, 0.216, 0.144])
    assert p.TR == pytest.approx(0.5 / 8)
    assert (p.fov_degre >= p.fov).all()


def test_defaults_are_the_documented_protocol():
    p = load_params()
    assert (p.Nx, p.Ny, p.Nz, p.R, p.ETL, p.Nshots) == (90, 90, 60, 10, 54, 10)
    assert (p.Nframes, p.epi_trajectory, p.excitation) == (119, 'radial', 'water')


def test_indivisible_r_and_etl_suggests_values_that_work():
    with pytest.raises(ValueError, match='not a multiple of ETL') as e:
        load_params(N=(72, 72, 48), res=3e-3)  # 345 samples, ETL 54
    etls = re.search(r'Use ETL = (.*?) with this R', str(e.value)).group(1).split(' or ')
    for etl in etls:
        assert load_params(N=(72, 72, 48), res=3e-3, ETL=int(etl)).Nshots * int(etl) == 345
    for r in re.search(r'or R = (.*?) with this ETL', str(load_error(R=11))).group(1).split(' or '):
        load_params(R=float(r))


def load_error(**kw):
    with pytest.raises(ValueError) as e:
        load_params(**kw)
    return e.value


def test_scan_info_records_the_volume_tr_that_is_played(tmp_path, capsys):
    import hdf5storage

    from sample.gen_sampling_masks import resolve_omegas
    from sequences.ArbEPI import generate_arbepi

    p = load_params(output_dir=str(tmp_path), N=(48, 40, 24), res=4e-3, R=4, ETL=24, TE=30e-3,
                    volume_tr=0.2, duration=0.2)
    with pytest.warns(UserWarning, match='Minimum achievable TR'):
        seq = generate_arbepi(resolve_omegas(p), p)
    volume_tr = hdf5storage.loadmat(str(tmp_path / 'scan_info.mat'))['volume_tr'].item()
    assert volume_tr == pytest.approx(seq.duration()[0] / p.Nframes, rel=1e-6)
    out = capsys.readouterr().out
    assert 'WARNING: volume_tr 0.2000 s is below the minimum' in out


def test_epical_without_scan_info_says_what_to_run(tmp_path):
    from sequences.EPIcal import generate_epical

    with pytest.raises(FileNotFoundError, match='run generate_arbepi'):
        generate_epical(load_params(output_dir=str(tmp_path)))
