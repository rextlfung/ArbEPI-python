"""simulate_fmri.transient: the approach to steady state of a spoiled gradient-echo train."""

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from simulate_fmri.transient import transient_modes, transient_ratio  # noqa: E402


def test_uniform_train_matches_the_closed_form():
    """Mz(n) = Mss + (M0 - Mss)(E cos a)^n for a uniform train started from rest."""
    tr, t1 = 0.05, 1.5
    alpha = np.radians([5.0, 16.0, 40.0])
    f = transient_ratio(np.arange(200) * tr, tr, t1, alpha)
    e = np.exp(-tr / t1)
    mss = (1 - e) / (1 - np.cos(alpha) * e)
    want = (mss + (1 - mss) * (e * np.cos(alpha)) ** np.arange(200)[:, None]) / mss
    np.testing.assert_allclose(f, want, rtol=1e-12)
    assert f[-1] == pytest.approx(np.ones(3), abs=1e-4)  # 5 degrees settles slowly


def test_a_long_gap_restores_full_magnetization():
    tr, t1 = 0.05, 1.5
    t = np.concatenate([np.arange(100) * tr, 100 * tr + 20.0 + np.arange(5) * tr])  # 20 s silent
    f = transient_ratio(t, tr, t1, np.radians([16.0]))[:, 0]
    assert f[100] == pytest.approx(f[0], rel=1e-5)
    assert f[99] == pytest.approx(1.0, abs=1e-3)


def test_modes_reproduce_the_transient_at_every_voxel():
    """The separable modes of one group give back f(n, alpha(r)) - 1 to rel_err."""
    tr = 0.05
    t = np.arange(120) * tr
    flip = torch.linspace(0.02, 0.3, 50).reshape(5, 5, 2)
    modes = transient_modes(t, tr, flip, np.array([1.4, 0.9]), ('gm', 'wm'),
                            np.array([True, False]))
    assert modes and all(m.groups[0] == 1 and m.groups[1] == 0 for m in modes)
    approx = sum(np.outer(m.course, m.weight.numpy().ravel()) for m in modes)
    exact = transient_ratio(t, tr, 1.4, flip.numpy().ravel()) - 1
    assert np.abs(approx - exact).max() < 2e-3 * np.abs(exact).max()
