"""Checks for dimensionless thermal depth profiles."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neastris.scene.thermal import _normalized_thermal_profile


def test_normalized_thermal_profile_matches_hyperbolic_formula():
    ds = 0.4
    u = np.geomspace(1e-12, 300.0, 40)[..., np.newaxis]
    L = ds * u
    z = L * np.array([0.0, 0.25, 0.75, 1.0])
    v = (L - z) / ds
    expected = (
        2 * np.cosh(u) * np.cos(u) * np.cosh(v) * np.cos(v)
        + 2 * np.sinh(u) * np.sin(u) * np.sinh(v) * np.sin(v)
    ) / (np.cosh(2 * u) + np.cos(2 * u))

    with np.errstate(all='raise'):
        actual = _normalized_thermal_profile(z, ds, L)

    assert actual.shape == (u.size, 4)
    assert_allclose(actual, expected, rtol=1e-12, atol=3e-14)
    assert_allclose(actual[:, 0], 1.0, rtol=0.0, atol=2e-16)


@pytest.mark.parametrize('u', [1e3, 1e6, 1e8])
def test_normalized_thermal_profile_retains_large_u_depth_decay(u):
    depths = np.array([0.0, 0.1, 1.0, 10.0, 500.0, 1000.0])
    with np.errstate(under='ignore'):
        expected = np.exp(-depths) * np.cos(depths)

    with np.errstate(all='raise'):
        actual = _normalized_thermal_profile(depths, 1.0, u)

    assert np.all(np.isfinite(actual))
    assert_allclose(actual, expected, rtol=1e-13, atol=0.0)
