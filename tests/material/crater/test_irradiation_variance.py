"""Checks for the crater irradiation-variance polynomial."""

import h5py
import numpy as np
import pytest
from numpy.testing import assert_allclose

from neastris.material import crater as crater_module
from neastris.material.crater import SphericalCrater


@pytest.fixture
def variance_crater(tmp_path, monkeypatch):
    directory = tmp_path / 'data'
    directory.mkdir()
    resource = directory / 'irradiation_variance.h5'
    with h5py.File(resource, 'w') as output:
        output['coefficients'] = [[0.1, 0.02], [0.03, 0.04]]
    monkeypatch.setattr(crater_module, 'files', lambda package: tmp_path)
    crater = SphericalCrater(
        solar_mu=0.7,
        opening_angle=np.pi / 3,
        albedo=0.15,
        emissivity=0.85,
        coupling_coefficient=0.5,
        subsurface_temperature_ratio=np.pi ** (-1 / 4),
    )
    resource.unlink()
    return crater


def test_irradiation_variance_uses_coefficients_loaded_at_construction(
    variance_crater,
):
    result = variance_crater.irradiation_variance(np.pi / 4, 0.5)

    assert result.shape == ()
    assert_allclose(result, 0.1, atol=1e-14)


def test_irradiation_variance_broadcasts_and_preserves_coordinate_order(
    variance_crater,
):
    result = variance_crater.irradiation_variance(
        np.array([[0.0], [np.pi / 4], [np.pi / 2]]),
        np.array([0.0, 0.25, 1.0]),
    )

    assert result.shape == (3, 3)
    assert_allclose(
        result,
        [[0.09, 0.08, 0.05], [0.08, 0.09, 0.12], [0.07, 0.10, 0.19]],
        atol=1e-14,
    )


@pytest.mark.parametrize(
    ('opening_angle', 'solar_mu'),
    [
        (-0.01, 0.5),
        (np.pi / 2 + 0.01, 0.5),
        (0.4, -0.01),
        (0.4, 1.01),
        (np.nan, 0.5),
        (0.4, np.inf),
    ],
)
def test_irradiation_variance_rejects_values_outside_its_domain(
    variance_crater,
    opening_angle,
    solar_mu,
):
    with pytest.raises(ValueError, match='must be finite and in'):
        variance_crater.irradiation_variance(opening_angle, solar_mu)


def test_second_order_correction_satisfies_nonuniform_wall_heat_balance(
    monkeypatch,
):
    crater = SphericalCrater(
        solar_mu=1.0,
        opening_angle=np.pi / 2,
        albedo=0.15,
        emissivity=0.85,
        coupling_coefficient=0.5,
        subsurface_temperature_ratio=np.pi ** (-1 / 4),
    )
    # At solar zenith, m0 is uniform in [0, 1], with variance 1/12.
    monkeypatch.setattr(
        crater, 'irradiation_variance', lambda opening_angle, solar_mu: 1 / 12
    )
    nodes, weights = np.polynomial.legendre.leggauss(3)
    theta = np.arccos((nodes + 1) / 2)
    weights = weights / 2
    d1 = crater.d1(theta, 0.0)
    d2 = crater.d2(theta, 0.0)
    beta = crater.crater_thermal_coupling
    mean_d1_squared = np.sum(weights * d1**2)
    mean_d2 = np.sum(weights * d2)

    residual = (
        (4 + crater.coupling_coefficient) * d2
        - 4 * beta * mean_d2
        + 6 * (d1**2 - beta * mean_d1_squared)
    )
    assert_allclose(residual, 0.0, atol=1e-14)


@pytest.mark.parametrize('solar_mu', [-0.5, 0.0])
def test_unilluminated_wall_has_exactly_zero_irradiation_variance(
    variance_crater,
    solar_mu,
):
    variance_crater.solar_mu = solar_mu
    theta = np.array([0.0, np.pi / 6, np.pi / 3])
    d1 = variance_crater.d1(theta, 0.0)
    d2 = variance_crater.d2(theta, 0.0)
    escape = 1 - variance_crater.crater_thermal_coupling

    assert_allclose(d2, d2[0], atol=1e-14)
    assert_allclose(
        (4 * escape + variance_crater.coupling_coefficient) * d2
        + 6 * escape * d1**2,
        0.0,
        atol=1e-14,
    )
