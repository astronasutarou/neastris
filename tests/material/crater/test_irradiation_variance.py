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
    result = variance_crater.irradiation_variance(0.5)

    assert result.shape == ()
    assert_allclose(result, 0.11, atol=1e-14)


@pytest.mark.parametrize(
    ('opening_angle', 'expected'),
    [
        (0.0, [0.09, 0.08, 0.05]),
        (np.pi / 4, [0.08, 0.09, 0.12]),
        (np.pi / 2, [0.07, 0.10, 0.19]),
    ],
)
def test_irradiation_variance_uses_current_opening_angle_and_input_shape(
    variance_crater,
    opening_angle,
    expected,
):
    variance_crater.opening_angle = opening_angle
    result = variance_crater.irradiation_variance(
        np.array([[0.0, 0.25, 1.0], [1.0, 0.25, 0.0]])
    )

    assert result.shape == (2, 3)
    assert_allclose(result, [expected, expected[::-1]], atol=1e-14)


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
    variance_crater.opening_angle = opening_angle
    with pytest.raises(ValueError, match='must be finite and in'):
        variance_crater.irradiation_variance(solar_mu)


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
        crater, 'irradiation_variance', lambda solar_mu: 1 / 12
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
