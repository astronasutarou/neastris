"""Checks for analytic crater fields and mutable irradiation parameters."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris.material.crater import SphericalCrater


def test_hemispherical_crater_matches_reference_thermal_field():
    crater = SphericalCrater(
        np.cos(np.pi / 6),
        np.pi / 2,
        albedo=0.1,
        emissivity=0.9,
        normalized_thermal_parameter=0.5,
        subsurface_temperature_ratio=0.8,
    )

    assert_allclose(crater.m0(np.pi / 6, np.pi), 1.0)
    assert_allclose(crater.u4(np.pi / 6, np.pi), 1.0 + np.sqrt(3) / 4)


@pytest.mark.parametrize(
    ('theta', 'phi'),
    [
        (np.array(0.0), np.array(0.5)),
        (np.zeros((2, 1)), np.array([0.0, 0.5, 1.0])),
        (np.empty((1, 0)), np.ones((2, 1))),
    ],
    ids=['scalar', 'broadcast', 'empty'],
)
def test_flat_crater_fields_have_the_broadcast_shape(theta, phi):
    crater = SphericalCrater(
        0.6,
        0.0,
        albedo=0.2,
        emissivity=0.85,
        normalized_thermal_parameter=0.5,
        subsurface_temperature_ratio=0.8,
    )
    shape = np.broadcast_shapes(theta.shape, phi.shape)

    for result, value in (
        (crater.visibility(theta, phi, 0.8, 0.5), 0.8),
        (crater.m0(theta, phi), 0.6),
        (crater.u4(theta, phi), 0.6),
    ):
        assert isinstance(result, np.ndarray)
        assert result.shape == shape
        assert_allclose(result, np.full(shape, value))


def test_visibility_includes_rim_shadowing_and_observer_azimuth():
    crater = SphericalCrater(
        0.5,
        np.pi / 2,
        albedo=0.2,
        emissivity=0.85,
        normalized_thermal_parameter=0.5,
        subsurface_temperature_ratio=0.8,
    )
    theta = np.array([0.0, np.pi / 3, np.pi / 3, 2 * np.pi / 3])
    phi = np.array([0.0, 0.0, np.pi, np.pi])

    assert_allclose(
        crater.visibility(theta, phi, 0.5, 0.0),
        [0.0, 0.0, 1.0, 0.0],
    )
    assert_allclose(
        crater.visibility(theta, phi, 0.5, np.pi),
        [0.0, 1.0, 0.0, 0.0],
    )


@pytest.mark.parametrize('mu_sun', [-0.5, 0.0])
def test_unilluminated_crater_has_no_instantaneous_thermal_field(mu_sun):
    crater = SphericalCrater(
        mu_sun,
        np.pi / 2,
        albedo=0.2,
        emissivity=0.85,
        normalized_thermal_parameter=0.5,
        subsurface_temperature_ratio=0.8,
    )
    theta = np.array([0.0, np.pi / 6, np.pi / 3])
    phi = np.array([0.0, np.pi, np.pi / 2])

    assert_array_equal(crater.m0(theta, phi), np.zeros(3))
    assert_array_equal(crater.u4(theta, phi), np.zeros(3))
    assert np.all(crater.visibility(theta, phi, 1.0, 0.0) > 0.0)


def test_unilluminated_crater_perturbations_satisfy_heat_bath_balance():
    crater = SphericalCrater(
        0.0,
        np.pi / 2,
        albedo=0.2,
        emissivity=0.8,
        normalized_thermal_parameter=0.5,
        subsurface_temperature_ratio=0.8,
    )
    theta = np.array([0.0, np.pi / 3])
    phi = np.array([0.0, np.pi / 2])
    d1 = crater.d1(theta, phi)
    d2 = crater.d2(theta, phi)
    u_b = crater.subsurface_temperature_ratio
    radiative_escape = 1.0 - crater.crater_thermal_coupling
    linear_response = (
        4.0 * radiative_escape * u_b**3
        + 4.0 * crater.normalized_thermal_parameter
    )

    # Taylor coefficients of the uniform wall's radiative/conductive balance.
    assert_allclose(
        linear_response * d1 + radiative_escape * u_b**4,
        0.0,
        atol=1e-14,
    )
    assert_allclose(
        linear_response * d2 + 6.0 * radiative_escape * u_b**2 * d1**2,
        0.0,
        atol=1e-14,
    )


@pytest.mark.parametrize(
    ('name', 'value'),
    [
        ('solar_mu', 0.35),
        ('opening_angle', np.pi / 3),
        ('albedo', 0.25),
        ('emissivity', 0.65),
        ('normalized_thermal_parameter', 2.0),
        ('subsurface_temperature_ratio', 0.95),
    ],
)
def test_changing_crater_attributes_updates_the_fields(name, value):
    parameters = {
        'solar_mu': np.cos(np.pi / 6),
        'opening_angle': np.pi / 2,
        'albedo': 0.1,
        'emissivity': 0.9,
        'normalized_thermal_parameter': 0.5,
        'subsurface_temperature_ratio': 0.8,
    }
    crater = SphericalCrater(**parameters)
    theta = np.array([0.0, np.pi / 6, np.pi / 3])
    phi = np.array([0.0, np.pi, np.pi / 2])
    previous = crater.t1(theta, phi)

    setattr(crater, name, value)
    reference = SphericalCrater(**{**parameters, name: value})

    assert not np.allclose(crater.t1(theta, phi), previous)
    assert_allclose(crater.t1(theta, phi), reference.t1(theta, phi))
    assert_allclose(crater.u4(theta, phi), reference.u4(theta, phi))
    assert_allclose(crater.m0(theta, phi), reference.m0(theta, phi))
    assert_allclose(
        crater.visibility(theta, phi, 0.6, 0.3),
        reference.visibility(theta, phi, 0.6, 0.3),
    )


@pytest.mark.parametrize(
    ('name', 'value'),
    [
        ('solar_mu', -1.1),
        ('solar_mu', 1.1),
        ('solar_mu', np.nan),
        ('opening_angle', -0.1),
        ('opening_angle', np.pi + 0.1),
        ('opening_angle', np.inf),
        ('albedo', -0.1),
        ('albedo', 1.0),
        ('albedo', np.nan),
        ('emissivity', 0.0),
        ('emissivity', 1.1),
        ('emissivity', np.inf),
        ('normalized_thermal_parameter', 0.0),
        ('normalized_thermal_parameter', -0.1),
        ('normalized_thermal_parameter', np.nan),
        ('normalized_thermal_parameter', np.inf),
        ('normalized_thermal_parameter', np.array([0.5])),
        ('subsurface_temperature_ratio', 0.0),
        ('subsurface_temperature_ratio', -0.1),
        ('subsurface_temperature_ratio', np.nan),
        ('subsurface_temperature_ratio', np.inf),
        ('subsurface_temperature_ratio', np.array([0.8])),
    ],
)
def test_crater_rejects_invalid_parameters_at_construction_and_evaluation(
    name,
    value,
):
    parameters = {
        'solar_mu': 0.6,
        'opening_angle': np.pi / 2,
        'albedo': 0.2,
        'emissivity': 0.85,
        'normalized_thermal_parameter': 0.5,
        'subsurface_temperature_ratio': 0.8,
    }
    with pytest.raises(ValueError):
        SphericalCrater(**{**parameters, name: value})

    crater = SphericalCrater(**parameters)
    setattr(crater, name, value)
    with pytest.raises(ValueError):
        crater.u4(0.0, 0.0)


@pytest.mark.parametrize(
    ('name', 'value'),
    [
        ('theta', -0.1),
        ('phi', np.nan),
        ('mu0', -1.1),
        ('mu0', 1.1),
        ('mu0', np.nan),
        ('phi0', np.inf),
    ],
)
def test_visibility_rejects_invalid_wall_coordinates_and_directions(
    name,
    value,
):
    crater = SphericalCrater(
        0.6,
        np.pi / 2,
        albedo=0.2,
        emissivity=0.85,
        normalized_thermal_parameter=0.5,
        subsurface_temperature_ratio=0.8,
    )
    parameters = {'theta': 0.0, 'phi': 0.0, 'mu0': 0.8, 'phi0': 0.0}

    with pytest.raises(ValueError):
        crater.visibility(**{**parameters, name: value})
