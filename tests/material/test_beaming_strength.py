"""Checks for crater conduction scaling and time-dependent beaming inputs."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris import Body, ConvexScene, LambertMaterial, Scene
from neastris.material import SmoothSurface, surface


pytestmark = pytest.mark.usefixtures('crater_coefficients')


@pytest.mark.parametrize('strength', [0.5, 2.0])
@pytest.mark.parametrize('coverage', [0.0, 0.4, 1.0])
@pytest.mark.parametrize('angular_shape', ['scalar', 'facet'])
def test_crater_strength_scales_each_facet_and_time(
    strength,
    coverage,
    angular_shape,
):
    material = LambertMaterial(
        100.0,
        opening_angle=0.6,
        covering_factor=coverage,
        beaming_strength=strength,
    )
    normalized_thermal_parameter = np.array([[0.1, 0.5, 1.0], [2.0, 0.3, 0.8]])
    wavelength = np.array([5e-6, 10e-6])
    solar = 0.4 if angular_shape == 'scalar' else np.array([0.4, 0.8])
    observer = 0.7 if angular_shape == 'scalar' else np.array([0.7, 0.3])
    sun = np.broadcast_to(np.atleast_1d(solar)[:, np.newaxis], (2, 3))
    obs = np.broadcast_to(np.atleast_1d(observer)[:, np.newaxis], (2, 3))
    factor = surface._compile_projected_beaming_factor(0.6)
    crater = factor(
        sun.ravel(),
        obs.ravel(),
        0.3,
        (4.0 * normalized_thermal_parameter / strength).ravel(),
        wavelength,
        300.0,
    ).reshape(2, 3, 2)
    expected = (1.0 - coverage) * obs[..., np.newaxis] + coverage * crater

    actual = material.projected_beaming_factor(
        solar,
        observer,
        0.3,
        normalized_thermal_parameter,
        wavelength,
        300.0,
    )

    assert actual.shape == (2, 3, 1 if coverage == 0.0 else 2)
    if coverage == 0.0:
        assert_array_equal(actual[..., 0], obs)
    else:
        assert_allclose(actual, expected, atol=1e-14)


def test_smooth_surface_preserves_time_dependent_parameter_axes():
    actual = SmoothSurface().projected_beaming_factor(
        np.array([0.4, 0.8]),
        np.array([0.7, -0.3]),
        0.3,
        np.array([[0.1, 0.5, 1.0], [2.0, 0.3, 0.8]]),
        np.array([5e-6, 10e-6]),
        300.0,
    )

    assert actual.shape == (2, 3, 1)
    assert_array_equal(actual[..., 0], [[0.7, 0.7, 0.7], [0.0, 0.0, 0.0]])


@pytest.mark.parametrize('scene_type', [ConvexScene, Scene])
def test_material_strength_change_preserves_thermal_caches_and_updates_beaming(
    axis_facets,
    scene_type,
):
    material = LambertMaterial(
        100.0,
        albedo=0.1,
        emissivity=0.9,
        opening_angle=0.6,
        covering_factor=0.7,
        beaming_strength=0.5,
    )
    options = {'n_sampling': 32} if scene_type is Scene else {}
    original = scene_type(
        Body(axis_facets, material, rotation_period=100.0),
        1.0,
        phase_angle=0.5,
        expansion_order=4,
        **options,
    )
    updated = original.with_updated_params(
        material=replace(material, beaming_strength=2.0),
    )
    times = np.array([3.0, 7.0, 13.0])
    wavelength = np.array([5e-6, 10e-6])
    before = original.thermal_intensity(times, wavelength)
    after = updated.thermal_intensity(times, wavelength)

    assert updated.equilibrium_temperature is original.equilibrium_temperature
    assert updated._thermal_response_cache is original._thermal_response_cache
    assert_allclose(
        updated.surface_temperature(times),
        original.surface_temperature(times),
    )
    assert not np.allclose(after, before)
    assert_allclose(original.thermal_intensity(times, wavelength), before)
