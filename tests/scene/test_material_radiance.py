"""Checks for scenes using surface-independent material radiance interfaces."""

from dataclasses import dataclass

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neastris import Body, ConvexScene, Scene
from neastris.material import BaseMaterial


@dataclass(frozen=True)
class DirectionalMaterial(BaseMaterial):
    """A directional emitter with no crater-specific surface interface."""

    @property
    def effective_emissivity(self):
        return self.emissivity

    def brdf(self, μ_in, μ_out, φ):
        return np.full(
            np.broadcast_shapes(μ_in.shape, μ_out.shape, φ.shape),
            self.albedo / np.pi,
        )

    def reflected_radiance(
        self, *, irradiance, solar_mu, observer_mu, relative_azimuth
    ):
        pattern = 1.0 + 0.2 * solar_mu + 0.3 * np.sin(relative_azimuth)
        active = (solar_mu > 0.0) & (observer_mu > 0.0)
        return np.where(
            active, irradiance * self.albedo / np.pi * pattern, 0.0
        )

    def thermal_radiance(
        self,
        *,
        temperature,
        wavelength,
        solar_mu,
        observer_mu,
        relative_azimuth,
        angular_frequency,
        subsolar_temperature,
    ):
        assert temperature.shape == solar_mu.shape == observer_mu.shape
        assert relative_azimuth.shape == temperature.shape
        assert wavelength.ndim == 1
        assert np.isscalar(angular_frequency)
        assert np.isscalar(subsolar_temperature)
        pattern = 1.0 + 0.2 * solar_mu + 0.3 * np.sin(relative_azimuth)
        return np.where(
            observer_mu[..., np.newaxis] > 0.0,
            self.isotropic_thermal_radiance(temperature, wavelength)
            * pattern[..., np.newaxis]
            * (wavelength / 1e-5)
            * angular_frequency
            * (subsolar_temperature / 300.0),
            0.0,
        )


@pytest.mark.parametrize('scene_type', [ConvexScene, Scene])
@pytest.mark.parametrize(
    ('facet_count', 'times', 'wavelengths', 'phase_angle'),
    [
        (1, 0.25, 5e-6, -0.7),
        (3, np.array([0.0, 0.25, 0.75, 2.5]), np.array([5e-6, 10e-6]), 0.7),
        (3, np.array([0.25]), np.array([3e-6, 5e-6, 10e-6, 20e-6]), -0.7),
        (3, np.array([0.0, 0.25, 0.75]), np.array([5e-6, 10e-6, 20e-6]), 0.7),
        (1, np.array([]), np.array([5e-6, 10e-6]), 0.7),
        (3, np.array([0.25, 0.75]), np.array([]), -0.7),
    ],
    ids=[
        'scalar',
        'unequal-axes',
        'single-time',
        'equal-axes',
        'empty-times',
        'empty-wavelengths',
    ],
)
def test_scene_delegates_directional_radiance_without_crater_interfaces(
    unequal_area_facets,
    scene_type,
    facet_count,
    times,
    wavelengths,
    phase_angle,
):
    material = DirectionalMaterial(100.0, albedo=0.2, emissivity=0.8)
    body = Body(
        unequal_area_facets[:facet_count],
        material,
        rotation_period=4.0,
    )
    options = {'n_sampling': 32} if scene_type is Scene else {}
    scene = scene_type(
        body,
        1.0,
        phase_angle=phase_angle,
        pole=(0.4, 0.6),
        expansion_order=4,
        **options,
    )
    wavelength = np.atleast_1d(wavelengths)
    solar_mu = scene.solar_mu(times)
    observer_mu = scene.observer_mu(times)
    pattern = (
        1.0 + 0.2 * solar_mu + 0.3 * np.sin(scene.relative_azimuth(times))
    )
    area = scene.projected_area(times)
    expected_reflection = np.where(
        (solar_mu > 0.0) & (observer_mu > 0.0),
        scene.solar_flux
        * scene.thermal_input_factor(times)
        * material.albedo
        / np.pi
        * pattern
        * area,
        0.0,
    )
    isotropic = scene.isotropic_thermal_radiance(times, wavelength)
    expected_radiance = np.where(
        observer_mu[..., np.newaxis] > 0.0,
        isotropic
        * pattern[..., np.newaxis]
        * (wavelength / 1e-5)
        * body.angular_frequency
        * (scene.subsolar_temperature / 300.0),
        0.0,
    )

    with np.errstate(all='raise'):
        reflection = scene.reflected_intensity(times)
        radiance = scene.thermal_radiance(times, wavelengths)
        intensity = scene.thermal_intensity(times, wavelengths)

    expected_shape = (facet_count, np.size(times), wavelength.size)
    assert reflection.shape == expected_shape[:2]
    assert radiance.shape == intensity.shape == expected_shape
    assert_allclose(reflection, expected_reflection)
    assert_allclose(radiance, expected_radiance)
    assert_allclose(intensity, expected_radiance * area[..., np.newaxis])
