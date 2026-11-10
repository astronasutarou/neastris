"""Checks for material radiance laws and their directional surface effects."""

from dataclasses import dataclass

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris import LambertMaterial
from neastris.constants import SIGMA_SB
from neastris.emission import Blackbody
from neastris.material import BaseMaterial, LambertBRDF, SmoothSurface
from neastris.material.surface import CraterSurface


@pytest.fixture
def smooth_material():
    """A Lambert material with no crater model."""

    @dataclass(frozen=True)
    class SmoothMaterial(LambertBRDF, SmoothSurface, BaseMaterial):
        pass

    return SmoothMaterial(150.0, albedo=0.2, emissivity=0.8)


@pytest.fixture
def rough_material(crater_coefficients):
    """A partially cratered surface with nonzero beaming strength."""

    return LambertMaterial(
        150.0,
        albedo=0.2,
        emissivity=0.8,
        opening_angle=0.8,
        covering_factor=0.4,
        beaming_strength=2.0,
    )


def test_isotropic_radiance_uses_effective_emissivity_and_preserves_axes(
    rough_material,
):
    temperature = np.array([[200.0, 0.0, 300.0], [250.0, 350.0, -1.0]])
    wavelength = np.array([5e-6, 12e-6])

    with np.errstate(all='raise'):
        actual = rough_material.isotropic_thermal_radiance(
            temperature,
            wavelength,
        )

    expected = rough_material.effective_emissivity * Blackbody(
        temperature[..., np.newaxis],
    )(wavelength)
    assert actual.shape == (2, 3, 2)
    assert_allclose(actual, expected)
    assert_array_equal(actual[0, 1], 0.0)
    assert_array_equal(actual[1, 2], 0.0)


def test_smooth_reflection_uses_incident_irradiance_once(smooth_material):
    irradiance = np.array([[100.0, 200.0, 300.0], [400.0, 500.0, 600.0]])
    solar = np.array([[0.3, 0.7, 0.0], [-0.2, 0.5, 0.8]])
    observer = np.array([[0.8, 0.2, 0.9], [0.3, 0.0, -0.4]])

    actual = smooth_material.reflected_radiance(
        irradiance,
        solar,
        observer,
        0.4,
    )

    expected = irradiance * (0.2 / np.pi)
    expected[(solar <= 0.0) | (observer <= 0.0)] = 0.0
    assert actual.shape == (2, 3)
    assert_allclose(actual, expected)


def test_reflected_radiance_preserves_non_lambert_angular_law():
    @dataclass(frozen=True)
    class AngularMaterial(SmoothSurface, BaseMaterial):
        def brdf(self, μ_in, μ_out, φ):
            return self.albedo / np.pi * (1.0 + μ_in * μ_out * np.cos(φ))

    material = AngularMaterial(100.0, albedo=0.2, emissivity=0.8)
    solar = np.array([0.2, 0.7])
    observer = np.array([0.4, 0.6])
    azimuth = np.array([-0.8, 1.2])

    actual = material.reflected_radiance(300.0, solar, observer, azimuth)

    expected = 60.0 / np.pi * (1.0 + solar * observer * np.cos(azimuth))
    assert_allclose(actual, expected)


@pytest.mark.parametrize('wavelength', [1e-5, np.array([5e-6, 1e-5])])
def test_smooth_thermal_radiance_broadcasts_facet_temperatures_over_time(
    smooth_material,
    wavelength,
):
    temperature = np.array([220.0, 310.0])
    solar = np.array([[0.3, -0.7, 0.5], [-0.2, 0.5, 0.8]])
    observer = np.array([[0.8, 0.2, 0.0], [0.3, -0.4, 0.9]])

    actual = smooth_material.thermal_radiance(
        temperature,
        wavelength,
        solar,
        observer,
        0.3,
        2.0 * np.pi / 100.0,
        350.0,
    )

    expected = np.broadcast_to(
        0.8 * Blackbody(temperature[:, np.newaxis, np.newaxis])(wavelength),
        (2, 3, np.size(wavelength)),
    ).copy()
    expected[observer <= 0.0] = 0.0
    assert actual.shape == expected.shape
    assert_allclose(actual, expected)
    assert np.all(actual[0, 1] > 0.0)  # A warm night side still emits.


def test_scalar_thermal_geometry_preserves_facet_and_spectral_axes(
    smooth_material,
):
    actual = smooth_material.thermal_radiance(
        300.0,
        1e-5,
        0.4,
        0.7,
        0.2,
        0.1,
        350.0,
    )

    assert actual.shape == (1, 1)
    assert_allclose(actual, 0.8 * Blackbody(300.0)(1e-5))


def test_crater_reflection_combines_smooth_and_shadowed_radiance(
    rough_material,
    monkeypatch,
):
    solar = np.array([0.3, 0.6, -0.2, 0.5])
    observer = np.array([0.4, 0.7, 0.5, -0.1])
    ratio = np.array([0.2, 1.5, 2.0, 2.0])
    monkeypatch.setattr(
        CraterSurface,
        'shadowing_factor',
        lambda self, solar_mu, observer_mu, relative_azimuth: np.where(
            solar_mu < 0.5,
            0.2,
            1.5,
        ),
    )

    actual = rough_material.reflected_radiance(
        250.0,
        solar,
        observer,
        0.4,
    )

    expected = 50.0 / np.pi * (0.6 + 0.4 * ratio)
    expected[(solar <= 0.0) | (observer <= 0.0)] = 0.0
    assert_allclose(actual, expected)


def test_crater_radiance_recovers_projected_pattern_without_double_projection(
    rough_material,
    monkeypatch,
):
    temperature = np.array([[200.0, 300.0, 280.0], [0.0, 310.0, 270.0]])
    solar = np.array([[0.4, 0.7, 0.3], [0.5, 0.2, -0.3]])
    observer = np.array([[0.2, 0.8, 0.0], [0.7, -0.2, 0.6]])
    wavelength = np.array([5e-6, 12e-6])
    angular_frequency = 2.0 * np.pi / 100.0
    recorded = {}

    def projected_pattern(
        self,
        solar_mu,
        observer_mu,
        relative_azimuth,
        coupling_coefficient,
        subsurface_temperature_ratio,
        wavelengths,
        subsolar_temperature,
    ):
        recorded['coupling_coefficient'] = coupling_coefficient.copy()
        recorded['bath_ratio'] = subsurface_temperature_ratio.copy()
        recorded['subsolar_temperature'] = subsolar_temperature
        return np.maximum(observer_mu, 0.0)[..., np.newaxis] * np.array(
            [1.5, 0.7],
        )

    monkeypatch.setattr(
        CraterSurface,
        'projected_beaming_factor',
        projected_pattern,
    )
    with np.errstate(all='raise'):
        actual = rough_material.thermal_radiance(
            temperature,
            wavelength,
            solar,
            observer,
            0.4,
            angular_frequency,
            360.0,
        )

    isotropic = rough_material.effective_emissivity * Blackbody(
        temperature[..., np.newaxis],
    )(wavelength)
    expected = isotropic * [1.5, 0.7]
    expected[observer <= 0.0] = 0.0
    assert_allclose(actual, expected)
    # Radiance times projected area must recover the projected angular law.
    areas = np.array([[2.0], [3.0]])
    projected_area = areas * np.maximum(observer, 0.0)
    assert_allclose(
        actual * projected_area[..., np.newaxis],
        isotropic * projected_area[..., np.newaxis] * [1.5, 0.7],
    )
    active = temperature > 0.0
    expected_coupling_coefficient = np.zeros_like(temperature)
    expected_coupling_coefficient[active] = (
        150.0
        * np.sqrt(angular_frequency / 2.0)
        / (0.8 * SIGMA_SB * 360.0**3)
    )
    assert_allclose(
        recorded['coupling_coefficient'], expected_coupling_coefficient
    )
    assert recorded['subsolar_temperature'] == 360.0
    assert_allclose(recorded['bath_ratio'], temperature / 360.0)
    assert_array_equal(actual[1, 0], 0.0)
