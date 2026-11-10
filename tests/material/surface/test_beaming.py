"""Checks for surface coverage, smooth limits, and crater strength scaling."""

from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris import LambertMaterial
from neastris.material import SmoothSurface, surface


pytestmark = pytest.mark.usefixtures('crater_coefficients')


def test_crater_projected_beaming_weights_smooth_and_crater_areas(monkeypatch):
    coverage = 0.4
    crater = np.array([[0.0, 0.0], [0.6, 0.9], [0.4, 1.2]])
    evaluate = Mock(return_value=crater)
    compile_factor = Mock(return_value=evaluate)
    monkeypatch.setattr(
        surface,
        '_compile_projected_beaming_factor',
        compile_factor,
    )
    material = LambertMaterial(
        100.0,
        opening_angle=0.6,
        covering_factor=coverage,
        beaming_strength=2.5,
    )
    solar_mu = np.array([0.2, 0.5, 0.9])
    observer_mu = np.array([-0.2, 0.3, 0.8])
    azimuth = np.array([-0.4, 0.0, 1.2])
    coupling_coefficient = np.array([0.5, 1.0, 2.0])
    wavelength = np.array([5e-6, 10e-6])
    subsolar_temperature = 300.0
    smooth = np.array([[0.0, 0.0], [0.3, 0.3], [0.8, 0.8]])

    for _ in range(2):
        result = material.projected_beaming_factor(
            solar_mu,
            observer_mu,
            azimuth,
            coupling_coefficient=coupling_coefficient,
            subsurface_temperature_ratio=0.8,
            wavelength=wavelength,
            subsolar_temperature=subsolar_temperature,
        )
        assert result.shape == (3, 2)
        assert_allclose(result, (1 - coverage) * smooth + coverage * crater)

    compile_factor.assert_called_once_with(0.6)
    assert evaluate.call_count == 2
    for actual, expected in zip(
        evaluate.call_args.args,
        (
            solar_mu,
            observer_mu,
            azimuth,
            coupling_coefficient / 2.5,
            np.full(3, 0.8),
            wavelength,
            subsolar_temperature,
        ),
    ):
        assert_allclose(actual, expected)


def test_night_beaming_is_smooth_independently_of_crater_coverage():
    coverage = 0.4
    material = LambertMaterial(
        100.0,
        opening_angle=0.6,
        covering_factor=coverage,
    )
    observer = np.array([-0.1, 0.0, 0.7])
    wavelength = np.array([5e-6, 10e-6])
    actual = material.projected_beaming_factor(
        np.array([[-0.2], [-0.8]]),
        observer,
        0.3,
        np.array([1.0]),
        0.8,
        wavelength,
        300.0,
    )

    assert actual.shape == (2, 3, 2)
    assert_allclose(
        actual,
        np.broadcast_to(np.array([0.0, 0.0, 0.7])[..., np.newaxis], (2, 3, 2)),
    )


@pytest.mark.parametrize(
    'angle, coverage',
    [(0.0, 0.7), (0.6, 0.0)],
)
def test_flat_or_uncovered_surface_skips_crater_calculation(
    monkeypatch,
    angle,
    coverage,
):
    compile_factor = Mock(
        side_effect=AssertionError('Crater must not be loaded'),
    )
    monkeypatch.setattr(
        surface,
        '_compile_projected_beaming_factor',
        compile_factor,
    )
    material = LambertMaterial(
        100.0,
        opening_angle=angle,
        covering_factor=coverage,
    )
    args = (
        np.array([0.2, 0.5, 0.9]),
        np.array([-0.2, 0.3, 0.8]),
        np.array([-0.4, 0.0, 1.2]),
        np.array([1.0]),
        0.8,
        np.array([5e-6, 10e-6]),
        300.0,
    )
    result = material.projected_beaming_factor(*args)

    assert result.shape == (3, 1)
    assert_array_equal(result, [[0.0], [0.3], [0.8]])
    compile_factor.assert_not_called()


@pytest.mark.parametrize('attribute', ['opening_angle', 'covering_factor'])
def test_replacing_roughness_with_zero_returns_smooth(
    attribute,
):
    material = LambertMaterial(
        100.0,
        opening_angle=0.4,
        covering_factor=0.7,
    )
    smooth = replace(material, **{attribute: 0.0})
    rough = replace(smooth, **{attribute: getattr(material, attribute)})
    args = (
        np.array([0.5]),
        np.array([0.7]),
        np.array([0.3]),
        np.array([1.0]),
        0.8,
        np.array([5e-6]),
        300.0,
    )

    assert_array_equal(smooth.projected_beaming_factor(*args), [[0.7]])
    assert_allclose(
        rough.projected_beaming_factor(*args),
        material.projected_beaming_factor(*args),
    )


def test_replacing_crater_angle_rebuilds_projected_beaming():
    material = LambertMaterial(
        100.0,
        opening_angle=0.4,
        covering_factor=1.0,
        beaming_strength=2.0,
    )
    updated = replace(material, opening_angle=1.2)
    wavelength = np.array([5e-6, 10e-6])
    args = (
        np.array([0.5]),
        np.array([0.7]),
        np.array([0.3]),
        np.array([1.0]),
        0.8,
        wavelength,
        300.0,
    )

    expected = surface._compile_projected_beaming_factor(1.2)(
        *args[:3],
        args[3] / material.beaming_strength,
        *args[4:],
    )
    assert_allclose(updated.projected_beaming_factor(*args), expected)
    assert not np.allclose(material.projected_beaming_factor(*args), expected)
    assert material == replace(material)


@pytest.mark.parametrize(
    ('solar', 'observer', 'coupling_coefficient', 'expected'),
    [
        (0.4, 0.7, np.array([0.1, 1.0, 10.0]), np.full((3, 1), 0.7)),
        (
            np.ones((2, 1)),
            np.array([-0.1, 0.5, 0.9]),
            np.array([1.0]),
            np.array([[[0.0], [0.5], [0.9]], [[0.0], [0.5], [0.9]]]),
        ),
        (
            np.array([0.4, 0.8]),
            np.array([0.7, -0.3]),
            np.array([[0.1, 0.5, 1.0], [2.0, 0.3, 0.8]]),
            np.array([[[0.7], [0.7], [0.7]], [[0.0], [0.0], [0.0]]]),
        ),
    ],
    ids=['facet-parameters', 'direction-broadcast', 'facet-and-time'],
)
def test_smooth_beaming_preserves_direction_and_parameter_axes(
    solar,
    observer,
    coupling_coefficient,
    expected,
):
    actual = SmoothSurface().projected_beaming_factor(
        solar,
        observer,
        0.3,
        coupling_coefficient,
        0.8,
        np.array([5e-6, 10e-6]),
        300.0,
    )

    assert actual.shape == expected.shape
    assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    ('strength', 'coverage', 'angular_shape'),
    [
        (0.5, 0.4, 'scalar'),
        (2.0, 0.4, 'facet'),
        (0.5, 1.0, 'facet'),
        (2.0, 1.0, 'scalar'),
    ],
)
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
    coupling_coefficient = np.array([[0.1, 0.5, 1.0], [2.0, 0.3, 0.8]])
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
        (coupling_coefficient / strength).ravel(),
        0.8,
        wavelength,
        300.0,
    ).reshape(2, 3, 2)
    expected = (1.0 - coverage) * obs[..., np.newaxis] + coverage * crater

    actual = material.projected_beaming_factor(
        solar,
        observer,
        0.3,
        coupling_coefficient,
        0.8,
        wavelength,
        300.0,
    )

    assert actual.shape == (2, 3, 2)
    assert_allclose(actual, expected, atol=1e-14)
