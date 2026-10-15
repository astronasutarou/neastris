"""Checks for crater reflection normalized to a flat Lambert facet."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris.material.crater import SphericalCrater


@pytest.fixture
def crater():
    return SphericalCrater(
        solar_mu=0.5,
        opening_angle=np.pi / 2,
        albedo=0.2,
        emissivity=0.85,
        normalized_thermal_parameter=0.5,
        subsurface_temperature_ratio=0.8,
    )


def test_flat_crater_recovers_lambert_reflection(crater):
    flat = replace(crater, opening_angle=0.0)
    observer = np.array([-0.2, 0.0, 0.3, 0.8, 1.0])

    actual = flat.shadowing(observer, 0.7, n_sample=64, seed=37)

    assert_array_equal(actual, [0.0, 0.0, 1.0, 1.0, 1.0])


@pytest.mark.parametrize('albedo', [0.0, 0.2, 0.9])
def test_hemisphere_matches_analytic_normal_reflection(crater, albedo):
    normal = replace(crater, solar_mu=1.0, albedo=albedo)
    # The direct wall integral gives 2/3; the second term sums reflections.
    expected = 2.0 / 3.0 + albedo / (4.0 - 2.0 * albedo)

    actual = normal.shadowing(1.0, 0.3, n_sample=8_192, seed=37)

    assert actual.shape == (1,)
    assert_allclose(actual, expected, atol=0.01, rtol=0.0)


def test_multiple_scattering_illuminates_visible_shadowed_walls(crater):
    # Opposite directions at 60 degrees have disjoint lit and visible walls.
    direct = replace(crater, albedo=0.0).shadowing(
        0.5,
        np.pi,
        n_sample=8_192,
        seed=37,
    )
    scattered = crater.shadowing(0.5, np.pi, n_sample=8_192, seed=37)
    expected = crater.albedo / (4.0 - 2.0 * crater.albedo)

    assert_array_equal(direct, [0.0])
    assert_allclose(scattered, expected, atol=0.002, rtol=0.0)


@pytest.mark.parametrize('solar_mu', [-0.7, 0.0])
def test_unilluminated_crater_shadowing_is_zero(crater, solar_mu):
    night = replace(crater, solar_mu=solar_mu)

    with np.errstate(all='raise'):
        actual = night.shadowing(
            np.array([-0.2, 0.0, 0.4, 1.0]),
            0.7,
            n_sample=64,
            seed=37,
        )

    assert_array_equal(actual, np.zeros(4))


def test_observer_at_or_below_horizon_has_zero_shadowing(crater):
    with np.errstate(all='raise'):
        actual = crater.shadowing(
            np.array([-0.8, 0.0]),
            np.array([0.2, 0.7]),
            n_sample=64,
            seed=37,
        )

    assert_array_equal(actual, np.zeros(2))


@pytest.mark.parametrize(
    ('observer', 'azimuth'),
    [
        (np.array([[0.4, 0.7], [0.9, -0.2]]), 0.6),
        (0.7, np.array([[0.1, 0.3], [0.7, 1.1]])),
        (np.array([0.4, 0.7, 0.9]), np.array([0.1, 0.3, 0.7])),
    ],
)
def test_direction_arrays_pair_and_match_scalar_evaluations(
    crater,
    observer,
    azimuth,
):
    obs, phi = np.broadcast_arrays(
        np.asarray(observer).reshape(-1),
        np.asarray(azimuth).reshape(-1),
    )
    expected = np.concatenate([
        crater.shadowing(mu, angle, n_sample=512, seed=37)
        for mu, angle in zip(obs, phi)
    ])

    actual = crater.shadowing(observer, azimuth, n_sample=512, seed=37)

    assert actual.shape == (obs.size,)
    assert_allclose(actual, expected, rtol=1e-14)


def test_shadowing_is_independent_of_thermal_properties(crater):
    updated = replace(
        crater,
        emissivity=0.5,
        normalized_thermal_parameter=10.0,
        subsurface_temperature_ratio=1.2,
    )
    observer = np.array([0.3, 0.7])
    original = crater.shadowing(observer, 0.7, n_sample=512, seed=37)

    actual = updated.shadowing(observer, 0.7, n_sample=512, seed=37)

    assert_array_equal(actual, original)


def test_shadowing_preserves_empty_direction_arrays(crater):
    actual = crater.shadowing(np.empty(0), 0.7, n_sample=64, seed=37)

    assert actual.shape == (0,)


@pytest.mark.parametrize(
    ('observer', 'azimuth'),
    [
        (-1.1, 0.7),
        (1.1, 0.7),
        (np.nan, 0.7),
        (np.inf, 0.7),
        (0.7, -np.pi - 0.1),
        (0.7, np.pi + 0.1),
        (0.7, np.nan),
        (0.7, np.inf),
    ],
)
def test_shadowing_rejects_invalid_directions(crater, observer, azimuth):
    with pytest.raises(ValueError):
        crater.shadowing(observer, azimuth, n_sample=64, seed=37)


def test_shadowing_rejects_unpaired_directions(crater):
    with pytest.raises(ValueError):
        crater.shadowing(
            np.array([0.3, 0.7]),
            np.array([0.1, 0.3, 0.7]),
            n_sample=64,
            seed=37,
        )


@pytest.mark.parametrize('n_sample', [0, -1, 1.5])
def test_shadowing_rejects_invalid_sample_counts(crater, n_sample):
    with pytest.raises(ValueError, match='n_sample'):
        crater.shadowing(0.7, 0.3, n_sample=n_sample, seed=37)


def test_closed_crater_cannot_be_normalized_to_aperture_area(crater):
    closed = replace(crater, opening_angle=np.pi)

    with pytest.raises(ValueError, match='aperture'):
        closed.shadowing(0.7, 0.3, n_sample=64, seed=37)
