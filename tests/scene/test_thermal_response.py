"""Checks for precomputed harmonic temperature amplitudes and delays."""

from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris import Body, ConvexScene, LambertMaterial, Scene
from neastris.scene import convex
from neastris.scene.thermal import _normalized_thermal_profile


def _thermal_call_counts(amplitude, delay, solve):
    """Count scalar-response evaluations and coupled harmonic batches."""

    return (
        amplitude.call_count,
        delay.call_count,
        sum(call.args[0].ndim == 3 for call in solve.call_args_list),
    )


@pytest.fixture(params=[ConvexScene, Scene])
def scene_factory(request, axis_facets):
    """Construct either illumination model with matching thermal settings."""

    def create(facet_count=3, order=3, pole=(0.4, 0.6)):
        kwargs = {'n_sampling': 64} if request.param is Scene else {}
        return request.param(
            Body(axis_facets[:facet_count], LambertMaterial(200.0), 100.0),
            1.0,
            subsurface_depth=0.001,
            expansion_order=order,
            pole=pole,
            **kwargs,
        )

    return create


@pytest.mark.parametrize(('facet_count', 'order'), [(1, 3), (3, 3), (3, 0)])
def test_response_matrices_are_ready_at_initialization(
    scene_factory,
    facet_count,
    order,
    monkeypatch,
):
    amplitude = Mock(wraps=convex._thermal_amplitude)
    delay = Mock(wraps=convex._thermal_delay)
    solve = Mock(wraps=np.linalg.solve)
    monkeypatch.setattr(convex, '_thermal_amplitude', amplitude)
    monkeypatch.setattr(convex, '_thermal_delay', delay)
    monkeypatch.setattr(np.linalg, 'solve', solve)

    scene = scene_factory(facet_count, order)
    cache = scene._thermal_response_cache
    assert cache is not None
    assert cache[0].shape == cache[1].shape == (facet_count, order)
    for matrix in cache:
        assert not matrix.flags.writeable
    initial_counts = _thermal_call_counts(amplitude, delay, solve)
    expected_counts = (0, 0, 1) if isinstance(scene, Scene) else (1, 1, 0)
    assert initial_counts == (expected_counts if order else (0, 0, 0))

    scene.temperature_profile([0.0, 17.0], [0.0, 0.0003])
    scene.surface_temperature([5.0])
    scene.temperature_shift
    scene.temperature_profile([], [0.0])
    scene.temperature_profile([0.0], [])

    assert _thermal_call_counts(amplitude, delay, solve) == initial_counts
    assert scene._thermal_response_cache is cache


def test_cached_response_preserves_harmonic_temperature_solution(
    scene_factory,
):
    scene = scene_factory(facet_count=1)
    times = np.array([-15.0, 0.0, 17.0])
    depths = np.array([0.0, 0.0003, scene.subsurface_depth])
    t0 = scene.equilibrium_temperature
    material = scene.body.material
    radiative = 4 * material.emissivity * 5.670374419e-8 * t0**3
    expected = np.broadcast_to(
        t0[..., np.newaxis, np.newaxis], (t0.size, times.size, depths.size)
    ).copy()

    for order in range(1, scene.expansion_order + 1):
        coeff, phase = scene._harmonic_parameters(order)
        frequency = order * scene.body.angular_frequency
        conduction = material.thermal_inertia * np.sqrt(frequency / 2)
        amplitude = np.where(
            t0 > 0,
            scene.thermal_input
            * coeff
            / np.hypot(radiative + conduction, conduction),
            0.0,
        )
        delay = np.where(
            t0 > 0, np.arctan2(conduction, radiative + conduction), 0.0
        )
        skin_depth = np.sqrt(2 * material.thermal_diffusivity / frequency)
        if order == 1:
            shift = -0.75 * np.divide(
                amplitude**2,
                t0,
                out=np.zeros_like(t0),
                where=t0 > 0,
            )
            expected += shift[..., np.newaxis, np.newaxis]
        expected += (
            amplitude[..., np.newaxis, np.newaxis]
            * _normalized_thermal_profile(
                depths,
                skin_depth,
                scene.subsurface_depth,
            )[np.newaxis, np.newaxis, ...]
            * np.cos(
                frequency * times[np.newaxis, ..., np.newaxis]
                - (phase + delay)[..., np.newaxis, np.newaxis]
            )
        )

    assert_allclose(
        scene.temperature_profile(times, depths),
        expected,
        rtol=1e-12,
        atol=1e-10,
    )


@pytest.mark.parametrize(
    ('name', 'value'),
    [('thermal_inertia', 400.0), ('emissivity', 0.9), ('albedo', 0.1)],
)
def test_material_change_refreshes_response_once(
    scene_factory,
    monkeypatch,
    name,
    value,
):
    scene = scene_factory()
    times, depths = np.array([5.0, 15.0]), np.array([0.0, 0.0003])
    before = scene.temperature_profile(times, depths)
    before_shift = scene.temperature_shift
    coefficients, phase = scene._fourier_parameters()
    amplitude = Mock(wraps=convex._thermal_amplitude)
    delay = Mock(wraps=convex._thermal_delay)
    solve = Mock(wraps=np.linalg.solve)
    monkeypatch.setattr(convex, '_thermal_amplitude', amplitude)
    monkeypatch.setattr(convex, '_thermal_delay', delay)
    monkeypatch.setattr(np.linalg, 'solve', solve)

    updated = scene.with_updated_params(
        material=replace(scene.body.material, **{name: value})
    )
    after = updated.temperature_profile(times, depths)
    updated.temperature_shift
    assert_allclose(updated.temperature_profile(times, depths), after)
    expected_counts = (0, 0, 1) if isinstance(scene, Scene) else (1, 1, 0)
    assert _thermal_call_counts(amplitude, delay, solve) == expected_counts
    assert not np.allclose(after, before)
    assert_allclose(after, replace(updated).temperature_profile(times, depths))
    assert_allclose(scene.temperature_profile(times, depths), before)
    assert updated._fourier_parameters()[0] is coefficients
    assert updated._fourier_parameters()[1] is phase
    if name == 'thermal_inertia':
        assert np.any(updated.temperature_shift > before_shift)
    if name == 'albedo':
        assert updated.thermal_input == pytest.approx(
            scene.solar_flux * (1.0 - value)
        )


@pytest.mark.parametrize('name', ['density', 'specific_heat_capacity'])
def test_diffusivity_change_reuses_amplitudes_and_updates_depth_profile(
    scene_factory,
    name,
):
    scene = scene_factory()
    times, depths = np.array([5.0, 15.0]), np.array([0.0, 0.0003])
    before = scene.temperature_profile(times, depths)
    cache = scene._thermal_response_cache
    material = scene.body.material
    updated = scene.with_updated_params(
        material=replace(material, **{name: 2 * getattr(material, name)})
    )

    after = updated.temperature_profile(times, depths)

    assert updated._thermal_response_cache is cache
    assert_allclose(after[:, :, 0], before[:, :, 0])
    assert not np.allclose(after[:, :, 1], before[:, :, 1])
    assert_allclose(after, replace(updated).temperature_profile(times, depths))
    assert_allclose(scene.temperature_profile(times, depths), before)


def test_dark_facets_have_finite_zero_thermal_response(scene_factory):
    with np.errstate(all='raise'):
        scene = scene_factory(facet_count=1, pole=(0.0, 0.0))
        amplitude, delay = scene._thermal_response_parameters()
        profile = scene.temperature_profile([0.0, 17.0], [0.0, 0.0003])

    assert scene.equilibrium_temperature[0] == 0.0
    assert_array_equal(amplitude[0], np.zeros(3))
    assert_array_equal(delay[0], np.zeros(3))
    assert_array_equal(profile[0], np.zeros((2, 2)))
