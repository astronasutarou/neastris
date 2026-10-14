"""Checks for signed incidence and observer-projection inputs."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris import Body, ConvexScene, Facet, LambertMaterial, Scene


@pytest.mark.parametrize('facet_count', [1, 2, 4])
@pytest.mark.parametrize('pole', [(0.0, np.pi / 2), (0.4, 0.6)])
@pytest.mark.parametrize('expansion_order', [0, 16])
def test_solar_mu_matches_rotating_facets(
    axis_facets, facet_count, pole, expansion_order
):
    facets = axis_facets[:2] + [
        Facet(axis_facets[0].vertices[::-1]),
        Facet(axis_facets[1].vertices[::-1]),
    ]
    scene = ConvexScene(
        Body(facets[:facet_count], LambertMaterial(100.0), 100.0),
        1.0,
        pole=pole,
        expansion_order=expansion_order,
    )
    times = np.linspace(-20, 120, 101)
    expected = np.column_stack([
        scene.normals(time) @ scene.sun_direction for time in times
    ])
    actual = scene.solar_mu(times)
    assert actual.shape == (facet_count, times.size)
    assert np.any(actual < 0.0)
    assert_allclose(actual, expected, atol=1e-15)


@pytest.mark.parametrize('times', [np.array([]), np.array([0]), [0, 1, 2]])
def test_solar_mu_keeps_facet_and_time_axes_without_heating_harmonics(
    axis_facets, times
):
    scene = ConvexScene(
        Body(axis_facets[:1], LambertMaterial(100.0), 100.0),
        1.0,
        expansion_order=0,
    )
    actual = scene.solar_mu(times)
    assert actual.shape == (1, len(times))
    expected = np.cos(scene.body.angular_frequency * np.asarray(times))
    assert_allclose(actual, expected[np.newaxis, ...], atol=1e-15)


@pytest.mark.parametrize('method', ['solar_mu', 'observer_mu'])
@pytest.mark.parametrize('times', [[[0, 1]], [np.nan], [np.inf], [-np.inf]])
def test_incidence_mu_rejects_invalid_times(axis_facets, method, times):
    scene = ConvexScene(
        Body(axis_facets[:1], LambertMaterial(100.0), 100.0), 1.0
    )
    with pytest.raises(ValueError, match='t must'):
        getattr(scene, method)(times)


@pytest.mark.parametrize('facet_count', [1, 3])
@pytest.mark.parametrize('pole', [(0, np.pi / 2), (0.4, -0.2), (0, 0)])
@pytest.mark.parametrize('phase_angle', [0, 0.7, np.pi])
def test_observer_mu_matches_normal_projection(
    axis_facets, facet_count, pole, phase_angle
):
    body = Body(axis_facets[:facet_count], LambertMaterial(100.0), 4.0)
    scene = ConvexScene(body, 1.0, phase_angle, pole=pole)
    times = np.array([4.0, 0.7, -1.0, 2.3, 0.7, 0.0])
    expected = np.column_stack([
        scene.normals(time) @ scene.observer_direction for time in times
    ])
    actual = scene.observer_mu(times)
    assert actual.shape == (facet_count, times.size)
    assert_allclose(actual, expected, atol=1e-15)
    assert_array_equal(body._normals, np.eye(3)[:facet_count])


@pytest.mark.parametrize('facet_count', [1, 3])
@pytest.mark.parametrize('time_count', [0, 1])
def test_observer_mu_keeps_facet_and_time_axes(
    axis_facets, facet_count, time_count
):
    scene = ConvexScene(
        Body(axis_facets[:facet_count], LambertMaterial(100.0), 4.0), 1.0, 0.0
    )
    times = np.ones(time_count)
    actual = scene.observer_mu(times)
    expected = np.broadcast_to(
        np.array([0, -1, 0])[:facet_count, np.newaxis],
        (facet_count, time_count),
    )
    assert actual.shape == (facet_count, time_count)
    assert_allclose(actual, expected, atol=1e-15)


@pytest.mark.parametrize('method', ['solar_mu', 'observer_mu'])
@pytest.mark.parametrize('time', [0.0, np.float64(0.7), np.array(-1.0)])
def test_incidence_mu_accepts_scalar_times(axis_facets, method, time):
    scene = ConvexScene(
        Body(axis_facets, LambertMaterial(100.0), 4.0),
        1.0,
        phase_angle=0.7,
        pole=(0.4, 0.6),
    )
    direction = getattr(
        scene,
        'sun_direction' if method == 'solar_mu' else 'observer_direction',
    )
    expected = (scene.normals(float(time)) @ direction)[..., np.newaxis]

    actual = getattr(scene, method)(time)

    assert actual.shape == (len(axis_facets), 1)
    assert_allclose(actual, expected, atol=1e-15)


@pytest.mark.parametrize(
    ('method', 'mu_method'),
    [
        ('thermal_input_factor', 'solar_mu'),
        ('observer_visibility', 'observer_mu'),
    ],
)
@pytest.mark.parametrize(
    'time',
    [0.0, np.float64(-0.23), np.array(0.5), np.array([]), [-0.23, 0.5]],
)
@pytest.mark.parametrize('order', [0, 3])
def test_convex_scene_visibility_matches_positive_incidence(
    axis_facets,
    method,
    mu_method,
    time,
    order,
):
    scene = ConvexScene(
        Body(axis_facets, LambertMaterial(100.0), 4.0),
        1.0,
        expansion_order=order,
    )
    actual = getattr(scene, method)(time)

    assert actual.shape == (len(axis_facets), np.size(time))
    assert_allclose(
        actual,
        np.maximum(getattr(scene, mu_method)(time), 0.0),
    )


@pytest.mark.parametrize(
    'method', ['thermal_input_factor', 'observer_visibility']
)
@pytest.mark.parametrize('scene_type', [ConvexScene, Scene])
@pytest.mark.parametrize('times', [np.nan, np.inf, -np.inf, [[0.0, 1.0]]])
def test_scene_visibility_rejects_invalid_times(
    axis_facets,
    method,
    scene_type,
    times,
):
    kwargs = {'n_sampling': 64} if scene_type is Scene else {}
    scene = scene_type(
        Body(axis_facets, LambertMaterial(100.0), 4.0), 1.0, **kwargs
    )

    with pytest.raises(ValueError, match='t must'):
        getattr(scene, method)(times)
