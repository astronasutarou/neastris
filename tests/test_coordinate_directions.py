"""Checks for Sun and observer directions in the model frame."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neastris import Body, ConvexScene, LambertMaterial
from neastris.coordinate import (
    observer_direction,
    sun_direction,
)


@pytest.mark.parametrize(
    ('direction_function', 'phase_angle'),
    [
        pytest.param(sun_direction, 0.0, id='sun'),
        pytest.param(observer_direction, -np.pi, id='observer-minus-pi'),
        pytest.param(
            observer_direction,
            -np.pi / 2,
            id='observer-minus-half-pi',
        ),
        pytest.param(observer_direction, 0.0, id='observer-zero'),
        pytest.param(observer_direction, 0.7, id='observer-oblique'),
    ],
)
@pytest.mark.parametrize(
    'phase',
    [
        np.array([]),
        np.array([0.73]),
        np.array([0.0, 0.73, -2.1, 2 * np.pi + 0.73]),
    ],
)
@pytest.mark.parametrize(
    'pole',
    [
        (0.0, np.pi / 2),
        (np.pi / 2, np.pi / 2),
        (0.0, 0.0),
        (0.0, -np.pi / 2),
        (0.4, -0.3),
    ],
)
def test_model_direction_matches_scene_incidence(
    axis_facets,
    direction_function,
    phase_angle,
    phase,
    pole,
):
    body = Body(axis_facets, LambertMaterial(100.0), rotation_period=13.0)
    scene = ConvexScene(body, 1.0, pole=pole, phase_angle=phase_angle)
    times = phase / body.angular_frequency
    if direction_function is sun_direction:
        external_direction = scene.sun_direction
        direction = direction_function(phase, pole)
    else:
        external_direction = scene.observer_direction
        direction = direction_function(phase, pole, phase_angle)
    expected = np.array([
        scene.normals(time) @ external_direction for time in times
    ]).reshape(phase.size, len(body.facets))

    assert direction.shape == (phase.size, 3)
    assert_allclose(
        np.linalg.norm(direction, axis=1), np.ones(phase.size), atol=1e-15
    )
    assert_allclose(
        direction @ body.normals(0.0).T,
        expected,
        atol=1e-15,
    )


def test_sun_direction_rotates_opposite_to_model_spin():
    assert_allclose(
        sun_direction(np.array([np.pi / 2]), (0.0, np.pi / 2)),
        [[0.0, -1.0, 0.0]],
        atol=1e-15,
    )


def test_observer_direction_rotates_opposite_to_model_spin():
    phase = np.array([0.0, np.pi / 2, np.pi])
    assert_allclose(
        observer_direction(phase, (0.0, np.pi / 2), np.pi / 2),
        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
        atol=1e-15,
    )


@pytest.mark.parametrize(
    'phase_angle', [np.nan, np.inf, -np.inf, np.pi + 0.1, -np.pi - 0.1]
)
def test_observer_direction_rejects_invalid_phase_angle(phase_angle):
    with pytest.raises(ValueError, match='phase_angle'):
        observer_direction(np.array([0.0]), (0.0, np.pi / 2), phase_angle)


@pytest.mark.parametrize(
    'direction_function',
    [sun_direction, lambda phase, pole: observer_direction(phase, pole, 0.7)],
    ids=['sun', 'observer'],
)
@pytest.mark.parametrize(
    'phase',
    [
        np.array([0.0, np.nan]),
        np.array([np.inf]),
        np.array([-np.inf]),
        np.array(0.0),
        np.array([[0.0]]),
    ],
)
def test_model_direction_rejects_invalid_phase(direction_function, phase):
    with pytest.raises(ValueError, match='phase'):
        direction_function(phase, (0.0, np.pi / 2))


@pytest.mark.parametrize(
    'direction_function',
    [sun_direction, lambda phase, pole: observer_direction(phase, pole, 0.7)],
    ids=['sun', 'observer'],
)
@pytest.mark.parametrize(
    'pole',
    [
        (0.0,),
        (0.0, 0.0, 0.0),
        [[0.0, 0.0]],
        (np.nan, 0.0),
        (0.0, np.inf),
        (0.0, np.pi),
        (0.0, -np.pi),
    ],
)
def test_model_direction_rejects_invalid_pole(direction_function, pole):
    with pytest.raises(ValueError, match='pole'):
        direction_function(np.array([0.0]), pole)
