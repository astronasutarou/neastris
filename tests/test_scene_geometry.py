"""Checks for scene placement, directions, and geometric arguments."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from astris import Body, ConvexScene, LambertMaterial


@pytest.mark.parametrize(
    ('pole', 'expected'),
    [
        ((0, 0), [1, 0, 0]),
        ((np.pi / 2, 0), [0, 1, 0]),
        ((0, np.pi / 2), [0, 0, 1]),
        ((0, -np.pi / 2), [0, 0, -1]),
        ((np.pi / 4, np.pi / 4), [0.5, 0.5, 1 / np.sqrt(2)]),
        ((2 * np.pi, 0), [1, 0, 0]),
    ],
)
def test_pole_direction_and_proper_placement(axis_facets, pole, expected):
    body = Body(axis_facets, LambertMaterial(200.0), rotation_period=4.0)
    scene = ConvexScene(body, 1.0, pole=pole)

    assert_allclose(scene.pole_vector, expected, atol=1e-15)
    assert_allclose(scene.normals(0)[2], expected, atol=1e-15)
    initial = scene.normals(0)
    assert_allclose(initial @ initial.T, np.eye(3), atol=1e-15)
    assert np.linalg.det(initial) == pytest.approx(1.0)


def test_scene_applies_model_spin_before_placement(axis_facets):
    body = Body(axis_facets, LambertMaterial(100.0), rotation_period=4.0)
    scene = ConvexScene(body, 1.0, pole=(0.0, 0.0))

    # Ry(pi/2) maps model x -> -z, y -> y, and z -> x.
    assert_allclose(
        scene.normals(0), [[0, 0, -1], [0, 1, 0], [1, 0, 0]], atol=1e-15
    )
    assert_allclose(
        scene.normals(1), [[0, 1, 0], [0, 0, 1], [1, 0, 0]], atol=1e-15
    )
    assert_array_equal(body.normals(0), np.eye(3))


def test_longitude_fixes_initial_phase_at_north_pole(axis_facets):
    body = Body(axis_facets, LambertMaterial(100.0), rotation_period=4.0)
    scene = ConvexScene(body, 1.0, pole=(np.pi / 2, np.pi / 2))

    assert_allclose(
        scene.normals(0), [[0, 1, 0], [-1, 0, 0], [0, 0, 1]], atol=1e-15
    )


def test_shared_body_remains_independent_of_scene_poles(axis_facets):
    body = Body(axis_facets, LambertMaterial(100.0), rotation_period=4.0)
    first = ConvexScene(body, 1.0)
    second = ConvexScene(body, 1.0, pole=(0.7, -0.4))
    initial_normals = body._normals.copy()
    second_normals = second.normals(0.8)
    second_q0 = second.q0.copy()
    first_q0 = first.q0.copy()

    updated = replace(first, pole=(0.0, 0.0))

    assert_array_equal(updated.q0, [0, 0, 2])
    assert not np.allclose(updated.q0, first_q0)
    assert_array_equal(first.q0, first_q0)
    assert_array_equal(body._normals, initial_normals)
    assert_array_equal(second.normals(0.8), second_normals)
    assert_array_equal(second.q0, second_q0)
    assert_array_equal(body.areas, [0.5, 0.5, 0.5])


@pytest.mark.parametrize(
    ('phase_angle', 'expected'),
    [
        (-np.pi, [-1, 0, 0]),
        (-np.pi / 2, [0, -1, 0]),
        (0, [1, 0, 0]),
        (np.pi / 2, [0, 1, 0]),
        (np.pi, [-1, 0, 0]),
    ],
)
def test_observer_direction(axis_facets, phase_angle, expected):
    scene = ConvexScene(
        Body(axis_facets[:1], LambertMaterial(100.0), 4.0),
        1.0,
        phase_angle,
        pole=(0.4, 0.6),
    )
    assert_allclose(scene.observer_direction, expected, atol=1e-15)
    assert_array_equal(scene.sun_direction, [1, 0, 0])


@pytest.mark.parametrize(
    'pole',
    [
        (0,),
        (0, 0, 0),
        [[0, 0]],
        (np.nan, 0),
        (0, np.inf),
        (0, np.pi),
        (0, -np.pi),
    ],
)
def test_invalid_pole_is_rejected(axis_facets, pole):
    body = Body(axis_facets[:1], LambertMaterial(200.0), 3600.0)
    with pytest.raises(ValueError, match='pole'):
        ConvexScene(body, 1.0, pole=pole)


@pytest.mark.parametrize(
    'phase_angle', [-np.pi - 0.1, np.pi + 0.1, np.nan, np.inf]
)
def test_invalid_phase_angle_is_rejected(axis_facets, phase_angle):
    scene = ConvexScene(
        Body(axis_facets[:1], LambertMaterial(100.0), 4.0), 1.0, phase_angle
    )
    with pytest.raises(ValueError, match='phase_angle'):
        _ = scene.observer_direction


@pytest.mark.parametrize(
    ('order', 'error'), [(-1, ValueError), (1.5, TypeError), (True, TypeError)]
)
def test_invalid_expansion_order_is_rejected(axis_facets, order, error):
    body = Body(axis_facets[:1], LambertMaterial(100.0), 4.0)
    with pytest.raises(error, match='expansion_order'):
        ConvexScene(body, 1.0, expansion_order=order)
