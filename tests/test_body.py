"""Checks for body composition and the solar-system coordinate convention."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from astris import Body, Face, Material


@pytest.fixture
def axis_faces():
    """Triangles with initial normals on +x, +y, and +z, in that order."""
    return [
        Face([(0, 0, 0), (0, 1, 0), (0, 0, 1)]),
        Face([(0, 0, 0), (0, 0, 1), (1, 0, 0)]),
        Face([(0, 0, 0), (1, 0, 0), (0, 1, 0)]),
    ]


def test_body_preserves_surface_and_material():
    face = Face([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    faces = [face]
    material = Material(thermal_inertia=200.0)
    body = Body(faces, material, (0.0, np.pi / 2), rotation_period=3600.0)
    faces.clear()

    assert body.faces == [face]
    assert body.material is material
    assert body.pole == (0.0, np.pi / 2)
    assert body.rotation_period == 3600.0
    assert_array_equal(body._normals, [[0, 0, 1]])
    assert_array_equal(body.faces[0].vertices, face.vertices)
    assert_array_equal(body.sun_direction, [1, 0, 0])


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
def test_pole_direction(pole, expected):
    body = Body([], Material(200.0), pole, rotation_period=3600.0)

    assert_allclose(body.pole_vector, expected, atol=1e-15)


@pytest.mark.parametrize(
    ('phase_angle', 'expected'),
    [(0, [1, 0, 0]), (np.pi / 2, [0, 1, 0]), (np.pi, [-1, 0, 0])],
)
def test_observer_direction(phase_angle, expected):
    assert_allclose(Body.observer_direction(phase_angle), expected, atol=1e-15)


def test_rotation_frequencies_follow_period_changes():
    body = Body([], Material(200.0), (0, 0), rotation_period=4.0)

    assert body.rotation_frequency == pytest.approx(0.25)
    assert body.angular_frequency == pytest.approx(np.pi / 2)

    body.rotation_period = 8.0
    assert body.rotation_frequency == pytest.approx(0.125)
    assert body.angular_frequency == pytest.approx(np.pi / 4)


@pytest.mark.parametrize('period', [0.0, -1.0, np.nan, np.inf, -np.inf])
def test_invalid_rotation_period_is_rejected(period):
    with pytest.raises(ValueError, match='rotation_period'):
        Body([], Material(200.0), (0, 0), rotation_period=period)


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
def test_invalid_pole_is_rejected(pole):
    with pytest.raises(ValueError):
        Body([], Material(200.0), pole, rotation_period=3600.0)


@pytest.mark.parametrize('phase_angle', [-0.1, np.pi + 0.1, np.nan, np.inf])
def test_invalid_phase_angle_is_rejected(phase_angle):
    with pytest.raises(ValueError):
        Body.observer_direction(phase_angle)


def test_invalid_face_type_is_rejected():
    with pytest.raises(TypeError, match='Face'):
        Body([object()], Material(200.0), (0, 0), rotation_period=3600.0)


def test_invalid_material_type_is_rejected():
    with pytest.raises(TypeError, match='Material'):
        Body([], object(), (0, 0), rotation_period=3600.0)


def test_solar_mu_coefficients_for_polar_spin(axis_faces):
    body = Body(
        axis_faces[:2], Material(200.0), (0, np.pi / 2), rotation_period=4.0
    )
    coefficients = body._solar_mu()

    assert_allclose(coefficients, [[1, 0, 0], [1, -np.pi / 2, 0]], atol=1e-15)


def test_solar_mu_reproduces_rotation_about_diagonal_axis(axis_faces):
    # A positive 120-degree rotation about (1, 1, 1) cycles x -> y -> z.
    body = Body(
        axis_faces,
        Material(200.0),
        (np.pi / 4, np.arcsin(1 / np.sqrt(3))),
        rotation_period=12.0,
    )
    amplitude, phase, offset = body._solar_mu().T
    assert_array_equal(body._normals, np.eye(3))
    times = np.array([0.0, 4.0, 8.0, 12.0])[:, None]
    mu = amplitude * np.cos(body.angular_frequency * times - phase) + offset

    assert_allclose(
        mu, [[1, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0]], atol=1e-15
    )


def test_solar_mu_zero_amplitude_has_zero_phase(axis_faces):
    # Rotation about the Sun direction leaves every normal's x unchanged.
    body = Body(axis_faces, Material(200.0), (0, 0), rotation_period=4.0)

    assert_array_equal(body._solar_mu(), [[0, 0, 1], [0, 0, 0], [0, 0, 0]])


def test_solar_mu_without_faces():
    body = Body([], Material(200.0), (0, 0), rotation_period=4.0)

    assert body._normals.shape == (0, 3)
    assert body._solar_mu().shape == (0, 3)
