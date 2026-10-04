"""Checks for body composition and the solar-system coordinate convention."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from astris import Body, Facet, Material


@pytest.fixture
def axis_facets():
    """Triangles with initial normals on +x, +y, and +z, in that order."""
    return [
        Facet([(0, 0, 0), (0, 1, 0), (0, 0, 1)]),
        Facet([(0, 0, 0), (0, 0, 1), (1, 0, 0)]),
        Facet([(0, 0, 0), (1, 0, 0), (0, 1, 0)]),
    ]


def test_body_preserves_surface_and_material():
    face = Facet([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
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
def test_pole_direction(axis_facets, pole, expected):
    body = Body(axis_facets[:1], Material(200.0), pole, rotation_period=3600.0)

    assert_allclose(body.pole_vector, expected, atol=1e-15)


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
def test_observer_direction(phase_angle, expected):
    assert_allclose(Body.observer_direction(phase_angle), expected, atol=1e-15)


def test_rotation_frequencies_follow_period_changes(axis_facets):
    body = Body(axis_facets[:1], Material(200.0), (0, 0), rotation_period=4.0)

    assert body.rotation_frequency == pytest.approx(0.25)
    assert body.angular_frequency == pytest.approx(np.pi / 2)

    body.rotation_period = 8.0
    assert body.rotation_frequency == pytest.approx(0.125)
    assert body.angular_frequency == pytest.approx(np.pi / 4)


@pytest.mark.parametrize('period', [0.0, -1.0, np.nan, np.inf, -np.inf])
def test_invalid_rotation_period_is_rejected(axis_facets, period):
    with pytest.raises(ValueError, match='rotation_period'):
        Body(axis_facets[:1], Material(200.0), (0, 0), rotation_period=period)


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
    with pytest.raises(ValueError, match='pole'):
        Body(axis_facets[:1], Material(200.0), pole, rotation_period=3600.0)


@pytest.mark.parametrize(
    'phase_angle', [-np.pi - 0.1, np.pi + 0.1, np.nan, np.inf]
)
def test_invalid_phase_angle_is_rejected(phase_angle):
    with pytest.raises(ValueError):
        Body.observer_direction(phase_angle)


def test_invalid_facet_type_is_rejected():
    with pytest.raises(TypeError, match='Facet'):
        Body([object()], Material(200.0), (0, 0), rotation_period=3600.0)


def test_invalid_material_type_is_rejected(axis_facets):
    with pytest.raises(TypeError, match='Material'):
        Body(axis_facets[:1], object(), (0, 0), rotation_period=3600.0)


def test_solar_mu_coefficients_for_polar_spin(axis_facets):
    body = Body(
        axis_facets[:2], Material(200.0), (0, np.pi / 2), rotation_period=4.0
    )
    coefficients = body._solar_cosmu()

    assert isinstance(coefficients, tuple)
    amplitude, phase, offset = coefficients
    assert_allclose(amplitude, [1, 1], atol=1e-15)
    assert_allclose(phase, [0, -np.pi / 2], atol=1e-15)
    assert_allclose(offset, [0, 0], atol=1e-15)


def test_solar_mu_reproduces_rotation_about_diagonal_axis(axis_facets):
    # A positive 120-degree rotation about (1, 1, 1) cycles x -> y -> z.
    body = Body(
        axis_facets,
        Material(200.0),
        (np.pi / 4, np.arcsin(1 / np.sqrt(3))),
        rotation_period=12.0,
    )
    amplitude, phase, offset = body._solar_cosmu()
    assert_array_equal(body._normals, np.eye(3))
    times = np.array([0.0, 4.0, 8.0, 12.0])[:, np.newaxis]
    mu = amplitude * np.cos(body.angular_frequency * times - phase) + offset

    assert_allclose(
        mu, [[1, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0]], atol=1e-15
    )


def test_solar_mu_zero_amplitude_has_zero_phase(axis_facets):
    # Rotation about the Sun direction leaves every normal's x unchanged.
    body = Body(axis_facets, Material(200.0), (0, 0), rotation_period=4.0)

    amplitude, phase, offset = body._solar_cosmu()
    assert_array_equal(amplitude, [0, 0, 0])
    assert_array_equal(phase, [0, 0, 0])
    assert_array_equal(offset, [1, 0, 0])


@pytest.mark.parametrize('facet_count', [1, 2, 3])
def test_q0_has_one_coefficient_per_facet(axis_facets, facet_count):
    body = Body(
        axis_facets[:facet_count],
        Material(100.0),
        (0, np.pi / 2),
        rotation_period=100.0,
    )
    coefficients = body.q0

    assert coefficients.shape == (facet_count,)
    # The +x and +y normals each have a half-wave cosine with mean 1/pi.
    assert_allclose(
        coefficients,
        np.array([2 / np.pi, 2 / np.pi, 0])[:facet_count],
        atol=1e-15,
    )


@pytest.mark.parametrize('facet_count', [1, 2, 4])
def test_solar_mu_matches_rotating_facets(axis_facets, facet_count):
    faces = axis_facets[:2] + [
        Facet(axis_facets[0].vertices[::-1]),
        Facet(axis_facets[1].vertices[::-1]),
    ]
    body = Body(
        faces[:facet_count],
        Material(100.0),
        (0, np.pi / 2),
        rotation_period=100.0,
        expansion_terms=64,
    )
    times = np.linspace(-20, 120, 101)
    actual = body.solar_cosmu(times)

    # Initial normals are +x, +y, -x, -y. A positive spin about +z gives
    # x components cos(wt), -sin(wt), -cos(wt), sin(wt), respectively.
    angle = 2 * np.pi * times / 100
    expected = np.maximum(
        np.array([
            np.cos(angle),
            -np.sin(angle),
            -np.cos(angle),
            np.sin(angle),
        ])[:facet_count],
        0.0,
    )

    assert actual.shape == (facet_count, times.size)
    # Truncating at order 64 leaves at most 1/(65*pi) of the known
    # half-wave cosine series, including at sunrise and sunset.
    assert_allclose(actual, expected, atol=0.005, rtol=0)


@pytest.mark.parametrize('times', [np.array([]), np.array([0]), [0, 1, 2]])
def test_solar_mu_zeroth_order_keeps_facet_and_time_axes(axis_facets, times):
    body = Body(
        axis_facets[:1],
        Material(100.0),
        (0, np.pi / 2),
        rotation_period=100.0,
        expansion_terms=0,
    )
    actual = body.solar_cosmu(times)

    assert actual.shape == (1, len(times))
    assert_allclose(actual, np.full((1, len(times)), 1 / np.pi))


@pytest.mark.parametrize('times', [0.0, [[0, 1]]])
def test_solar_mu_rejects_nonvector_times(axis_facets, times):
    body = Body(
        axis_facets[:1], Material(100.0), (0, np.pi / 2), rotation_period=100.0
    )

    with pytest.raises(ValueError, match='one-dimensional'):
        body.solar_cosmu(times)


@pytest.mark.parametrize(
    ('time', 'expected'),
    [
        (0.0, [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
        (1.0, [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]),
        (4.0, [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
        (-1.0, [[0, -1, 0], [1, 0, 0], [0, 0, 1]]),
    ],
)
def test_normals_rotation_about_polar_axis(axis_facets, time, expected):
    body = Body(
        axis_facets, Material(100.0), (0, np.pi / 2), rotation_period=4.0
    )

    assert_allclose(body.normals(time), expected, atol=1e-15)


def test_normals_rotation_about_diagonal_axis(axis_facets):
    # A positive 120-degree rotation about (1, 1, 1) cycles x -> y -> z.
    body = Body(
        axis_facets,
        Material(100.0),
        (np.pi / 4, np.arcsin(1 / np.sqrt(3))),
        rotation_period=12.0,
    )

    assert_allclose(
        body.normals(4.0), [[0, 1, 0], [0, 0, 1], [1, 0, 0]], atol=1e-15
    )


@pytest.mark.parametrize('facet_count', [1, 3])
def test_normals_preserve_geometry_and_facet_axis(axis_facets, facet_count):
    body = Body(
        axis_facets[:facet_count],
        Material(100.0),
        (0.4, -0.2),
        rotation_period=3.0,
    )
    initial = body._normals.copy()
    rotated = body.normals(0.7)

    assert rotated.shape == (facet_count, 3)
    assert_allclose(np.linalg.norm(rotated, axis=1), np.ones(facet_count))
    assert_allclose(
        rotated @ body.pole_vector, initial @ body.pole_vector, atol=1e-15
    )
    assert_array_equal(body._normals, initial)
    body.normals(1.4)
    assert_array_equal(body.normals(0.7), rotated)


@pytest.mark.parametrize(
    'time', [np.nan, np.inf, -np.inf, np.array([1.0]), np.array([[1.0]])]
)
def test_normals_reject_nonfinite_or_nonscalar_times(axis_facets, time):
    body = Body(
        axis_facets[:1], Material(100.0), (0, np.pi / 2), rotation_period=4.0
    )

    with pytest.raises(ValueError, match='finite scalar'):
        body.normals(time)


@pytest.mark.parametrize('facet_count', [1, 3])
@pytest.mark.parametrize('pole', [(0, np.pi / 2), (0.4, -0.2)])
@pytest.mark.parametrize('phase_angle', [0, 0.7, np.pi])
def test_observer_cosmu_matches_normal_projection(
    axis_facets, facet_count, pole, phase_angle
):
    body = Body(
        axis_facets[:facet_count], Material(100.0), pole, rotation_period=4.0
    )
    times = np.array([4.0, 0.7, -1.0, 2.3, 0.7, 0.0])
    initial = body._normals.copy()
    expected = np.column_stack([
        body.normals(time) @ body.observer_direction(phase_angle)
        for time in times
    ])

    actual = body.observer_cosmu(times, phase_angle)

    assert actual.shape == (facet_count, times.size)
    assert_allclose(actual, expected, atol=1e-15)
    assert_array_equal(body._normals, initial)


@pytest.mark.parametrize('facet_count', [1, 3])
@pytest.mark.parametrize('time_count', [0, 1])
def test_observer_cosmu_keeps_facet_and_time_axes(
    axis_facets, facet_count, time_count
):
    body = Body(
        axis_facets[:facet_count],
        Material(100.0),
        (0, np.pi / 2),
        rotation_period=4.0,
    )
    times = np.ones(time_count)
    actual = body.observer_cosmu(times, 0.0)
    expected = np.broadcast_to(
        np.array([0, -1, 0])[:facet_count, np.newaxis],
        (facet_count, time_count),
    )

    assert actual.shape == (facet_count, time_count)
    assert_allclose(actual, expected, atol=1e-15)


@pytest.mark.parametrize(
    'times', [0.0, [[0, 1]], [np.nan], [np.inf], [-np.inf]]
)
def test_observer_cosmu_rejects_invalid_times(axis_facets, times):
    body = Body(
        axis_facets[:1], Material(100.0), (0, np.pi / 2), rotation_period=4.0
    )

    with pytest.raises(ValueError, match='t must'):
        body.observer_cosmu(times, 0.0)
