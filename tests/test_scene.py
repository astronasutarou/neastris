"""Checks for per-facet projected areas and thermal responses."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from astris import Body, Facet, Material, ConvexScene


@pytest.fixture
def thermal_scenes():
    """A three-facet scene and matching scenes for each individual facet."""

    facets = [
        Facet([(0, 0, 0), (0, 2, 0), (0, 0, 1)]),
        Facet([(0, 0, 0), (0, 0, 3), (2, 0, 0)]),
        Facet([(0, 0, 0), (2, 0, 0), (0, 2, 0)]),
    ]
    material = Material(200.0)
    scenes = []
    for facet_group in [facets] + [[facet] for facet in facets]:
        body = Body(
            facets=facet_group,
            material=material,
            rotation_period=100.0,
        )
        scenes.append(
            ConvexScene(
                body,
                distance=1.0,
                phase_angle=0.8,
                subsurface_depth=0.001,
                pole=(0.4, 0.6),
                expansion_order=6,
            )
        )
    return scenes[0], scenes[1:]


@pytest.mark.parametrize('facet_count', [1, 2])
@pytest.mark.parametrize('time_count', [0, 1, 4])
def test_projected_area_keeps_facet_and_time_axes(facet_count, time_count):
    # Initial normals point along +x and +y, with areas 1 and 3.
    facets = [
        Facet([(0, 0, 0), (0, 2, 0), (0, 0, 1)]),
        Facet([(0, 0, 0), (0, 0, 3), (2, 0, 0)]),
    ]
    body = Body(
        facets[:facet_count],
        Material(100.0),
        rotation_period=4.0,
    )
    scene = ConvexScene(body, distance=1.0, phase_angle=0.0)
    times = np.arange(time_count, dtype=float)

    actual = scene.projected_area(times)
    # Facets pointing away from the observer contribute zero area.
    expected = np.array([[1, 0, 0, 0], [0, 0, 0, 3]])[
        :facet_count, :time_count
    ]

    assert actual.shape == (facet_count, time_count)
    assert np.all(actual >= 0.0)
    assert_allclose(actual, expected, atol=1e-15)


@pytest.mark.parametrize(
    ('time_count', 'depth_count'), [(4, 2), (3, 1), (3, 3)]
)
def test_temperature_profile_zeroth_order_preserves_facet_temperatures(
    thermal_scenes, time_count, depth_count
):
    scene, _ = thermal_scenes
    scene = replace(scene, expansion_order=0)
    times = np.linspace(-20, 110, time_count)
    depths = np.linspace(0, 0.0005, depth_count)
    baseline = scene.equilibrium_temperature

    assert_array_equal(scene.temperature_shift, np.zeros(3))
    # Different baselines expose facet values accidentally used as times.
    assert np.ptp(baseline) > 1.0
    actual = scene.temperature_profile(times, depths)

    assert actual.shape == (3, time_count, depth_count)
    for index, temperature in enumerate(baseline):
        assert_allclose(actual[index], temperature)


@pytest.mark.parametrize('facet_count', [1, 3])
def test_temperature_shift_uses_first_harmonic_amplitude(
    axis_facets, facet_count
):
    facets = axis_facets[:2] + [Facet(axis_facets[2].vertices[::-1])]
    scene = ConvexScene(
        Body(facets[:facet_count], Material(200.0), 100.0),
        1.0,
        expansion_order=6,
    )
    times = np.linspace(0.0, scene.body.rotation_period, 64, endpoint=False)
    t0 = scene.equilibrium_temperature

    with np.errstate(all='raise'):
        temperatures = scene.surface_temperature(times)
        shift = scene.temperature_shift
        spectrum = np.fft.rfft(temperatures, axis=1)
        amplitude = 2.0 * np.abs(spectrum[:, 1]) / times.size
        expected = -0.75 * np.divide(
            amplitude**2, t0, out=np.zeros_like(t0), where=t0 > 0.0
        )

    assert shift.shape == (facet_count,)
    assert np.all(shift <= 0.0)
    assert shift[0] < 0.0
    assert_allclose(shift, expected, rtol=1e-12, atol=1e-10)
    if facet_count == 3:
        assert t0[2] == 0.0
        assert shift[2] == 0.0
        assert_array_equal(temperatures[2], np.zeros(times.size))


def test_temperature_shift_does_not_include_higher_harmonics(thermal_scenes):
    scene, _ = thermal_scenes
    shift = replace(scene, expansion_order=1).temperature_shift
    coeff, _ = scene._fourier_parameters()

    assert np.any(np.abs(coeff[:, 2:]) > 0.0)
    assert_allclose(scene.temperature_shift, shift)


def test_temperature_shift_lowers_mean_at_every_depth(thermal_scenes):
    scene, _ = thermal_scenes
    times = np.linspace(0.0, scene.body.rotation_period, 64, endpoint=False)
    depths = np.array([0.0, 0.0003, scene.subsurface_depth])
    mean_temperature = scene.equilibrium_temperature + scene.temperature_shift
    expected = np.broadcast_to(
        mean_temperature[..., np.newaxis], (3, depths.size)
    )

    profile = scene.temperature_profile(times, depths)

    assert np.any(scene.temperature_shift < 0.0)
    assert_allclose(profile.mean(axis=1), expected, rtol=1e-12, atol=1e-10)
    assert_allclose(scene.surface_temperature(times), profile[:, :, 0])


@pytest.mark.parametrize(
    ('time_count', 'depth_count'),
    [(5, 4), (3, 1), (2, 2), (1, 3), (0, 2), (3, 0)],
)
def test_temperature_profile_matches_individual_facets(
    thermal_scenes, time_count, depth_count
):
    scene, individual_scenes = thermal_scenes
    times = np.linspace(-20, 110, time_count)
    depths = np.linspace(0, 0.0005, depth_count)
    expected = np.concatenate([
        individual.temperature_profile(times, depths)
        for individual in individual_scenes
    ])

    actual = scene.temperature_profile(times, depths)

    assert actual.shape == (3, time_count, depth_count)
    assert_allclose(actual, expected, rtol=1e-12, atol=1e-10)


def test_temperature_profile_scalar_samples_keep_axes(thermal_scenes):
    scene, individual_scenes = thermal_scenes
    expected = np.concatenate([
        individual.temperature_profile(12.0, 0.0003)
        for individual in individual_scenes
    ])

    actual = scene.temperature_profile(12.0, 0.0003)

    assert actual.shape == (3, 1, 1)
    assert_allclose(actual, expected, rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize('rotation_angle', [np.pi / 2, 0.7, -0.9])
def test_temperature_profile_geometric_rotation_matches_time_shift(
    rotation_angle,
):
    # Rotating a facet about +z advances its heating by angle / omega.
    facet = Facet([(0, 0, 0), (0, 2, 0), (0, 0, 1)])
    c, s = np.cos(rotation_angle), np.sin(rotation_angle)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    rotated_facet = Facet(facet.vertices @ rotation.T)
    material = Material(200.0)
    scenes = [
        ConvexScene(
            Body(
                [surface],
                material,
                rotation_period=100.0,
            ),
            distance=1.0,
            subsurface_depth=0.001,
            pole=(0.4, 0.6),
            expansion_order=6,
        )
        for surface in (facet, rotated_facet)
    ]
    original, rotated = scenes
    times = np.array([0.0, 11.0, 25.0, 67.0, 100.0, -5.0])
    depths = np.array([0.0, 0.0001, 0.0004])
    shifted_times = times + rotation_angle / original.body.angular_frequency

    assert_allclose(
        rotated.temperature_profile(times, depths),
        original.temperature_profile(shifted_times, depths),
        rtol=1e-12,
        atol=1e-10,
    )


@pytest.mark.parametrize('time_count', [1, 4])
def test_surface_temperature_and_intensity_match_individual_facets(
    thermal_scenes, time_count
):
    scene, individual_scenes = thermal_scenes
    times = np.linspace(0, 75, time_count)
    wavelengths = np.array([5e-6, 10e-6])
    expected_temperature = np.concatenate([
        individual.surface_temperature(times)
        for individual in individual_scenes
    ])
    expected_intensity = np.concatenate([
        individual.intensity(times, wavelengths)
        for individual in individual_scenes
    ])

    temperature = scene.surface_temperature(times)
    intensity = scene.intensity(times, wavelengths)

    assert temperature.shape == (3, time_count)
    assert intensity.shape == (3, time_count, wavelengths.size)
    assert_allclose(temperature, expected_temperature, rtol=1e-12, atol=1e-10)
    assert_allclose(intensity, expected_intensity, rtol=1e-12, atol=1e-10)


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
    body = Body(axis_facets, Material(200.0), rotation_period=4.0)
    scene = ConvexScene(body, 1.0, pole=pole)

    assert_allclose(scene.pole_vector, expected, atol=1e-15)
    assert_allclose(scene.normals(0)[2], expected, atol=1e-15)
    initial = scene.normals(0)
    assert_allclose(initial @ initial.T, np.eye(3), atol=1e-15)
    assert np.linalg.det(initial) == pytest.approx(1.0)


def test_scene_applies_model_spin_before_placement(axis_facets):
    body = Body(axis_facets, Material(100.0), rotation_period=4.0)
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
    body = Body(axis_facets, Material(100.0), rotation_period=4.0)
    scene = ConvexScene(body, 1.0, pole=(np.pi / 2, np.pi / 2))

    assert_allclose(
        scene.normals(0), [[0, 1, 0], [-1, 0, 0], [0, 0, 1]], atol=1e-15
    )


def test_shared_body_remains_independent_of_scene_poles(axis_facets):
    body = Body(axis_facets, Material(100.0), rotation_period=4.0)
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


def test_scene_uses_current_mutable_material_properties(axis_facets):
    body = Body(axis_facets[:1], Material(200.0), rotation_period=100.0)
    scene = ConvexScene(body, 1.0)
    times = np.array([10.0, 40.0])
    before = scene.surface_temperature(times)
    before_shift = scene.temperature_shift
    body.material.thermal_inertia = 400.0

    assert not np.allclose(scene.surface_temperature(times), before)
    assert np.any(scene.temperature_shift > before_shift)
    body.material.albedo = 0.1
    assert scene.thermal_input == pytest.approx(scene.solar_flux * 0.9)


@pytest.mark.parametrize('albedo', [0.0, 0.3])
def test_observable_zero_temperature_facets_emit_no_radiation(
    axis_facets, albedo
):
    lit = axis_facets[2]
    dark = Facet(lit.vertices[::-1])
    body = Body([lit, dark], Material(100.0, albedo=albedo), 100.0)
    scene = ConvexScene(body, 1.0, phase_angle=np.pi, pole=(0.0, 0.0))
    times = np.array([0.0, 25.0])

    with np.errstate(all='raise'):
        temperature = scene.surface_temperature(times)
        shift = scene.temperature_shift
        intensity = scene.intensity(times, np.array([1e-6, 1e-5]))

    assert_array_equal(scene.q0, [2.0, 0.0])
    assert_array_equal(shift, [0.0, 0.0])
    assert np.all(scene.projected_area(times)[1] > 0.0)
    assert_array_equal(temperature[1], [0.0, 0.0])
    assert_array_equal(intensity[1], np.zeros((2, 2)))
    assert np.all(np.isfinite(intensity))
    assert np.all(temperature[0] > 0.0)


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
        Body(axis_facets[:1], Material(100.0), 4.0),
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
    body = Body(axis_facets[:1], Material(200.0), 3600.0)
    with pytest.raises(ValueError, match='pole'):
        ConvexScene(body, 1.0, pole=pole)


@pytest.mark.parametrize(
    'phase_angle', [-np.pi - 0.1, np.pi + 0.1, np.nan, np.inf]
)
def test_invalid_phase_angle_is_rejected(axis_facets, phase_angle):
    scene = ConvexScene(
        Body(axis_facets[:1], Material(100.0), 4.0), 1.0, phase_angle
    )
    with pytest.raises(ValueError, match='phase_angle'):
        _ = scene.observer_direction


@pytest.mark.parametrize(
    ('order', 'error'), [(-1, ValueError), (1.5, TypeError), (True, TypeError)]
)
def test_invalid_expansion_order_is_rejected(axis_facets, order, error):
    body = Body(axis_facets[:1], Material(100.0), 4.0)
    with pytest.raises(error, match='expansion_order'):
        ConvexScene(body, 1.0, expansion_order=order)


def test_solar_mu_parameters_for_polar_spin(axis_facets):
    scene = ConvexScene(Body(axis_facets[:2], Material(200.0), 4.0), 1.0)
    parameters = scene._solar_mu()
    assert isinstance(parameters, tuple)
    amplitude, phase, offset = parameters
    assert_allclose(amplitude, [1, 1], atol=1e-15)
    assert_allclose(phase, [0, -np.pi / 2], atol=1e-15)
    assert_allclose(offset, [0, 0], atol=1e-15)


def test_solar_mu_reproduces_rotation_about_diagonal_axis(axis_facets):
    body = Body(axis_facets, Material(200.0), rotation_period=12.0)
    scene = ConvexScene(body, 1.0, pole=(np.pi / 4, np.arcsin(1 / np.sqrt(3))))
    initial = scene.normals(0)
    # Positive 120 degrees about (1, 1, 1) cycles external components.
    assert_allclose(scene.normals(4), initial[:, [2, 0, 1]], atol=1e-15)
    amplitude, phase, offset = scene._solar_mu()
    times = np.array([0.0, 4.0, 8.0, 12.0])
    mu = (
        amplitude[..., np.newaxis]
        * np.cos(body.angular_frequency * times - phase[..., np.newaxis])
        + offset[..., np.newaxis]
    )
    expected = np.column_stack((
        initial[:, 0],
        initial[:, 2],
        initial[:, 1],
        initial[:, 0],
    ))
    assert_allclose(mu, expected, atol=1e-15)


def test_solar_mu_zero_amplitude_has_zero_phase(axis_facets):
    scene = ConvexScene(
        Body(axis_facets, Material(200.0), 4.0), 1.0, pole=(0.0, 0.0)
    )
    amplitude, phase, offset = scene._solar_mu()
    assert_array_equal(amplitude, [0, 0, 0])
    assert_array_equal(phase, [0, 0, 0])
    assert_array_equal(offset, [0, 0, 1])


@pytest.mark.parametrize('facet_count', [1, 2, 3])
def test_q0_has_one_coefficient_per_facet(axis_facets, facet_count):
    scene = ConvexScene(
        Body(axis_facets[:facet_count], Material(100.0), 100.0), 1.0
    )
    assert scene.q0.shape == (facet_count,)
    assert_allclose(
        scene.q0, np.array([2 / np.pi, 2 / np.pi, 0])[:facet_count], atol=1e-15
    )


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
        Body(facets[:facet_count], Material(100.0), 100.0),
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
        Body(axis_facets[:1], Material(100.0), 100.0), 1.0, expansion_order=0
    )
    actual = scene.solar_mu(times)
    assert actual.shape == (1, len(times))
    expected = np.cos(scene.body.angular_frequency * np.asarray(times))
    assert_allclose(actual, expected[np.newaxis, ...], atol=1e-15)


@pytest.mark.parametrize(
    'times', [[[0, 1]], [np.nan], [np.inf], [-np.inf]]
)
def test_solar_mu_rejects_invalid_times(axis_facets, times):
    scene = ConvexScene(Body(axis_facets[:1], Material(100.0), 100.0), 1.0)
    with pytest.raises(ValueError, match='t must'):
        scene.solar_mu(times)


@pytest.mark.parametrize('facet_count', [1, 3])
@pytest.mark.parametrize('pole', [(0, np.pi / 2), (0.4, -0.2), (0, 0)])
@pytest.mark.parametrize('phase_angle', [0, 0.7, np.pi])
def test_observer_mu_matches_normal_projection(
    axis_facets, facet_count, pole, phase_angle
):
    body = Body(axis_facets[:facet_count], Material(100.0), 4.0)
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
        Body(axis_facets[:facet_count], Material(100.0), 4.0), 1.0, 0.0
    )
    times = np.ones(time_count)
    actual = scene.observer_mu(times)
    expected = np.broadcast_to(
        np.array([0, -1, 0])[:facet_count, np.newaxis],
        (facet_count, time_count),
    )
    assert actual.shape == (facet_count, time_count)
    assert_allclose(actual, expected, atol=1e-15)


@pytest.mark.parametrize(
    'times', [[[0, 1]], [np.nan], [np.inf], [-np.inf]]
)
def test_observer_mu_rejects_invalid_times(axis_facets, times):
    scene = ConvexScene(Body(axis_facets[:1], Material(100.0), 4.0), 1.0)
    with pytest.raises(ValueError, match='t must'):
        scene.observer_mu(times)


@pytest.mark.parametrize('method', ['solar_mu', 'observer_mu'])
@pytest.mark.parametrize('time', [0.0, np.float64(0.7), np.array(-1.0)])
def test_incidence_mu_accepts_scalar_times(axis_facets, method, time):
    scene = ConvexScene(
        Body(axis_facets, Material(100.0), 4.0), 1.0,
        phase_angle=0.7, pole=(0.4, 0.6),
    )
    direction = getattr(
        scene,
        'sun_direction' if method == 'solar_mu' else 'observer_direction',
    )
    expected = (scene.normals(float(time)) @ direction)[..., np.newaxis]

    actual = getattr(scene, method)(time)

    assert actual.shape == (len(axis_facets), 1)
    assert_allclose(actual, expected, atol=1e-15)
