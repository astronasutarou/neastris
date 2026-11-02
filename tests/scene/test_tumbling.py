"""Scene projections and periodic heating for torque-free rotation."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neastris import Body, ConvexScene, LambertMaterial, Scene, TumblingBody
from neastris.constants import SIGMA_SB
from neastris.scene import nonconvex


INERTIA = np.array([[0.84, 0.0, 0.12],
                    [0.0, 0.75, 0.0],
                    [0.12, 0.0, 0.91]])


@pytest.fixture
def tumbling_body(axis_facets):
    """A closed-period attitude applied to three independent normals."""

    material = LambertMaterial(
        120.0, albedo=0.15, emissivity=0.85,
        opening_angle=0.0, covering_factor=0.0,
    )
    return TumblingBody(
        axis_facets, material, 12.0, inertia_tensor=INERTIA,
        max_denominator=10, phase_tolerance=1e-8,
    )


@pytest.fixture
def unoccluded_casters(monkeypatch):
    """Record ray directions without constructing spatial search trees."""

    casters = []

    class UnoccludedRaycaster:
        def __init__(self, vertices):
            self.vertices = np.array(vertices, copy=True)
            self.directions = []
            casters.append(self)

        def _eval(self, direction):
            self.directions.append(np.array(direction, copy=True))
            return np.ones(len(self.vertices))

        def facet_visibility(self):
            count = len(self.vertices)
            return np.zeros((count, count), dtype=bool)

    monkeypatch.setattr(nonconvex, 'Raycaster', UnoccludedRaycaster)
    return casters


def test_tumbling_incidence_and_azimuth_match_rotated_normals(
    tumbling_body, unoccluded_casters,
):
    scene = Scene(
        tumbling_body, 1.0, phase_angle=0.7, pole=(0.4, 0.6),
        expansion_order=3, n_sampling=16,
    )
    times = np.array([-1.1, 0.0, 1.7, 3.9])
    normals = np.stack([scene.normals(time) for time in times], axis=1)
    solar = normals @ scene.sun_direction
    observer = normals @ scene.observer_direction
    azimuth = np.arctan2(
        normals @ np.cross(scene.sun_direction, scene.observer_direction),
        scene.sun_direction @ scene.observer_direction - solar * observer,
    )

    assert_allclose(scene.solar_mu(times), solar, atol=1e-13)
    assert_allclose(scene.observer_mu(times), observer, atol=1e-13)
    assert_allclose(scene.relative_azimuth(times), azimuth, atol=1e-13)
    assert scene.solar_mu(0.0).shape == (3, 1)
    assert scene.observer_mu([]).shape == (3, 0)


def test_tumbling_spectra_and_static_mesh_rays_use_the_same_attitude(
    tumbling_body, unoccluded_casters,
):
    scene = Scene(
        tumbling_body, 1.0, phase_angle=-0.8, pole=(0.4, 0.6),
        expansion_order=16, n_sampling=33,
    )
    times = np.arange(33) * 12.0 / 33
    solar = np.column_stack([
        scene.normals(time) @ scene.sun_direction for time in times
    ])
    observer = np.column_stack([
        scene.normals(time) @ scene.observer_direction for time in times
    ])
    caster = unoccluded_casters[0]

    assert_allclose(caster.vertices, tumbling_body.vertices(0.0))
    # Initial normals are the coordinate basis, so these are model rays.
    assert_allclose(
        caster.directions, np.concatenate([solar.T, observer.T]), atol=1e-13
    )
    # An odd full Fourier grid reconstructs all sampled projections.
    assert_allclose(
        scene.thermal_input_factor(times), np.maximum(solar, 0.0),
        atol=1e-12,
    )
    assert_allclose(
        scene.observer_visibility(times), np.maximum(observer, 0.0),
        atol=1e-12,
    )


def test_sampled_scene_keeps_principal_axis_incidence(
    tumbling_body, unoccluded_casters,
):
    body = Body(tumbling_body.facets, tumbling_body.material, 12.0)
    options = dict(
        distance=1.0, phase_angle=0.7, pole=(0.4, 0.6), expansion_order=3,
    )
    scene = Scene(body, n_sampling=16, **options)
    convex = ConvexScene(body, **options)
    times = np.array([-1.1, 0.0, 1.7, 3.9])

    assert_allclose(scene.solar_mu(times), convex.solar_mu(times), atol=1e-14)
    assert_allclose(
        scene.observer_mu(times), convex.observer_mu(times), atol=1e-14
    )


def test_tumbling_temperature_and_period_update_keep_harmonic_time_scales(
    tumbling_body, monkeypatch,
):
    body = TumblingBody(
        tumbling_body.facets[:1], tumbling_body.material, 12.0,
        inertia_tensor=INERTIA, max_denominator=10, phase_tolerance=1e-8,
    )
    scene = Scene(
        body, 1.0, phase_angle=0.7, pole=(0.0, np.pi / 2.0),
        expansion_order=12, n_sampling=64,
    )
    order = 5
    coefficient, _ = scene._harmonic_parameters(order)
    amplitude, _ = scene._thermal_response_parameters()
    t0 = scene.equilibrium_temperature
    radiation = 4 * body.material.effective_emissivity * SIGMA_SB * t0**3
    conduction = body.material.thermal_inertia * np.sqrt(
        order * 2 * np.pi / 12.0 / 2
    )
    expected_amplitude = scene.thermal_input * coefficient / np.hypot(
        radiation + conduction, conduction
    )
    assert coefficient[0] > 1e-3
    assert_allclose(amplitude[:, order - 1], expected_amplitude, rtol=1e-12)
    times = np.array([0.0, 0.7, 1.9, 3.1])
    temperature = scene.surface_temperature(times)
    assert np.all(np.isfinite(temperature))
    assert np.ptp(temperature) > 1e-3

    def reject_raycasting(*args, **kwargs):
        pytest.fail('period updates must reuse the illumination spectra')

    monkeypatch.setattr(nonconvex, 'Raycaster', reject_raycasting)
    updated = scene.with_updated_params(rotation_period=24.0)

    assert updated._thermal_input_coefficients is (
        scene._thermal_input_coefficients
    )
    assert updated.equilibrium_temperature is scene.equilibrium_temperature
    assert updated._thermal_response_cache is not scene._thermal_response_cache
    assert_allclose(updated.solar_mu(2 * times), scene.solar_mu(times))
    assert_allclose(
        updated.thermal_input_factor(2 * times),
        scene.thermal_input_factor(times),
    )
    assert not np.allclose(updated.surface_temperature(2 * times), temperature)


def test_motion_update_refreshes_spectra_when_geometry_is_shared(
    tumbling_body, unoccluded_casters,
):
    scene = Scene(
        tumbling_body, 1.0, phase_angle=0.7, pole=(0.4, 0.6),
        expansion_order=8, n_sampling=33,
    )
    tensor = INERTIA.copy()
    tensor[0, 2] = tensor[2, 0] = -0.12
    replacement = TumblingBody(
        tumbling_body.facets, tumbling_body.material, 12.0,
        inertia_tensor=tensor, max_denominator=10, phase_tolerance=1e-8,
    )
    for name in ('_vertices', '_normals', '_areas'):
        object.__setattr__(replacement, name, getattr(tumbling_body, name))

    updated = scene.with_updated_params(body=replacement)
    times = np.array([0.0, 0.7, 1.9, 3.1])

    assert updated._thermal_coupling is scene._thermal_coupling
    assert updated._thermal_input_coefficients is not (
        scene._thermal_input_coefficients
    )
    assert updated._observer_visibility_coefficients is not (
        scene._observer_visibility_coefficients
    )
    assert not np.allclose(
        updated.thermal_input_factor(times), scene.thermal_input_factor(times)
    )
    assert not np.allclose(
        updated.equilibrium_temperature, scene.equilibrium_temperature
    )
