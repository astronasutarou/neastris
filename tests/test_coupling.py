"""Checks for centroid-based radiative coupling between facets."""

from dataclasses import FrozenInstanceError, dataclass, field, replace
from unittest.mock import Mock

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from astris import Body, Material, Scene
from astris.body import create_concave_body, create_pyramid_body
from astris.scene import general


@dataclass(frozen=True, eq=False)
class CouplingScene(Scene):
    """Concrete scene for tests of geometric thermal coupling."""

    n_sampling: int = field(default=64, kw_only=True)

    def _harmonic_parameters(self, order):
        return np.zeros(len(self.body.facets)), np.zeros(len(self.body.facets))

    def _observer_visibility(self, t):
        return np.maximum(self.observer_mu(t), 0.0)


@dataclass(frozen=True, eq=False)
class HeatedCouplingScene(CouplingScene):
    """Scene with prescribed zeroth-order solar-heating coefficients."""

    heating: tuple[float, ...] = field(kw_only=True)

    def _harmonic_parameters(self, order):
        coeff = np.asarray(self.heating) if order == 0 else np.zeros_like(
            self.heating, dtype=float
        )
        return coeff, np.zeros_like(coeff)


@pytest.fixture
def facing_vertices():
    """Facing triangles of areas 1.5 and 6, four units apart along x."""

    triangle = np.array([[0, -1, -1], [0, 1, 0], [0, 0, 1]], dtype=float)
    return np.array([triangle, 2 * triangle[::-1] + [4, 0, 0]])


def _equilibrium_solve_count(solve):
    """Count equilibrium solves separately from harmonic batches."""

    return sum(call.args[0].ndim == 2 for call in solve.call_args_list)


@pytest.mark.parametrize('distance', [2.0, 4.0])
def test_coupling_uses_emitting_area_and_inverse_square_distance(
    facing_vertices, distance
):
    facing_vertices[1, :, 0] = distance
    scene = CouplingScene(Body(facing_vertices, Material(100.0), 100.0), 1.0)
    expected = np.array([[0.0, 6.0], [1.5, 0.0]]) / (np.pi * distance**2)

    assert scene._thermal_coupling.shape == (2, 2)
    assert_allclose(scene._thermal_coupling, expected, rtol=1e-15)
    assert_allclose(
        general._compute_thermal_coupling(
            scene.body, ~np.eye(2, dtype=bool)
        ),
        expected, rtol=1e-15,
    )


def test_coupling_uses_both_incidence_cosines(facing_vertices):
    facing_vertices[1] += [0.0, 3.0, 0.0]
    scene = CouplingScene(Body(facing_vertices, Material(100.0), 100.0), 1.0)
    # The separation is (4, 3, 0), so both incidence cosines are 4/5.
    expected = np.array([[0.0, 6.0], [1.5, 0.0]]) * (4 / 5)**2 / (25 * np.pi)

    assert_allclose(scene._thermal_coupling, expected, rtol=1e-15)


@pytest.mark.parametrize('reversed_facets', [[0], [1], [0, 1]])
def test_coupling_excludes_each_back_facing_facet(
    facing_vertices, reversed_facets
):
    facing_vertices[reversed_facets] = facing_vertices[reversed_facets, ::-1]
    scene = CouplingScene(Body(facing_vertices, Material(100.0), 100.0), 1.0)

    assert_array_equal(scene._thermal_coupling, np.zeros((2, 2)))


def test_coupling_excludes_centroid_paths_blocked_by_another_facet(
    facing_vertices,
):
    blocker = facing_vertices[0] + [2.0, 0.0, 0.0]
    vertices = np.concatenate((facing_vertices, blocker[np.newaxis]))
    scene = CouplingScene(Body(vertices, Material(100.0), 100.0), 1.0)

    assert scene._thermal_coupling[0, 1] == 0.0
    assert scene._thermal_coupling[1, 0] == 0.0
    assert scene._thermal_coupling[1, 2] > 0.0
    assert scene._thermal_coupling[2, 1] > 0.0


def test_coupling_in_concave_body_obeys_area_reciprocity():
    body = create_concave_body()
    scene = CouplingScene(body, 1.0)
    coupling = scene._thermal_coupling
    exchange = body.areas[..., np.newaxis] * coupling

    assert np.all(np.isfinite(coupling))
    assert np.all(coupling >= 0.0)
    assert np.all(coupling[4:, 4:][~np.eye(4, dtype=bool)] > 0.0)
    assert_array_equal(np.diag(coupling), np.zeros(8))
    assert_allclose(coupling[:4], 0.0, atol=1e-15)
    assert_allclose(coupling[:, :4], 0.0, atol=1e-15)
    assert_allclose(exchange, exchange.T, atol=1e-15)


def test_coupling_is_zero_for_outward_facets_of_a_convex_body():
    scene = CouplingScene(create_pyramid_body(), 1.0)

    assert_allclose(scene._thermal_coupling, 0.0, atol=1e-15)


@pytest.mark.parametrize('facet_count', [1, 2])
def test_coupling_excludes_self_and_coincident_centroids(
    facing_vertices, facet_count
):
    vertices = np.array([facing_vertices[0], facing_vertices[0, ::-1]])
    body = Body(vertices[:facet_count], Material(100.0), 100.0)

    with np.errstate(all='raise'):
        scene = CouplingScene(body, 1.0)

    assert_array_equal(
        scene._thermal_coupling, np.zeros((facet_count, facet_count))
    )


@pytest.mark.parametrize('scale', [1e-3, 1.0, 1e3])
def test_coupling_preserves_rigid_transforms_and_uniform_scaling(
    facing_vertices, scale
):
    c, s = np.cos(0.7), np.sin(0.7)
    rotation = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    vertices = scale * (facing_vertices @ rotation.T + [5, -3, 7])
    original = CouplingScene(
        Body(facing_vertices, Material(100.0), 100.0), 1.0
    )
    transformed = CouplingScene(Body(vertices, Material(100.0), 100.0), 1.0)

    assert_allclose(
        transformed._thermal_coupling, original._thermal_coupling, rtol=1e-14
    )


def test_coupling_is_immutable_and_independent_of_material_and_placement(
    facing_vertices,
):
    scene = CouplingScene(Body(facing_vertices, Material(100.0), 100.0), 1.0)
    expected = scene._thermal_coupling.copy()
    scene.body.material.emissivity = 0.5
    placed = replace(scene, pole=(0.4, 0.6), phase_angle=0.7, distance=2.0)

    assert_array_equal(scene._thermal_coupling, expected)
    assert_array_equal(
        general._compute_thermal_coupling(
            scene.body, ~np.eye(2, dtype=bool)
        ),
        expected,
    )
    assert_array_equal(placed._thermal_coupling, expected)
    with pytest.raises(ValueError, match='read-only'):
        scene._thermal_coupling[0, 1] = 0.0
    with pytest.raises(FrozenInstanceError):
        scene._thermal_coupling = expected


@pytest.mark.parametrize('heating', [(2.0, 0.6), (2.0, 0.0), (0.0, 0.0)])
@pytest.mark.parametrize('emissivity', [0.2, 0.7, 1.0])
def test_equilibrium_temperature_matches_two_facet_analytic_solution(
    facing_vertices, heating, emissivity
):
    material = Material(100.0, emissivity=emissivity)
    scene = HeatedCouplingScene(
        Body(facing_vertices, material, 100.0), 1.0, heating=heating
    )
    q = scene.thermal_input * np.asarray(heating) / 2
    a = emissivity * 6 / (16 * np.pi)
    b = emissivity * 1.5 / (16 * np.pi)
    emitted_flux = np.array([q[0] + a * q[1], q[1] + b * q[0]]) / (1 - a * b)
    expected = (emitted_flux / (emissivity * 5.670374419e-8))**0.25

    with np.errstate(all='raise'):
        actual = scene.equilibrium_temperature

    assert actual.shape == (2,)
    assert_allclose(actual, expected, rtol=1e-14)


@pytest.mark.parametrize('emissivity', [0.2, 0.7, 1.0])
def test_equilibrium_temperature_recovers_prescribed_concave_body_solution(
    emissivity,
):
    body = create_concave_body()
    body.material.emissivity = emissivity
    geometry = CouplingScene(body, 1.0)
    emitted_flux = np.full(len(body.facets), 300.0)
    absorbed_flux = emitted_flux - (
        emissivity * geometry._thermal_coupling @ emitted_flux
    )
    heating = tuple(2 * absorbed_flux / geometry.thermal_input)
    scene = HeatedCouplingScene(body, 1.0, heating=heating)
    expected = (300.0 / (emissivity * 5.670374419e-8))**0.25

    assert_allclose(scene.equilibrium_temperature, expected, rtol=1e-14)


@pytest.mark.parametrize('heating', [(2.0,), (0.0,)])
@pytest.mark.parametrize('emissivity', [0.2, 1.0])
def test_equilibrium_temperature_keeps_single_facet_and_dark_cases(
    facing_vertices, heating, emissivity
):
    material = Material(100.0, emissivity=emissivity)
    scene = HeatedCouplingScene(
        Body(facing_vertices[:1], material, 100.0), 1.0, heating=heating
    )
    expected = (
        scene.thermal_input * np.asarray(heating)
        / (2 * emissivity * 5.670374419e-8)
    )**0.25

    with np.errstate(all='raise'):
        actual = scene.equilibrium_temperature

    assert actual.shape == (1,)
    assert_allclose(actual, expected, rtol=1e-14)


def test_equilibrium_temperature_uses_current_material_properties(
    facing_vertices,
):
    material = Material(100.0, emissivity=0.7)
    scene = HeatedCouplingScene(
        Body(facing_vertices, material, 100.0), 1.0, heating=(2.0, 0.0)
    )
    before = scene.equilibrium_temperature
    coupling = scene._thermal_coupling
    material.emissivity = 0.2
    material.albedo = 0.1
    emitted_flux = material.emissivity * 5.670374419e-8 * (
        scene.equilibrium_temperature**4
    )

    assert not np.allclose(scene.equilibrium_temperature, before)
    assert_allclose(
        emitted_flux - material.emissivity * coupling @ emitted_flux,
        scene.thermal_input * scene.q0 / 2,
        rtol=1e-14,
        atol=1e-12,
    )
    assert scene._thermal_coupling is coupling


def test_equilibrium_temperature_reuses_solve_for_unchanged_material(
    facing_vertices, monkeypatch,
):
    material = Material(100.0)
    solve = Mock(wraps=np.linalg.solve)
    monkeypatch.setattr(np.linalg, 'solve', solve)
    scene = HeatedCouplingScene(
        Body(facing_vertices, material, 100.0), 1.0, heating=(2.0, 0.0)
    )

    temperature = scene.equilibrium_temperature
    assert scene.equilibrium_temperature is temperature
    material.albedo = float(material.albedo)
    material.emissivity = float(material.emissivity)
    material.thermal_inertia = 200.0
    material.density = 800.0
    material.specific_heat_capacity = 1500.0
    assert scene.equilibrium_temperature is temperature
    scene.surface_temperature(np.array([0.0, 25.0]))

    assert _equilibrium_solve_count(solve) == 1
    with pytest.raises(ValueError, match='read-only'):
        temperature[0] = 0.0


@pytest.mark.parametrize(
    ('name', 'value'), [('albedo', 0.1), ('emissivity', 0.2)]
)
def test_equilibrium_temperature_recomputes_after_material_change(
    facing_vertices, monkeypatch, name, value,
):
    material = Material(100.0)
    solve = Mock(wraps=np.linalg.solve)
    monkeypatch.setattr(np.linalg, 'solve', solve)
    scene = HeatedCouplingScene(
        Body(facing_vertices, material, 100.0), 1.0, heating=(2.0, 0.0)
    )

    before = scene.equilibrium_temperature
    original_value = getattr(material, name)
    setattr(material, name, value)
    after = scene.equilibrium_temperature

    assert not np.allclose(after, before)
    assert scene.equilibrium_temperature is after
    assert _equilibrium_solve_count(solve) == 2
    emitted = material.emissivity * 5.670374419e-8 * after**4
    assert_allclose(
        emitted - material.emissivity * scene._thermal_coupling @ emitted,
        scene.thermal_input * scene.q0 / 2,
        rtol=1e-14, atol=1e-12,
    )

    setattr(material, name, original_value)
    restored = scene.equilibrium_temperature
    assert _equilibrium_solve_count(solve) == 3
    assert_allclose(restored, before, rtol=1e-14)


def test_coupled_equilibrium_is_baseline_of_temperature_profile(
    facing_vertices,
):
    scene = HeatedCouplingScene(
        Body(facing_vertices, Material(100.0), 100.0), 1.0,
        expansion_order=0, heating=(2.0, 0.0),
    )
    profile = scene.temperature_profile(np.array([0.0, 25.0]), [0.0, 0.001])
    expected = np.broadcast_to(
        scene.equilibrium_temperature[..., np.newaxis, np.newaxis], (2, 2, 2)
    )

    assert np.all(scene.equilibrium_temperature > 0.0)
    assert_allclose(profile, expected, rtol=1e-14)
    assert_allclose(scene.surface_temperature([0.0, 25.0]), profile[:, :, 0])


@pytest.mark.parametrize('coupling', [1.0, 2.0])
def test_equilibrium_temperature_rejects_singular_or_negative_flux(
    facing_vertices, coupling, monkeypatch
):
    monkeypatch.setattr(
        general, '_compute_thermal_coupling',
        Mock(return_value=np.array([[0.0, coupling], [coupling, 0.0]])),
    )

    error = np.linalg.LinAlgError if coupling == 1.0 else ValueError
    with pytest.raises(error):
        HeatedCouplingScene(
            Body(facing_vertices, Material(100.0, emissivity=1.0), 100.0),
            1.0, heating=(2.0, 2.0),
        )

    material = Material(100.0, emissivity=0.2)
    scene = HeatedCouplingScene(
        Body(facing_vertices, material, 100.0), 1.0, heating=(2.0, 2.0),
    )
    temperature = scene.equilibrium_temperature
    solve = Mock(wraps=np.linalg.solve)
    monkeypatch.setattr(np.linalg, 'solve', solve)
    material.emissivity = 1.0

    for _ in range(2):
        with pytest.raises(error):
            _ = scene.equilibrium_temperature
    assert solve.call_count == 2
    material.emissivity = 0.2
    assert scene.equilibrium_temperature is temperature
