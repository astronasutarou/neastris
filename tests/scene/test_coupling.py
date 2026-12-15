"""Checks for geometric radiative coupling and facet reciprocity."""

from dataclasses import FrozenInstanceError, dataclass, field, replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris import Body, LambertMaterial, Scene
from neastris.body import create_concave_body, create_pyramid_body
from neastris.scene import thermal


@dataclass(frozen=True, eq=False)
class CouplingScene(Scene):
    """Concrete scene for tests of geometric thermal coupling."""

    n_sampling: int = field(default=64, kw_only=True)

    def _harmonic_parameters(self, order):
        return np.zeros(len(self.body.facets)), np.zeros(len(self.body.facets))

    def observer_visibility(self, t):
        return np.maximum(self.observer_mu(t), 0.0)


@pytest.mark.parametrize('distance', [2.0, 4.0])
def test_coupling_uses_emitting_area_and_inverse_square_distance(
    facing_vertices, distance
):
    facing_vertices[1, :, 0] = distance
    scene = CouplingScene(
        Body(facing_vertices, LambertMaterial(100.0), 100.0), 1.0
    )
    expected = np.array([[0.0, 6.0], [1.5, 0.0]]) / (np.pi * distance**2)

    assert scene._thermal_coupling.shape == (2, 2)
    assert_allclose(scene._thermal_coupling, expected, rtol=1e-15)
    assert_allclose(
        thermal._compute_thermal_coupling(scene.body, ~np.eye(2, dtype=bool)),
        expected,
        rtol=1e-15,
    )


def test_coupling_across_batches_skips_coincident_centroids(facing_vertices):
    body = Body(facing_vertices[[0, 1, 0]], LambertMaterial(100.0), 100.0)
    visibility = ~np.eye(3, dtype=bool)
    expected = np.array([[0, 6, 0], [1.5, 0, 1.5], [0, 6, 0]]) / (16 * np.pi)

    with np.errstate(all='raise'):
        coupling = thermal._compute_thermal_coupling(
            body, visibility, batch_size=3
        )

    assert_allclose(coupling, expected, rtol=1e-15)


def test_coupling_uses_both_incidence_cosines(facing_vertices):
    facing_vertices[1] += [0.0, 3.0, 0.0]
    scene = CouplingScene(
        Body(facing_vertices, LambertMaterial(100.0), 100.0), 1.0
    )
    # The separation is (4, 3, 0), so both incidence cosines are 4/5.
    expected = np.array([[0.0, 6.0], [1.5, 0.0]]) * (4 / 5) ** 2 / (25 * np.pi)

    assert_allclose(scene._thermal_coupling, expected, rtol=1e-15)


@pytest.mark.parametrize('reversed_facets', [[0], [1], [0, 1]])
def test_coupling_excludes_each_back_facing_facet(
    facing_vertices, reversed_facets
):
    facing_vertices[reversed_facets] = facing_vertices[reversed_facets, ::-1]
    scene = CouplingScene(
        Body(facing_vertices, LambertMaterial(100.0), 100.0), 1.0
    )

    assert_array_equal(scene._thermal_coupling, np.zeros((2, 2)))


def test_coupling_excludes_centroid_paths_blocked_by_another_facet(
    facing_vertices,
):
    blocker = facing_vertices[0] + [2.0, 0.0, 0.0]
    vertices = np.concatenate((facing_vertices, blocker[np.newaxis]))
    scene = CouplingScene(Body(vertices, LambertMaterial(100.0), 100.0), 1.0)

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
    body = Body(vertices[:facet_count], LambertMaterial(100.0), 100.0)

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
        Body(facing_vertices, LambertMaterial(100.0), 100.0), 1.0
    )
    transformed = CouplingScene(
        Body(vertices, LambertMaterial(100.0), 100.0), 1.0
    )

    assert_allclose(
        transformed._thermal_coupling, original._thermal_coupling, rtol=1e-14
    )


def test_coupling_is_immutable_and_independent_of_material_and_placement(
    facing_vertices,
):
    scene = CouplingScene(
        Body(facing_vertices, LambertMaterial(100.0), 100.0), 1.0
    )
    expected = scene._thermal_coupling.copy()
    placed = replace(scene, distance=2.0).with_updated_params(
        pole=(0.4, 0.6),
        phase_angle=0.7,
        material=replace(scene.body.material, emissivity=0.5),
    )

    assert_array_equal(scene._thermal_coupling, expected)
    assert_array_equal(
        thermal._compute_thermal_coupling(scene.body, ~np.eye(2, dtype=bool)),
        expected,
    )
    assert_array_equal(placed._thermal_coupling, expected)
    with pytest.raises(ValueError, match='read-only'):
        scene._thermal_coupling[0, 1] = 0.0
    with pytest.raises(FrozenInstanceError):
        scene._thermal_coupling = expected
