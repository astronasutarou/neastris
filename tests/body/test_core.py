"""Checks for immutable body geometry and model-frame rotation."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris import Body, Facet, LambertMaterial


def test_body_preserves_geometry_and_immutable_material():
    facet = Facet([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    facets = [facet]
    material = LambertMaterial(thermal_inertia=200.0)
    body = Body(facets=facets, material=material, rotation_period=3600.0)
    facets.clear()

    assert body.facets == (facet,)
    assert body.material is material
    assert body.rotation_period == 3600.0
    assert_array_equal(body._normals, [[0, 0, 1]])
    assert_array_equal(body.facets[0].vertices, facet.vertices)
    with pytest.raises(FrozenInstanceError):
        material.thermal_inertia = 100.0
    with pytest.raises(FrozenInstanceError):
        body.material.albedo = 0.1
    assert body.material.thermal_inertia == 200.0


@pytest.mark.parametrize('facet_count', [1, 3])
def test_body_accepts_coordinate_array_and_thermal_inertia(
    axis_facets, facet_count
):
    facets = axis_facets[:facet_count]
    vertices = np.array([facet.vertices for facet in facets])
    reference = Body(facets, LambertMaterial(100.0), rotation_period=4.0)
    body = Body(vertices, 100.0, rotation_period=4.0)
    vertices[:] = 0.0

    assert isinstance(body.facets, tuple)
    assert all(isinstance(facet, Facet) for facet in body.facets)
    assert isinstance(body.material, LambertMaterial)
    assert body.material == reference.material
    assert_array_equal(body.vertices(), reference.vertices())
    assert_allclose(body.vertices(0.7), reference.vertices(0.7))
    assert_allclose(body.normals(0.7), reference.normals(0.7))
    assert_array_equal(body.areas, reference.areas)
    assert all(not facet.vertices.flags.writeable for facet in body.facets)


@pytest.mark.parametrize('value', [100.0, np.float32(100), np.float64(100)])
def test_body_converts_floating_thermal_inertia_to_immutable_material(
    axis_facets, value
):
    body = Body(axis_facets, value, rotation_period=4.0)
    other = Body(axis_facets, value, rotation_period=4.0)

    assert isinstance(body.material, LambertMaterial)
    assert body.material == LambertMaterial(100.0)
    assert body.material is not other.material
    with pytest.raises(FrozenInstanceError):
        body.material.thermal_inertia = 200.0
    assert body.material.thermal_inertia == 100.0
    assert other.material.thermal_inertia == 100.0


@pytest.mark.parametrize(
    ('vertices', 'error'),
    [
        (np.zeros((3, 3)), TypeError),
        (np.zeros((1, 3, 2)), TypeError),
        (np.full((1, 3, 3), np.nan), ValueError),
        (np.zeros((1, 3, 3)), ValueError),
    ],
)
def test_body_rejects_invalid_coordinate_arrays(vertices, error):
    with pytest.raises(error):
        Body(vertices, LambertMaterial(100.0), rotation_period=4.0)


@pytest.mark.parametrize('value', [0.0, -1.0, np.nan, np.inf])
def test_body_rejects_invalid_floating_thermal_inertia(axis_facets, value):
    with pytest.raises(ValueError, match='thermal_inertia'):
        Body(axis_facets, value, rotation_period=4.0)


@pytest.mark.parametrize(
    'attribute', ['facets', 'material', 'rotation_period']
)
def test_body_attributes_cannot_be_reassigned(axis_facets, attribute):
    body = Body(axis_facets, LambertMaterial(100.0), rotation_period=4.0)

    with pytest.raises(FrozenInstanceError):
        setattr(body, attribute, getattr(body, attribute))


def test_body_facet_collection_and_geometry_are_readonly(axis_facets):
    body = Body(axis_facets, LambertMaterial(100.0), rotation_period=4.0)

    with pytest.raises(TypeError):
        body.facets[0] = axis_facets[1]
    with pytest.raises(AttributeError):
        body.facets.append(axis_facets[0])
    with pytest.raises(ValueError):
        body.areas[0] = 2.0
    with pytest.raises(ValueError):
        body._normals[0] = [0, 0, 1]
    with pytest.raises(ValueError):
        body.facets[0].vertices[0] = [1, 1, 1]


def test_rotation_frequencies_and_replacement(axis_facets):
    body = Body(axis_facets[:1], LambertMaterial(200.0), rotation_period=4.0)
    assert body.rotation_frequency == pytest.approx(0.25)
    assert body.angular_frequency == pytest.approx(np.pi / 2)

    updated = replace(body, rotation_period=8.0)
    assert updated.rotation_frequency == pytest.approx(0.125)
    assert updated.angular_frequency == pytest.approx(np.pi / 4)
    assert body.rotation_period == 4.0
    assert updated.facets == body.facets
    assert updated.material is body.material


@pytest.mark.parametrize('period', [0.0, -1.0, np.nan, np.inf, -np.inf])
def test_invalid_rotation_period_is_rejected(axis_facets, period):
    with pytest.raises(ValueError, match='rotation_period'):
        Body(axis_facets[:1], LambertMaterial(200.0), rotation_period=period)


def test_invalid_facet_type_is_rejected():
    with pytest.raises(TypeError, match='Facet'):
        Body([object()], LambertMaterial(200.0), rotation_period=3600.0)


@pytest.mark.parametrize(
    'material', [object(), 100, True, '100', np.array(100.0)]
)
def test_invalid_material_type_is_rejected(axis_facets, material):
    with pytest.raises(TypeError, match='BaseMaterial'):
        Body(axis_facets[:1], material, rotation_period=3600.0)


@pytest.mark.parametrize(
    ('time', 'expected'),
    [
        (0.0, [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
        (1.0, [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]),
        (4.0, [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
        (-1.0, [[0, -1, 0], [1, 0, 0], [0, 0, 1]]),
    ],
)
def test_normals_rotate_about_model_z(axis_facets, time, expected):
    body = Body(axis_facets, LambertMaterial(100.0), rotation_period=4.0)
    assert_allclose(body.normals(time), expected, atol=1e-15)


@pytest.mark.parametrize('facet_count', [1, 3])
def test_normals_preserve_geometry_and_facet_axis(axis_facets, facet_count):
    body = Body(
        axis_facets[:facet_count], LambertMaterial(100.0), rotation_period=3.0
    )
    initial = body._normals.copy()
    rotated = body.normals(0.7)

    assert rotated.shape == (facet_count, 3)
    assert_allclose(np.linalg.norm(rotated, axis=1), np.ones(facet_count))
    assert_array_equal(rotated[:, 2], initial[:, 2])
    assert_array_equal(body._normals, initial)
    rotated[:] = 0.0
    assert_array_equal(body._normals, initial)
    assert_allclose(np.linalg.norm(body.normals(0.7), axis=1), 1.0)


@pytest.mark.parametrize(
    'time', [np.nan, np.inf, -np.inf, np.array([1.0]), np.array([[1.0]])]
)
def test_normals_reject_nonfinite_or_nonscalar_times(axis_facets, time):
    body = Body(axis_facets[:1], LambertMaterial(100.0), rotation_period=4.0)
    with pytest.raises(ValueError, match='finite scalar'):
        body.normals(time)
