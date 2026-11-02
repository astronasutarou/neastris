"""Basic checks for body-fixed inertia and tumbling rotation."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris import LambertMaterial, TumblingBody
from neastris.body import (
    approximate_period_ratio, create_spherical_body, create_tumbling_body,
)


INERTIA = np.array([[0.84, 0.0, 0.12],
                    [0.0, 0.75, 0.0],
                    [0.12, 0.0, 0.91]])


def test_tumbling_body_keeps_initial_geometry_and_copies_inertia(axis_facets):
    tensor = INERTIA.copy()
    body = TumblingBody(
        axis_facets, 120.0, 12.0, inertia_tensor=tensor,
    )
    tensor[0, 0] = 2.0

    assert_array_equal(body.inertia_tensor, INERTIA)
    assert not body.inertia_tensor.flags.writeable
    assert_allclose(body.vertices(0.0), [f.vertices for f in axis_facets])


def test_tumbling_body_evaluates_component_periods(axis_facets):
    body = TumblingBody(
        axis_facets, 120.0, 12.0, inertia_tensor=INERTIA,
        max_denominator=10, phase_tolerance=1e-8,
    )

    assert_allclose(body.period_ratio, 5.0, atol=1e-12)
    assert body.period_ratio_fraction == (5, 1)
    assert body.closure_phase_error < 1e-12


def test_period_ratio_approximation_respects_denominator_bound():
    assert approximate_period_ratio(
        1.5, max_denominator=2, phase_tolerance=1e-10
    ) == (3, 2)
    with pytest.raises(ValueError, match='max_denominator'):
        approximate_period_ratio(
            1.5, max_denominator=1, phase_tolerance=1e-10
        )


def test_tumbling_attitude_preserves_rotation_and_momentum(axis_facets):
    body = TumblingBody(
        axis_facets, 120.0, 12.0, inertia_tensor=INERTIA,
        max_denominator=10, phase_tolerance=1e-8,
    )
    rotation = body._rotation_matrix(3.0)
    assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
    assert_allclose(body._rotation_matrix(12.0), np.eye(3), atol=1e-10)

    step = 1e-5
    derivative = (
        body._rotation_matrix(step) - body._rotation_matrix(-step)
    ) / (2 * step)
    omega = derivative[[2, 0, 1], [1, 2, 0]]
    momentum = INERTIA @ omega
    assert_allclose(momentum[:2], 0.0, atol=1e-9)
    assert momentum[2] > 0.0

    updated = body._with_updated_params(rotation_period=24.0)
    assert_allclose(updated._rotation_matrix(6.0), rotation, atol=1e-12)


def test_tumbling_builder_transforms_sphere_and_inertia():
    tilt = np.array([[0.8, 0.0, 0.6],
                     [0.0, 1.0, 0.0],
                     [-0.6, 0.0, 0.8]])
    matrix = tilt @ np.diag([1.0, 1.0, np.sqrt(0.5)])
    body = create_tumbling_body(
        5, 170.0, 23.0, material=LambertMaterial,
        transform_matrix=matrix, max_denominator=10, phase_tolerance=1e-8,
    )
    sphere = create_spherical_body(
        5, 170.0, 23.0, material=LambertMaterial, transform_matrix=matrix,
    )

    assert isinstance(body, TumblingBody)
    assert_allclose(body.vertices(0.0), sphere.vertices(0.0), atol=1e-14)
    assert_allclose(body.inertia_tensor, INERTIA, atol=1e-14)
    assert body.material == sphere.material
    assert body.rotation_period == 23.0


def test_tumbling_builder_deforms_a_reference_inertia_tensor():
    reference = np.array([[3.0, 0.0, 0.0],
                          [0.0, 4.36, -0.48],
                          [0.0, -0.48, 4.64]])
    initial_axes = np.array([[1.0, 0.0, 0.0],
                             [0.0, 0.8, -0.6],
                             [0.0, 0.6, 0.8]])
    tilt = np.array([[0.8, 0.0, 0.6],
                     [0.0, 1.0, 0.0],
                     [-0.6, 0.0, 0.8]])
    stretch = np.diag([1.0 / np.sqrt(3.0),
                       1.0 / np.sqrt(2.0),
                       1.0 / np.sqrt(2.0)])
    matrix = tilt @ stretch @ initial_axes.T
    body = create_tumbling_body(
        5, 170.0, 23.0, material=LambertMaterial,
        transform_matrix=matrix, inertia_tensor=reference,
        max_denominator=10, phase_tolerance=1e-8,
    )

    assert_allclose(body.inertia_tensor, 2.0 * INERTIA, atol=1e-14)
    assert body.period_ratio_fraction == (5, 1)
