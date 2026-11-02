"""Basic checks for body-fixed inertia and tumbling rotation."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris import TumblingBody
from neastris.body import approximate_period_ratio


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
