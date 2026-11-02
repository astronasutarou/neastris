"""Basic checks for body-fixed inertia and tumbling rotation."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from neastris import TumblingBody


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
