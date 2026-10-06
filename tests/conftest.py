"""Shared model-coordinate facet geometry."""

import pytest

from astris import Facet


@pytest.fixture
def axis_facets():
    """Triangles whose model-frame normals are +x, +y, and +z."""

    return [
        Facet([(0, 0, 0), (0, 1, 0), (0, 0, 1)]),
        Facet([(0, 0, 0), (0, 0, 1), (1, 0, 0)]),
        Facet([(0, 0, 0), (1, 0, 0), (0, 1, 0)]),
    ]
