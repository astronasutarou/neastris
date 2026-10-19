"""Small scene fixtures shared by update tests."""

from dataclasses import replace

import pytest

from neastris import ConvexScene, LSLMaterial, Scene
from neastris.body import (
    create_concave_body,
    create_pyramid_body,
    create_single_facet_body,
)


@pytest.fixture(params=[ConvexScene, Scene], ids=['convex', 'nonconvex'])
def scene_factory(request, crater_coefficients):
    """Construct either scene class, using several facets unless specified."""

    scene_type = request.param
    material = LSLMaterial(
        200.0,
        albedo=0.25,
        emissivity=0.8,
        lambert_fraction=0.4,
        opening_angle=0.4,
        covering_factor=0.3,
    )

    def create(builder=None, *, expansion_order=3):
        if builder is None:
            builder = (
                create_concave_body
                if scene_type is Scene
                else create_pyramid_body
            )
        options = {'n_sampling': 32} if scene_type is Scene else {}
        return scene_type(
            replace(builder(), material=material),
            1.3,
            phase_angle=0.7,
            pole=(0.4, 0.6),
            subsurface_depth=0.001,
            expansion_order=expansion_order,
            **options,
        )

    return create


@pytest.fixture
def scene(scene_factory):
    return scene_factory()


@pytest.fixture
def simple_scene():
    """Exercise argument handling shared by both scene classes."""

    return ConvexScene(
        create_single_facet_body(200.0, 100.0),
        1.3,
        phase_angle=0.7,
        pole=(0.4, 0.6),
        subsurface_depth=0.001,
        expansion_order=3,
    )
