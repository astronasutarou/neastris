"""Shared facet geometry and scene fixtures."""

from dataclasses import dataclass

import numpy as np
import pytest

from neastris import (
    BaseMaterial, Body, ConvexScene, Facet, LambertMaterial, Scene,
)
from neastris.geometry import Raycaster
from neastris.material import SmoothSurface


@pytest.fixture
def angular_material_class():
    """Material class with a symmetric, angle-dependent reflection law."""

    @dataclass(frozen=True)
    class AngularMaterial(SmoothSurface, BaseMaterial):
        def brdf(self, μ_in, μ_out, φ):
            return (self.albedo / np.pi) * (
                1.0 + (μ_in - 2.0 / 3.0) * (μ_out - 2.0 / 3.0)
            )

    return AngularMaterial


@pytest.fixture
def axis_facets():
    """Triangles whose model-frame normals are +x, +y, and +z."""

    return [
        Facet([(0, 0, 0), (0, 1, 0), (0, 0, 1)]),
        Facet([(0, 0, 0), (0, 0, 1), (1, 0, 0)]),
        Facet([(0, 0, 0), (1, 0, 0), (0, 1, 0)]),
    ]


@pytest.fixture
def unequal_area_facets():
    """Triangles with normals +x, +y, +z and areas 1, 3, 2."""

    return [
        Facet([(0, 0, 0), (0, 2, 0), (0, 0, 1)]),
        Facet([(0, 0, 0), (0, 0, 3), (2, 0, 0)]),
        Facet([(0, 0, 0), (2, 0, 0), (0, 2, 0)]),
    ]


@pytest.fixture
def thermal_scenes(unequal_area_facets):
    """A three-facet scene and matching scenes for each individual facet."""

    facets = unequal_area_facets
    material = LambertMaterial(200.0)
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


@pytest.fixture
def facing_vertices():
    """Facing triangles of areas 1.5 and 6, four units apart along x."""

    triangle = np.array([[0, -1, -1], [0, 1, 0], [0, 0, 1]], dtype=float)
    return np.array([triangle, 2 * triangle[::-1] + [4, 0, 0]])


@pytest.fixture
def smooth_scene(axis_facets, monkeypatch):
    """A scene with independently prescribed directional visibility."""

    directions = []

    def evaluate(caster, direction, offset=1e-3):
        directions.append(direction.copy())
        azimuth = np.arctan2(direction[1], direction[0])
        return np.array([
            0.5 + 0.2 * np.cos(azimuth) + 0.1 * np.sin(2 * azimuth),
            0.25 + 0.1 * np.cos(azimuth + 0.3),
        ])

    monkeypatch.setattr(Raycaster, '_eval', evaluate)
    scene = Scene(
        Body(axis_facets[:2], LambertMaterial(100.0), 4.0),
        distance=1.0, phase_angle=0.7, expansion_order=3, n_sampling=64,
    )
    return scene, directions
