#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Sphere sampling, surface triangulation, and mesh occlusion."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import open3d as o3d
from numpy.typing import NDArray
from scipy.spatial import ConvexHull, QhullError


__all__ = [
    'fibonacci_sphere',
    'tessellation',
    'sample_facet_points',
]

_FACET_SAMPLE_WEIGHTS = (
    np.array([(7 - i - j, j, i) for i in range(8) for j in range(8 - i)]) / 7.0
)
_FACET_SAMPLE_WEIGHTS.setflags(write=False)

# Centroids of the 36 equal-area triangles from six divisions per edge.
_FACET_CENTROID_WEIGHTS = (
    np.array(
        [
            (6 - i - j - 2 / 3, j + 1 / 3, i + 1 / 3)
            for i in range(6)
            for j in range(6 - i)
        ]
        + [
            (6 - i - j - 4 / 3, j + 2 / 3, i + 2 / 3)
            for i in range(5)
            for j in range(5 - i)
        ]
    )
    / 6.0
)
_FACET_CENTROID_WEIGHTS.setflags(write=False)


def fibonacci_sphere(
    n_side: int,
    x_scale: float = 1.0,
    y_scale: float = 1.0,
    z_scale: float = 1.0,
) -> NDArray:
    """Return a scaled Fibonacci lattice on the unit sphere.

    The lattice follows González (2010) and is approximately uniform
    before scaling. It excludes the poles and includes [x_scale, 0, 0].
    Positive scales define ellipsoid semi-axes; negative scales reflect
    an axis and zero scales collapse it. For Body geometry, the scales
    refer to the model frame.

    Arguments:
        n_side (int):
            Nonnegative number of points on each side of the equator.
            The total number of points is 2 * n_side + 1.
        x_scale (float):
            Finite multiplier for the x coordinates. Defaults to 1.0.
        y_scale (float):
            Finite multiplier for the y coordinates. Defaults to 1.0.
        z_scale (float):
            Finite multiplier for the z coordinates. Defaults to 1.0.

    Returns:
        NDArray:
            Scaled Cartesian coordinates with shape (2 * n_side + 1, 3),
            ordered by increasing unscaled z coordinate. For tessellation,
            use n_side >= 2 and nonzero scales to obtain a closed surface.

    References:
        González, Á. (2010). Measurement of Areas on a Sphere Using
        Fibonacci and Latitude–Longitude Lattices.
        Mathematical Geosciences, 42, 49–64.
        https://doi.org/10.1007/s11004-009-9257-x
    """
    if not isinstance(n_side, (int, np.integer)) or isinstance(
        n_side, (bool, np.bool_)
    ):
        raise TypeError('n_side must be an integer')
    if n_side < 0:
        raise ValueError('n_side must be nonnegative')
    n_side = int(n_side)
    scales = np.asarray([x_scale, y_scale, z_scale], dtype=np.float64)
    if scales.shape != (3,) or not np.all(np.isfinite(scales)):
        raise ValueError(
            'x_scale, y_scale, and z_scale must be finite scalars'
        )

    index = np.arange(-n_side, n_side + 1, dtype=np.float64)
    n_point = 2 * n_side + 1
    z = 2.0 * index / n_point
    radius = np.sqrt(1.0 - z * z)
    golden_ratio = (1.0 + np.sqrt(5.0)) / 2.0
    longitude = 2.0 * np.pi / golden_ratio * index
    points = np.column_stack((
        radius * np.cos(longitude),
        radius * np.sin(longitude),
        z,
    ))
    return points * scales


def tessellation(points: NDArray) -> list[NDArray]:
    """Triangulate the convex hull of a three-dimensional point cloud.

    Each triangle's vertex order follows the right-hand rule with an
    outward normal. The returned arrays are suitable for Facet.

    Arguments:
        points (NDArray):
            Finite Cartesian coordinates with shape (N, 3), where N >= 4.
            The points must span three dimensions. Coordinates and their
            units are preserved; only convex-hull vertices are used.

    Returns:
        list[NDArray]:
            Triangle vertex arrays, each with shape (3, 3), suitable for
            ``[Facet(vertices) for vertices in tessellation(points)]``.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] < 4:
        raise ValueError('points must have shape (N, 3) with N >= 4')
    if not np.all(np.isfinite(points)):
        raise ValueError('points must contain only finite coordinates')

    try:
        hull = ConvexHull(points)
    except QhullError as error:
        raise ValueError(
            'points must define a nondegenerate three-dimensional convex hull'
        ) from error

    triangles = points[hull.simplices]
    normals = np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )
    inward = np.sum(normals * hull.equations[:, :3], axis=1) < 0.0
    triangles[inward] = triangles[inward, ::-1]
    return list(triangles)


def sample_facet_points(vertices: NDArray) -> NDArray:
    """Return 36 uniformly spaced barycentric samples of each triangle.

    Each edge is divided into seven equal intervals. The lattice includes
    three vertices, 18 additional edge points, and 15 interior points.

    Arguments:
        vertices (NDArray):
            Finite Cartesian vertex coordinates with shape (N, 3, 3),
            where N is the number of facets.

    Returns:
        NDArray:
            Sample coordinates with shape (N, 36, 3), preserving facet
            order, coordinate frame, and units.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    if vertices.ndim != 3 or vertices.shape[1:] != (3, 3):
        raise ValueError('vertices must have shape (N, 3, 3)')
    if not np.all(np.isfinite(vertices)):
        raise ValueError('vertices must contain only finite coordinates')

    return _FACET_SAMPLE_WEIGHTS @ vertices


@dataclass(frozen=True, eq=False)
class Raycaster:
    """Estimate the occluded area fraction of each triangular facet.

    Each facet is sampled at the centroids of 36 equal-area subtriangles.
    A sample is occluded if its ray intersects this mesh, including the
    body itself. Rays and vertices share the initial model frame.

    Arguments:
        vertices (NDArray):
            Finite triangle coordinates with shape (N, 3, 3), in facet
            order and initial model coordinates, as in Body.vertices(0).
    """

    vertices: o3d.core.Tensor = field(compare=False)
    indices: o3d.core.Tensor = field(init=False, repr=False, compare=False)
    samples: NDArray = field(init=False, repr=False, compare=False)
    scene: o3d.t.geometry.RaycastingScene = field(init=False, compare=False)

    def __post_init__(self):
        """Initialize the triangle mesh and interior facet samples."""
        vertices = np.asarray(self.vertices)
        if vertices.ndim != 3 or vertices.shape[1:] != (3, 3):
            raise ValueError('vertices must have shape (N, 3, 3)')
        if not np.all(np.isfinite(vertices)):
            raise ValueError('vertices must contain only finite coordinates')

        samples = self._build_samples(vertices)
        indices = self._build_indices(vertices)
        vertices = self._build_vertices(vertices)

        mesh = o3d.t.geometry.TriangleMesh(
            vertex_positions=vertices,
            triangle_indices=indices,
        )
        scene = o3d.t.geometry.RaycastingScene()
        _ = scene.add_triangles(mesh)

        object.__setattr__(self, 'vertices', vertices)
        object.__setattr__(self, 'indices', indices)
        object.__setattr__(self, 'samples', samples)
        object.__setattr__(self, 'scene', scene)

    @staticmethod
    def _build_vertices(vertices: NDArray) -> o3d.core.Tensor:
        """Return the mesh vertices in facet and vertex order.

        Arguments:
            vertices (NDArray):
                Facet vertex coordinates with shape (N, 3, 3).

        Returns:
            o3d.core.Tensor:
                Float32 coordinates with shape (3 * N, 3).
        """
        vertices = np.asarray(vertices).reshape(-1, 3)
        return o3d.core.Tensor(vertices, dtype=o3d.core.Dtype.Float32)

    @staticmethod
    def _build_indices(vertices: NDArray) -> o3d.core.Tensor:
        """Return triangle indices into the flattened mesh vertices.

        Arguments:
            vertices (NDArray):
                Facet vertex coordinates with shape (N, 3, 3).

        Returns:
            o3d.core.Tensor:
                Int32 indices with shape (N, 3), in facet order. Each
                triangle refers to its three consecutive mesh vertices.
        """
        vertices = np.asarray(vertices).reshape(-1, 3)
        vertex_indices = np.arange(vertices.shape[0]).reshape(-1, 3)
        return o3d.core.Tensor(vertex_indices, dtype=o3d.core.Dtype.Int32)

    @staticmethod
    def _build_samples(vertices: NDArray) -> NDArray:
        """Return centroids of 36 equal-area subtriangles per facet.

        Each edge is divided into six equal intervals. All samples lie
        strictly inside a nondegenerate facet.

        Arguments:
            vertices (NDArray):
                Facet vertex coordinates with shape (N, 3, 3).

        Returns:
            NDArray:
                Interior coordinates with shape (N, 36, 3), preserving
                facet order, coordinate frame, and units.
        """
        vertices = np.asarray(vertices, dtype=np.float64)
        return _FACET_CENTROID_WEIGHTS @ vertices

    @staticmethod
    def sun_direction(phase: NDArray, pole: tuple[float, float]) -> NDArray:
        """Return unit directions toward the Sun in the initial model frame.

        External +x is transformed by Rz(-phase) @ Q.T, where
        Q = Rz(longitude) @ Ry(pi / 2 - latitude), as in Scene.

        Arguments:
            phase (NDArray):
                Finite spin phases in radians with shape (N,), measured
                from the initial model orientation. Positive rotation
                takes model +x toward +y.
            pole (tuple[float, float]):
                Finite spin-axis longitude and latitude in the external
                frame, in radians. Latitude must lie in [-pi / 2, pi / 2],
                as in Scene.pole.

        Returns:
            NDArray:
                Unit directions toward the Sun with shape (N, 3), where
                N = phase.size, in phase order and expressed in the
                coordinate frame of the unrotated model geometry.
        """
        phase = np.asarray(phase, dtype=np.float64)
        if phase.ndim != 1 or not np.all(np.isfinite(phase)):
            raise ValueError(
                'phase must be a finite one-dimensional array in radians'
            )
        pole = np.asarray(pole, dtype=np.float64)
        if pole.shape != (2,) or not np.all(np.isfinite(pole)):
            raise ValueError(
                'pole must contain a finite longitude and latitude'
            )
        if not -np.pi / 2 <= pole[1] <= np.pi / 2:
            raise ValueError('pole latitude must lie in [-pi/2, pi/2] radians')

        longitude, latitude = pole
        dx = np.cos(longitude) * np.sin(latitude)
        dy = -np.sin(longitude)
        dz = np.cos(longitude) * np.cos(latitude)
        c, s = np.cos(phase), np.sin(phase)
        return np.column_stack((
            c * dx + s * dy,
            -s * dx + c * dy,
            np.full_like(phase, dz),
        ))

    def _eval(self, direction: NDArray, offset: float = 1e-3) -> NDArray:
        """Estimate occluded facet fractions for parallel rays.

        Rays follow r(s) = sample + s * direction. Intersections with
        this mesh, including the body itself, count as occlusion.

        Arguments:
            direction (NDArray):
                Finite, nonzero ray direction with shape (3,), in the
                initial model frame and common to all samples.
            offset (float):
                Nonnegative lower ray parameter s, used as tnear to omit
                near-origin intersections. Its distance from the origin
                is offset * norm(direction), in vertex-coordinate units.
                Defaults to 1e-3.

        Returns:
            NDArray:
                Fractions with shape (N,), in facet order. Each value is
                the number of occluded samples divided by 36: 0 means
                unobscured and 1 means fully occluded.
        """
        direction = np.asarray(direction, dtype=np.float64)
        if direction.shape != (3,):
            raise ValueError('direction must have shape (3,)')
        if not np.all(np.isfinite(direction)):
            raise ValueError('direction must contain only finite coordinates')

        rays = np.empty((self.samples.shape[:-1] + (6,)), dtype=np.float32)
        rays[..., :3] = self.samples
        rays[..., 3:] = direction
        rays = o3d.core.Tensor(rays)

        hit = self.scene.test_occlusions(rays, tnear=offset).numpy()
        return hit.mean(axis=1)

    def evaluate(
        self,
        pole: tuple[float, float],
        n_sampling: int = 3600,
        offset: float = 1e-3,
    ) -> NDArray:
        """Estimate solar occlusion for one full model rotation.

        The Sun is on external +x. Column k corresponds to spin phase
        2 * pi * k / n_sampling, excluding the repeated endpoint 2 * pi.

        Arguments:
            pole (tuple[float, float]):
                Finite spin-axis longitude and latitude in the external
                frame, in radians, as in Scene.pole. Latitude must lie
                in [-pi / 2, pi / 2].
            n_sampling (int):
                Positive number of uniformly spaced spin phases.
                Defaults to 3600.
            offset (float):
                Nonnegative minimum ray distance from each sample, in
                vertex-coordinate units, used to omit near-origin
                intersections. Defaults to 1e-3.

        Returns:
            NDArray:
                Occluded fractions with shape (N, n_sampling), in facet
                and phase order. Values range from 0 (unobscured) to
                1 (fully occluded), including occlusion by the body itself.
        """
        phase = np.linspace(0, 2 * np.pi, n_sampling, endpoint=False)
        direction = self.sun_direction(phase, pole)
        return np.array([self._eval(d, offset=offset) for d in direction]).T
