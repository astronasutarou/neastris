#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Surface geometry, model-frame directions, and mesh visibility."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import open3d as o3d
from numpy.typing import NDArray
from scipy.spatial import ConvexHull, QhullError


__all__ = [
    'fibonacci_sphere',
    'tessellation',
    'sun_direction',
    'observer_direction',
]


def _equal_area_subtriangles(n: int) -> NDArray:
    """Partition a barycentric reference triangle into equal-area triangles.

    Each edge is divided into n equal intervals, producing n² triangles.

    Arguments:
        n (int):
            Positive number of divisions per edge.

    Returns:
        NDArray:
            Barycentric vertex coordinates with shape (n², 3, 3).
            Each subtriangle has 1 / n² of the reference triangle's area.
    """

    if not isinstance(n, (int, np.integer)) or isinstance(n, (bool, np.bool_)):
        raise TypeError('n must be an integer')
    if n < 1:
        raise ValueError('n must be positive')
    triangles = []
    for i in range(n):
        for j in range(n - i):
            k = n - i - j
            triangles.append([
                (k, j, i),
                (k - 1, j + 1, i),
                (k - 1, j, i + 1),
            ])
            if k > 1:
                triangles.append([
                    (k - 1, j + 1, i),
                    (k - 2, j + 1, i + 1),
                    (k - 1, j, i + 1),
                ])
    return np.asarray(triangles, dtype=np.float64) / n


_FACET_CENTROID_WEIGHTS = _equal_area_subtriangles(8).mean(axis=1)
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

    return observer_direction(phase, pole, 0.0)


def observer_direction(
    phase: NDArray, pole: tuple[float, float], phase_angle: float
) -> NDArray:
    """Return unit observer directions in the initial model frame.

    The observer lies in the external xy plane at
    [cos(phase_angle), sin(phase_angle), 0], with +y at pi / 2.
    This external direction is transformed by Rz(-phase) @ Q.T, where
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
        phase_angle (float):
            Finite observer angle in radians from external +x toward
            +y. Must lie in [-pi, pi], as in Scene.phase_angle.

    Returns:
        NDArray:
            Unit observer directions with shape (N, 3), where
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
    phase_angle = float(phase_angle)
    if not np.isfinite(phase_angle) or not -np.pi <= phase_angle <= np.pi:
        raise ValueError('phase_angle must lie in [-pi, pi] radians')

    longitude, latitude = pole
    relative_angle = phase_angle - longitude
    dx = np.cos(relative_angle) * np.sin(latitude)
    dy = np.sin(relative_angle)
    dz = np.cos(relative_angle) * np.cos(latitude)
    c, s = np.cos(phase), np.sin(phase)
    return np.column_stack((
        c * dx + s * dy,
        -s * dx + c * dy,
        np.full_like(phase, dz),
    ))


@dataclass(frozen=True, eq=False)
class Raycaster:
    """Evaluate directional facet visibility and centroid-to-centroid paths.

    Each facet is sampled at the centroids of 64 equal-area subtriangles,
    formed by dividing each edge into eight equal intervals.
    A sample is visible if its ray has no mesh intersection beyond the
    near-origin cutoff. The body itself can block visibility. Rays and
    vertices share the initial model frame.

    Mutual facet visibility uses one segment between facet centroids.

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
        """Return centroids of 64 equal-area subtriangles per facet.

        All samples lie strictly inside a nondegenerate facet.

        Arguments:
            vertices (NDArray):
                Facet vertex coordinates with shape (N, 3, 3).

        Returns:
            NDArray:
                Interior coordinates with shape (N, 64, 3), preserving
                facet order, coordinate frame, and units.
        """

        vertices = np.asarray(vertices, dtype=np.float64)
        return _FACET_CENTROID_WEIGHTS @ vertices

    def _eval(self, direction: NDArray, offset: float = 1e-3) -> NDArray:
        """Estimate visible facet fractions for parallel rays.

        Rays follow r(s) = sample + s * direction. Intersections with
        this mesh, including the body itself, make a sample invisible.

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
                Visible fractions with shape (N,), in facet order. Each
                value is the number of unoccluded samples divided by 64:
                0 means fully occluded and 1 means unobscured.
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
        return 1 - hit.mean(axis=1)

    def facet_visibility(
        self, margin: float = 1e-6, *, batch_size: int = 65536
    ) -> NDArray:
        """Return mutual visibility along centroid-to-centroid segments.

        A pair is visible when the interior of its connecting segment
        has no mesh intersection. Endpoint contacts with the two facets
        are excluded by margin. Facet orientation is accounted for
        separately by incidence cosines.

        Arguments:
            margin (float):
                Fraction of each segment's length omitted at both ends.
                Must be finite and lie in (0, 0.5). Defaults to 1e-6.
            batch_size (int):
                Positive maximum number of facet pairs examined per
                batch. Keyword-only; defaults to 65536.

        Returns:
            NDArray:
                Symmetric boolean array with shape (N, N), in facet
                order. True means an unobstructed centroid-to-centroid
                segment; False means blocked. Diagonal entries and pairs
                with coincident centroids are False.
        """

        margin = float(margin)
        if not np.isfinite(margin) or not 0.0 < margin < 0.5:
            raise ValueError('margin must be finite and lie in (0, 0.5)')
        if not isinstance(batch_size, (int, np.integer)) or isinstance(
            batch_size, (bool, np.bool_)
        ):
            raise TypeError('batch_size must be an integer')
        if batch_size <= 0:
            raise ValueError('batch_size must be positive')
        batch_size = int(batch_size)

        centroids = (
            self.vertices.numpy().reshape(-1, 3, 3).astype(np.float64)
        ).mean(axis=1)
        count = centroids.shape[0]
        visibility = np.zeros((count, count), dtype=bool)

        for start in range(0, count * count, batch_size):
            pair_indices = np.arange(
                start, min(start + batch_size, count * count)
            )
            i, j = np.divmod(pair_indices, count)
            upper = i < j
            i, j = i[upper], j[upper]
            direction = centroids[j] - centroids[i]
            distinct = np.any(direction != 0.0, axis=1)
            i, j, direction = i[distinct], j[distinct], direction[distinct]
            if i.size == 0:
                continue

            rays = np.concatenate((centroids[i], direction), axis=1)
            hit = self.scene.test_occlusions(
                o3d.core.Tensor(rays.astype(np.float32)),
                tnear=margin,
                tfar=1.0 - margin,
            ).numpy()
            visibility[i, j] = ~hit
            visibility[j, i] = ~hit

        return visibility

    def evaluate(
        self,
        pole: tuple[float, float],
        n_sampling: int = 3600,
        offset: float = 1e-3,
    ) -> NDArray:
        """Estimate visibility toward the Sun for one full model rotation.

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
                Visible fractions with shape (N, n_sampling), in facet
                and phase order. Values range from 0 (fully occluded) to
                1 (unobscured). The body itself can also block visibility.
        """

        phase = np.linspace(0, 2 * np.pi, n_sampling, endpoint=False)
        direction = sun_direction(phase, pole)
        return np.array([self._eval(d, offset=offset) for d in direction]).T
