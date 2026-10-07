#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Facet sampling and ray-based mesh visibility."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import open3d as o3d
from numpy.typing import NDArray

from ..coordinate import sun_direction as _sun_direction

__all__ = ['Raycaster']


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
        n_sampling: int = 360,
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
                Defaults to 360.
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
        direction = _sun_direction(phase, pole)
        return np.array([self._eval(d, offset=offset) for d in direction]).T
