#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Tensor-product Legendre fits of crater parameter grids."""

from collections.abc import Sequence

import numpy as np
from numpy.polynomial.legendre import legvander
from numpy.typing import NDArray


def _legendre_coordinate(values: NDArray, domain: Sequence[float]) -> NDArray:
    """Map a parameter's domain endpoints to [-1, 1].

    Arguments:
        values (NDArray):
            Parameter values, including scalar values.
        domain (Sequence[float]):
            Lower and upper coordinate endpoints.

    Returns:
        NDArray:
            Normalized coordinates with the input shape.
    """

    lower, upper = np.min(domain), np.max(domain)
    return 2.0 * (np.asarray(values) - lower) / (upper - lower) - 1.0


def _fit_legendre_grid(
    values: NDArray,
    axes: Sequence[NDArray],
    degree: int,
) -> NDArray:
    """Fit each trailing value to a tensor-product Legendre series.

    Arguments:
        values (NDArray):
            Sampled values whose leading axes match the parameter grids.
            Trailing axes identify independent quantities to fit.
        axes (Sequence[NDArray]):
            Finite, strictly monotonic coordinate grids. Their endpoints
            define the coordinate maps to [-1, 1]. Each grid must contain
            at least two points and more points than degree.
        degree (int):
            Nonnegative maximum Legendre degree along every parameter axis.

    Returns:
        NDArray:
            Least-squares coefficients with degree + 1 entries along each
            parameter axis and unchanged trailing value axes.
    """

    if (
        not isinstance(degree, (int, np.integer))
        or isinstance(degree, (bool, np.bool_))
        or degree < 0
    ):
        raise ValueError('Legendre degree must be a nonnegative integer.')
    coefficients = np.asarray(values, dtype=np.float64)
    if not axes or len(axes) > coefficients.ndim:
        raise ValueError('Parameter axes must match leading value axes.')
    for axis, coordinates in enumerate(axes):
        coordinates = np.asarray(coordinates, dtype=np.float64)
        if (
            coordinates.ndim != 1
            or coordinates.size < 2
            or not np.all(np.isfinite(coordinates))
            or not (
                np.all(np.diff(coordinates) > 0.0)
                or np.all(np.diff(coordinates) < 0.0)
            )
        ):
            raise ValueError('Parameter grids must be finite and monotonic.')
        if coordinates.size <= degree:
            raise ValueError('Legendre degree must be below each grid size.')
        if coefficients.shape[axis] != coordinates.size:
            raise ValueError('Parameter axes must match leading value axes.')
        basis = legvander(
            _legendre_coordinate(coordinates, coordinates), degree,
        )
        moved = np.moveaxis(coefficients, axis, 0)
        fitted = np.linalg.lstsq(
            basis, moved.reshape(coordinates.size, -1), rcond=None,
        )[0]
        coefficients = np.moveaxis(
            fitted.reshape((degree + 1,) + moved.shape[1:]), 0, axis,
        )
    return coefficients
