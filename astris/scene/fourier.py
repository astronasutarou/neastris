#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fourier coefficients for clipped solar-incidence cosines."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def _cosmu_fourier_coefficients(
    m: int,
    A_x: NDArray,
    dn_x: NDArray,
) -> NDArray:
    """Return cosine coefficients of ``max(A_x * cos(x) + dn_x, 0)``.

    The coefficients use the convention
    ``f(x) = a_0 / 2 + sum(a_k * cos(k * x), k >= 1)``.
    All sine coefficients vanish because f is even.

    Arguments:
        m (int):
            Maximum harmonic order. Must be nonnegative; zero returns
            only the zeroth coefficient.
        A_x (NDArray):
            Dimensionless cosine amplitudes with shape (N,).
            All values must be finite and nonnegative.
        dn_x (NDArray):
            Dimensionless cosine offsets with shape (N,).
            All values must be finite; the shape must match A_x.

    Returns:
        NDArray:
            Coefficients with shape (N, m + 1), preserving input order.
            Columns contain a_0 through a_m, including odd harmonics.
            The constant term in the expansion is a_0 / 2.
    """
    if not isinstance(m, (int, np.integer)) or isinstance(m, (bool, np.bool_)):
        raise TypeError('m must be an integer')
    if m < 0:
        raise ValueError('m must be nonnegative')
    m = int(m)

    amplitude = np.asarray(A_x, dtype=np.float64)
    offset = np.asarray(dn_x, dtype=np.float64)
    if amplitude.ndim != 1 or offset.shape != amplitude.shape:
        raise ValueError('A_x and dn_x must have the same shape (N,)')
    if not np.all(np.isfinite(amplitude)) or np.any(amplitude < 0):
        raise ValueError('A_x must contain finite, nonnegative amplitudes')
    if not np.all(np.isfinite(offset)):
        raise ValueError('dn_x must contain only finite values')

    coefficients = np.zeros((amplitude.size, m + 1), dtype=np.float64)
    always_positive = offset >= amplitude
    coefficients[always_positive, 0] = 2.0 * offset[always_positive]
    if m >= 1:
        coefficients[always_positive, 1] = amplitude[always_positive]

    partial = np.abs(offset) < amplitude
    if not np.any(partial):
        return coefficients

    amplitude = amplitude[partial, np.newaxis]
    offset = offset[partial, np.newaxis]
    h = np.arccos(-offset / amplitude)
    order = np.arange(m + 1, dtype=np.float64)[np.newaxis, :]
    angle = h / np.pi
    # sinc integrates the cosine products without singular orders 0 and 1.
    coefficients[partial] = (
        2.0
        * angle
        * (
            offset * np.sinc(order * angle)
            + amplitude
            / 2.0
            * (np.sinc((order - 1.0) * angle) + np.sinc((order + 1.0) * angle))
        )
    )
    return coefficients
