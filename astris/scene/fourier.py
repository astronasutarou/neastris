#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Analytic and sampled Fourier parameters for facet illumination."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def _mu_fourier_coefficients(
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
    order = np.arange(m + 1, dtype=np.float64)[np.newaxis, ...]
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


def _sampled_fourier_parameters(
    m: int, samples: NDArray
) -> tuple[NDArray, NDArray]:
    """Return cosine amplitudes and phases of a sampled periodic series.

    The series is a_0 / 2 + sum(a_k * cos(k * spin_phase - delta_k)).
    Samples cover one rotation at spin_phase = 2*pi*j/P for j=0,...,P-1,
    excluding the repeated endpoint.

    Arguments:
        m (int):
            Nonnegative maximum harmonic order.
        samples (NDArray):
            Finite dimensionless real samples with shape (N, P), in
            facet and phase order. P must be at least 2*m + 1.

    Returns:
        tuple[NDArray, NDArray]:
            Dimensionless coefficients and phases in radians, each
            with shape (N, m + 1). The zeroth coefficient is twice the
            mean; higher-order amplitudes are nonnegative. Phases lie
            in [-pi, pi], independently for each order. Order zero
            and zero-amplitude terms have phase zero.
    """

    if not isinstance(m, (int, np.integer)) or isinstance(m, (bool, np.bool_)):
        raise TypeError('m must be an integer')
    if m < 0:
        raise ValueError('m must be nonnegative')
    m = int(m)
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 2 or not np.all(np.isfinite(samples)):
        raise ValueError('samples must be a finite array with shape (N, P)')
    if samples.shape[1] < 2 * m + 1:
        raise ValueError('at least 2*m + 1 samples are required')

    spectrum = np.fft.rfft(samples, axis=1, norm='forward')[:, : m + 1]
    amplitude = 2.0 * np.abs(spectrum)
    # cos(k*phase - delta) has complex coefficient a_k * exp(-i*delta) / 2.
    phase = np.where(amplitude == 0.0, 0.0, -np.angle(spectrum))
    amplitude[:, 0] = 2.0 * spectrum[:, 0].real
    phase[:, 0] = 0.0
    return amplitude, phase


def _visibility_fourier_parameters(
    m: int, visibility: NDArray, mu: NDArray
) -> tuple[NDArray, NDArray]:
    """Return amplitudes and phases of incidence-weighted visibility.

    The sampled projection factor is visibility * max(mu, 0). Its series
    is a_0 / 2 + sum(a_k * cos(k * spin_phase - delta_k), k=1,...,m).
    Samples cover one rotation at spin_phase = 2*pi*j/P for j=0,...,P-1,
    excluding the repeated endpoint. The zeroth coefficient is twice
    the mean projection factor.

    Arguments:
        m (int):
            Nonnegative maximum harmonic order.
        visibility (NDArray):
            Finite visible fractions in [0, 1] with shape (N, P), as
            returned by Raycaster. P must be at least 2*m + 1.
        mu (NDArray):
            Finite signed incidence cosines with shape (N, P), at the
            same spin phases and in the same facet order as visibility.
            Negative cosines contribute zero.

    Returns:
        tuple[NDArray, NDArray]:
            Nonnegative dimensionless amplitudes and phases in radians,
            each with shape (N, m + 1). Columns are orders 0 through m.
            Phases lie in [-pi, pi] and are independent for each order.
            Order zero and zero-amplitude terms have phase zero.
    """

    visibility = np.asarray(visibility, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    if visibility.ndim != 2 or mu.shape != visibility.shape:
        raise ValueError('visibility and mu must have the same shape (N, P)')
    if not np.all(np.isfinite(visibility)) or np.any(
        (visibility < 0.0) | (visibility > 1.0)
    ):
        raise ValueError('visibility must contain finite fractions in [0, 1]')
    if not np.all(np.isfinite(mu)):
        raise ValueError('mu must contain only finite cosines')
    projection = visibility * np.maximum(mu, 0.0)
    return _sampled_fourier_parameters(m, projection)


def _evaluate_fourier_series(
    coefficients: NDArray, phase: NDArray, spin_phase: NDArray
) -> NDArray:
    """Evaluate a_0/2 + sum(a_k*cos(k*spin_phase - phase_k)).

    Arguments:
        coefficients (NDArray):
            Fourier coefficients with shape (N, m + 1), in facet and
            harmonic order. The zeroth coefficient is twice the mean.
        phase (NDArray):
            Harmonic phases in radians with shape (N, m + 1).
            The zeroth phase is ignored.
        spin_phase (NDArray):
            Sampling phases in radians with shape (T,).

    Returns:
        NDArray:
            Series values with shape (N, T), in facet and phase order,
            in the same units as the coefficients.
    """

    spin_phase = spin_phase[np.newaxis, ...]
    values = np.broadcast_to(
        coefficients[..., 0, np.newaxis] / 2,
        (coefficients.shape[0], spin_phase.size),
    ).copy()
    for order in range(1, coefficients.shape[1]):
        values += coefficients[..., order, np.newaxis] * np.cos(
            order * spin_phase - phase[..., order, np.newaxis]
        )
    return values
