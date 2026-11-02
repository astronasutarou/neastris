#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Rigid-body inertia and rotation with angular momentum along model +z."""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad

from .base import Body

__all__ = ['TumblingBody', 'approximate_period_ratio']


def _calculate_period_ratio(inertia_tensor: NDArray) -> float:
    """Return the rotation-to-precession period ratio in the S-convention.

    Angular momentum points along model +z and the initial attitude is
    the identity. Principal-axis rotation must be handled separately.

    Arguments:
        inertia_tensor (NDArray):
            Validated inertia tensor about the center of mass, expressed
            in initial model coordinates, with shape (3, 3). Its overall
            scale does not affect the ratio.

    Returns:
        float:
            P_psi / P_phi, where P_phi = 2*pi / mean(dphi/dt), evaluated
            without time integration.
    """

    moments = np.linalg.eigvalsh(inertia_tensor)
    normalized = inertia_tensor / moments[-1]
    r1, r2 = moments[:2] / moments[-1]
    excitation = float(np.linalg.solve(normalized, [0.0, 0.0, 1.0])[2])
    separatrix = 1.0 / r2
    uncertainty = 32.0 * np.finfo(float).eps * max(excitation, separatrix)
    if abs(excitation - separatrix) <= uncertainty:
        raise ValueError(
            'the intermediate-axis separatrix has no finite period'
        )

    # Integrate the precession advance over one full Euler-psi cycle.
    if excitation < separatrix:
        offset = 0.0

        def integrand(phase: float) -> float:
            a = 1.0 / r2 + (1.0 / r1 - 1.0 / r2) * np.sin(phase) ** 2
            return a / np.sqrt((a - excitation) * (a - 1.0))

    else:
        offset = 1.0

        def integrand(phase: float) -> float:
            a = 1.0 + (1.0 / r2 - 1.0) * np.sin(phase) ** 2
            return a / np.sqrt((excitation - a) * (1.0 / r1 - a))

        # For LAM, this integral uses the long-axis Euler convention.
        # The S-convention ratio is one larger.

    integral, error = quad(
        integrand, 0.0, np.pi / 2.0, epsabs=1e-12, epsrel=1e-12
    )
    ratio = offset + 2.0 * integral / np.pi
    if not np.isfinite(ratio) or 2.0 * error / np.pi > 1e-10:
        raise ValueError('the period ratio could not be evaluated accurately')
    return float(ratio)


def _validate_period_search(
    max_denominator: int, phase_tolerance: float,
) -> tuple[int, float]:
    """Return the bounded-search settings as an integer and scalar angle."""

    if (
        isinstance(max_denominator, bool)
        or not isinstance(max_denominator, Integral)
        or max_denominator < 1
    ):
        raise ValueError('max_denominator must be a positive integer')
    tolerance = np.asarray(phase_tolerance, dtype=np.float64)
    if tolerance.ndim != 0 or not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError('phase_tolerance must be a finite positive scalar')

    return int(max_denominator), float(tolerance)


def approximate_period_ratio(
    period_ratio: float,
    max_denominator: int = 100,
    phase_tolerance: float = 1e-6,
) -> tuple[int, int]:
    """Find the shortest common-cycle approximation to a period ratio.

    Arguments:
        period_ratio (float):
            Finite, positive ratio P_psi / P_phi, where P_phi is the mean
            precession period 2*pi / mean(dphi/dt).
        max_denominator (int):
            Largest positive denominator to search. Defaults to 100.
        phase_tolerance (float):
            Finite, positive maximum closing-angle error in radians over
            the common cycle. Defaults to 1e-6.

    Returns:
        tuple[int, int]:
            Positive numerator m and denominator n, with the smallest n
            satisfying 2*pi*abs(n*period_ratio - m) <= phase_tolerance.
            The corresponding common cycle is n*P_psi, approximately
            m*P_phi.
    """

    ratio = np.asarray(period_ratio, dtype=np.float64)
    if ratio.ndim != 0 or not np.isfinite(ratio) or ratio <= 0.0:
        raise ValueError('period_ratio must be a finite positive scalar')
    max_denominator, tolerance = _validate_period_search(
        max_denominator, phase_tolerance
    )

    ratio = float(ratio)
    for denominator in range(1, max_denominator + 1):
        numerator = max(1, round(denominator * ratio))
        error = 2.0 * np.pi * abs(denominator * ratio - numerator)
        if error <= tolerance:
            return numerator, denominator
    raise ValueError(
        'no period-ratio approximation satisfies phase_tolerance '
        'within max_denominator'
    )


@dataclass(frozen=True, eq=False)
class TumblingBody(Body):
    """Immutable body with a full, body-fixed inertia tensor.

    The tensor is taken about the center of mass and expressed in the
    same initial coordinates as the facets. Initial body and model
    coordinates coincide. Angular momentum points along model +z.

    Arguments:
        facets (Sequence[Facet]):
            Initial surface geometry, as for Body.
        material (BaseMaterial):
            Surface material, as for Body.
        rotation_period (float):
            Finite, positive common period in seconds. A successful m:n
            approximation uses rotation_period = n * P_psi.
        inertia_tensor (ArrayLike):
            Physical symmetric, positive-definite matrix with shape
            (3, 3), about the center of mass. Its overall scale does
            not affect the rotational motion. Keyword-only.
        max_denominator (int):
            Maximum denominator n in a component-period ratio m:n.
            Keyword-only; defaults to 100.
        phase_tolerance (float):
            Maximum closing-angle mismatch in radians over the common
            period. Keyword-only; defaults to 1e-6.
    """

    inertia_tensor: ArrayLike = field(kw_only=True)
    max_denominator: int = field(default=100, kw_only=True)
    phase_tolerance: float = field(default=1e-6, kw_only=True)
    _period_ratio: float | None = field(init=False, repr=False)
    _period_ratio_fraction: tuple[int, int] | None = field(
        init=False, repr=False,
    )

    def __post_init__(self) -> None:
        """Initialize immutable geometry and body-fixed inertia."""

        super().__post_init__()
        tensor = np.array(self.inertia_tensor, dtype=np.float64, copy=True)
        if tensor.shape != (3, 3) or not np.all(np.isfinite(tensor)):
            raise ValueError('inertia_tensor must be a finite (3, 3) matrix')
        if not np.allclose(tensor, tensor.T, rtol=1e-12, atol=0.0):
            raise ValueError('inertia_tensor must be symmetric')
        tensor = (tensor + tensor.T) / 2.0
        moments = np.linalg.eigvalsh(tensor)
        if moments[0] <= 0.0:
            raise ValueError('inertia_tensor must be positive definite')
        if moments[2] > moments[0] + moments[1] + 1e-12 * moments[2]:
            raise ValueError('principal moments must satisfy triangle bounds')
        tensor.setflags(write=False)
        object.__setattr__(self, 'inertia_tensor', tensor)

        maximum, tolerance = _validate_period_search(
            self.max_denominator, self.phase_tolerance
        )
        object.__setattr__(self, 'max_denominator', maximum)
        object.__setattr__(self, 'phase_tolerance', tolerance)
        principal = np.linalg.norm(tensor[:2, 2]) <= (
            32.0 * np.finfo(float).eps * np.linalg.norm(tensor[:, 2])
        )
        ratio = None if principal else _calculate_period_ratio(tensor)
        fraction = None if principal else approximate_period_ratio(
            ratio, maximum, tolerance
        )
        object.__setattr__(self, '_period_ratio', ratio)
        object.__setattr__(self, '_period_ratio_fraction', fraction)

    @property
    def period_ratio(self) -> float | None:
        """Return P_psi / P_phi, or None for principal-axis rotation."""

        return self._period_ratio

    @property
    def period_ratio_fraction(self) -> tuple[int, int] | None:
        """Return the accepted (m, n), or None for principal-axis rotation."""

        return self._period_ratio_fraction

    @property
    def closure_phase_error(self) -> float:
        """Return the closing-angle mismatch in radians per common period."""

        if self._period_ratio_fraction is None:
            return 0.0
        numerator, denominator = self._period_ratio_fraction
        return 2.0 * np.pi * abs(denominator * self._period_ratio - numerator)
