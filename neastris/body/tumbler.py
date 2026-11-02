#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Rigid-body inertia and rotation with angular momentum along model +z."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad
from scipy.special import ellipj, ellipk, ellipkinc

from .base import Body

__all__ = ['TumblingBody', 'approximate_period_ratio']


def _validate_inertia_tensor(inertia_tensor: ArrayLike) -> NDArray:
    """Return a copied, read-only physical inertia tensor.

    Arguments:
        inertia_tensor (ArrayLike):
            Symmetric, positive-definite central inertia with shape (3, 3).

    Returns:
        NDArray:
            Finite tensor whose principal moments satisfy triangle bounds.
    """

    tensor = np.array(inertia_tensor, dtype=np.float64, copy=True)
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
    return tensor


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


def _z_rotation(angle: float) -> NDArray:
    """Return the active rotation about reference +z."""

    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([
        [cosine, -sine, 0.0],
        [sine, cosine, 0.0],
        [0.0, 0.0, 1.0],
    ])


def _momentum_frame(momentum: NDArray) -> NDArray:
    """Return an orthogonal matrix mapping unit momentum onto +z."""

    p = momentum / np.linalg.norm(momentum)
    transverse = np.hypot(p[0], p[1])
    sine, cosine = p[0] / transverse, p[1] / transverse
    return np.array([
        [cosine, -sine, 0.0],
        [p[2] * sine, p[2] * cosine, -transverse],
        [p[0], p[1], p[2]],
    ])


def _compile_rotation(
    inertia_tensor: NDArray,
) -> tuple[Callable[[float], NDArray], float]:
    """Return a torque-free attitude evaluator and component period.

    Arguments:
        inertia_tensor (NDArray):
            Valid, positive-definite central inertia tensor with shape
            (3, 3), expressed in initial material coordinates. Reference
            angular momentum points along +z, and R(0) is the identity.

    Returns:
        tuple[Callable, float]:
            Rotation evaluator mapping initial material vectors into
            reference coordinates and the dimensionless component period
            P_psi. Its time argument is tau = (L / I_3) * t. For principal
            axis rotation, the returned period is the attitude period.
    """

    moments, axes = np.linalg.eigh(inertia_tensor)
    scale = moments[-1]
    moments = moments / scale
    tensor = np.asarray(inertia_tensor) / scale
    z_axis = np.array([0.0, 0.0, 1.0])
    if np.linalg.norm(tensor[:2, 2]) <= (
        32.0 * np.finfo(float).eps * np.linalg.norm(tensor[:, 2])
    ):
        inverse_moment = 1.0 / tensor[2, 2]

        def principal_rotation(time: float) -> NDArray:
            """Return the principal-axis attitude at dimensionless time."""

            return _z_rotation(inverse_moment * time)

        return principal_rotation, 2.0 * np.pi / inverse_moment

    if np.linalg.det(axes) < 0.0:
        axes[:, 0] *= -1.0
    initial_momentum = axes.T @ z_axis
    initial_omega = initial_momentum / moments
    q = np.dot(initial_momentum, initial_omega)
    r1, r2, _ = moments
    if q <= 1.0 or q >= 1.0 / r1:
        raise ValueError(
            'inertia_tensor is too close to principal-axis rotation'
        )
    a1 = np.sqrt((q - 1.0) / (r1 * (1.0 - r1)))
    a3 = np.sqrt((1.0 - r1 * q) / (1.0 - r1))

    sam = q < 1.0 / r2
    if sam:
        frequency = np.copysign(
            np.sqrt((1.0 - r2) * (1.0 - r1 * q) / (r1 * r2)),
            initial_omega[2],
        )
        a2 = np.sqrt((q - 1.0) / (r2 * (1.0 - r2)))
        a3 = np.copysign(a3, initial_omega[2])
        parameter = (r2 - r1) * (q - 1.0) / (
            (1.0 - r2) * (1.0 - r1 * q)
        )
        characteristic = -(r2 - r1) / (r1 * (1.0 - r2))
        amplitude = np.arctan2(
            initial_omega[1] / a2, initial_omega[0] / a1
        )
    else:
        frequency = np.copysign(
            np.sqrt((r2 - r1) * (q - 1.0) / (r1 * r2)),
            initial_omega[0],
        )
        a1 = np.copysign(a1, initial_omega[0])
        a2 = np.sqrt((1.0 - r1 * q) / (r2 * (r2 - r1)))
        parameter = (1.0 - r2) * (1.0 - r1 * q) / (
            (r2 - r1) * (q - 1.0)
        )
        characteristic = -(1.0 - r1 * q) / (r1 * (q - 1.0))
        amplitude = np.arctan2(
            initial_omega[1] / a2, initial_omega[2] / a3
        )
    if not 0.0 <= parameter < 1.0 or frequency == 0.0:
        raise ValueError('inertia_tensor is at or too close to the separatrix')

    quarter = float(ellipk(parameter))
    half_period = 2.0 * quarter
    initial_argument = float(ellipkinc(amplitude, parameter))
    momentum_amplitudes = moments * np.array([a1, a2, a3])

    def jacobi(argument: float) -> tuple[float, float, float]:
        """Evaluate real Jacobi functions within a single half-period."""

        half_cycles, reduced = divmod(argument + quarter, half_period)
        sn, cn, dn, _ = ellipj(reduced - quarter, parameter)
        sign = 1.0 if int(half_cycles) % 2 == 0 else -1.0
        return sign * sn, sign * cn, dn

    def momentum(argument: float) -> NDArray:
        """Return principal-frame angular momentum divided by L."""

        sn, cn, dn = jacobi(argument)
        factors = (cn, sn, dn) if sam else (dn, sn, cn)
        return momentum_amplitudes * factors

    def precession_rate(argument: float) -> float:
        """Return d(phi)/d(tau) in the S-convention."""

        sn = ellipj(argument, parameter)[0]
        return 1.0 + (1.0 - r1) / (
            r1 * (1.0 - characteristic * sn * sn)
        )

    def phase_integral(argument: float) -> float:
        """Integrate precession rate over a reduced Jacobi interval."""

        return quad(
            precession_rate, 0.0, argument, epsabs=1e-11, epsrel=1e-11
        )[0]

    cycle_integral = 2.0 * phase_integral(quarter)

    def phase_parts(argument: float) -> tuple[float, float]:
        """Split the precession integral into whole cycles and remainder."""

        cycles, remainder = divmod(argument, half_period)
        if remainder <= quarter:
            partial = phase_integral(remainder)
        else:
            partial = cycle_integral - phase_integral(
                half_period - remainder
            )
        return cycles, partial

    initial_cycles, initial_partial = phase_parts(initial_argument)
    left = axes @ _momentum_frame(initial_momentum).T

    def rotation(time: float) -> NDArray:
        """Return the material-to-reference attitude at dimensionless time."""

        if time == 0.0:
            return np.eye(3)
        argument = initial_argument + frequency * time
        cycles, partial = phase_parts(argument)
        angle = (
            (cycles - initial_cycles) * cycle_integral
            + partial - initial_partial
        ) / frequency
        frame = _momentum_frame(momentum(argument))
        return left @ _z_rotation(angle) @ frame @ axes.T

    return rotation, 4.0 * quarter / abs(frequency)


@dataclass(frozen=True, eq=False)
class TumblingBody(Body):
    """Immutable torque-free rotator with angular momentum along model +z.

    The tensor is taken about the center of mass and expressed in the
    same initial coordinates as the facets. Initial body and model
    coordinates coincide, so R(0) is the identity. Principal-axis cases
    rotate uniformly about +z. Other cases use free rigid-body motion;
    component periods must admit an m:n approximation within the specified
    closing-angle tolerance. The trajectory retains this small mismatch
    rather than resetting the attitude at each common period.

    Scene heating calculations require a separate extension for tumbling.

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
    _attitude_function: Callable[[float], NDArray] = field(
        init=False, repr=False,
    )
    _dimensionless_period: float = field(init=False, repr=False)
    _period_ratio: float | None = field(init=False, repr=False)
    _period_ratio_fraction: tuple[int, int] | None = field(
        init=False, repr=False,
    )

    def __post_init__(self) -> None:
        """Initialize immutable geometry and body-fixed inertia."""

        super().__post_init__()
        tensor = _validate_inertia_tensor(self.inertia_tensor)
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

        attitude, component_period = _compile_rotation(tensor)
        denominator = 1 if fraction is None else fraction[1]
        object.__setattr__(self, '_attitude_function', attitude)
        object.__setattr__(
            self, '_dimensionless_period', denominator * component_period
        )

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


    def _rotation_matrix(self, t: float) -> NDArray:
        """Return the material-to-model attitude with angular momentum +z.

        Arguments:
            t (float):
                Finite scalar time in seconds from the initial geometry.
                Negative times follow the same trajectory backwards.

        Returns:
            NDArray:
                Proper rotation matrix with shape (3, 3), acting on
                column vectors. At t = 0 the matrix is the identity.
                The common-cycle duration is rotation_period, with
                closing-angle error bounded by phase_tolerance.
        """

        time = np.asarray(t, dtype=np.float64)
        if time.ndim != 0 or not np.isfinite(time):
            raise ValueError('t must be a finite scalar time in seconds')
        scaled_time = (
            float(time) * self._dimensionless_period / self.rotation_period
        )
        return self._attitude_function(scaled_time)
