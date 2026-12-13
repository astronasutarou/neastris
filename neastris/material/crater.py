#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Spherical-crater illumination, reflection, and thermal emission.

The temperature perturbation model uses u = T / T_ss, expanded as
u = 1 + d1 + d2 through second order about u = 1. Wavelengths enter
through wavelength-temperature products. The u4 method provides the
separate instantaneous radiative-equilibrium model of Lagerros (1998).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib.resources import as_file, files

import h5py
import numpy as np
from numpy.polynomial.legendre import legval2d
from numpy.typing import NDArray
from scipy.special import sph_legendre_p

from ..constants import (
    BOLTZMANN_CONSTANT,
    PLANCK_CONSTANT,
    SPEED_OF_LIGHT,
)

__all__ = [
    'SphericalCrater',
    'hemispherical_basis',
    'estimate_hemispherical_coefficients',
    'evaluate_hemispherical_expansion',
]


def _check_limits(
    value: float | NDArray,
    lower: float = -np.inf,
    upper: float = np.inf,
    lower_inclusive: bool = True,
    upper_inclusive: bool = True,
) -> bool:
    """Validate finite values within the given limits.

    Arguments:
        value (float | NDArray):
            Scalar or array whose elements must satisfy the bounds.
        lower (float):
            Lower bound, inclusive when lower_inclusive is True.
        upper (float):
            Upper bound, inclusive when upper_inclusive is True.
        lower_inclusive (bool):
            Whether equality with the lower bound is accepted.
        upper_inclusive (bool):
            Whether equality with the upper bound is accepted.

    Returns:
        bool:
            True when all elements are finite and satisfy the bounds.
    """

    lower_ok = (
        np.all(value >= lower) if lower_inclusive else np.all(value > lower)
    )
    upper_ok = (
        np.all(value <= upper) if upper_inclusive else np.all(value < upper)
    )

    if not (np.all(np.isfinite(value)) and lower_ok and upper_ok):
        left = '[' if lower_inclusive else '('
        right = ']' if upper_inclusive else ')'
        raise ValueError(
            f'{value=} must be finite and in {left}{lower}, {upper}{right}.'
        )

    return True


def _hemispherical_indices(max_degree: int) -> tuple[NDArray, NDArray]:
    """Return degree/order pairs for the real cosine hemisphere basis.

    Arguments:
        max_degree (int):
            Nonnegative maximum degree of the hemispherical harmonics.

    Returns:
        tuple[NDArray, NDArray]:
            Integer degree and order arrays, sorted by degree and then
            order, with 0 <= m <= n <= max_degree.
    """

    if not isinstance(max_degree, (int, np.integer)) or max_degree < 0:
        raise ValueError('max_degree must be a nonnegative integer.')

    n_list = []
    m_list = []
    for n in range(max_degree + 1):
        n_list.append(np.tile(n, n + 1))
        m_list.append(np.arange(n + 1))
    return np.concatenate(n_list), np.concatenate(m_list)


def _hemispherical_degree(num_terms: int) -> int:
    """Return the degree of a complete real cosine hemisphere basis.

    Arguments:
        num_terms (int):
            Positive number B of coefficients, satisfying
            B = (L + 1) * (L + 2) / 2 for a nonnegative degree L.

    Returns:
        int:
            Maximum degree L.
    """

    if not isinstance(num_terms, (int, np.integer)) or num_terms < 1:
        raise ValueError('num_terms must be a positive integer.')

    degree = 0
    while (degree + 1) * (degree + 2) // 2 <= num_terms:
        degree += 1
    if degree * (degree + 1) // 2 != num_terms:
        raise ValueError('num_terms must contain a complete degree sequence.')
    return degree - 1


def hemispherical_basis(
    n: int | NDArray, m: int | NDArray, mu: NDArray, phi: NDArray
) -> NDArray:
    """Evaluate the orthonormal real cosine hemisphere basis.

    Each mode is proportional to P_n^m(2 * mu - 1) * cos(m * phi).
    The modes are orthonormal on mu in [0, 1] and phi in [-pi, pi]
    under dOmega = dmu * dphi, and are even in phi.

    Arguments:
        n (int | NDArray):
            Nonnegative integer degrees, scalar or shape (B,).
        m (int | NDArray):
            Integer orders in [0, n], scalar or shape (B,). Must broadcast
            with n.
        mu (NDArray):
            Finite polar-angle cosines in [-1, 1], with shape (N,).
            Scalar values are also accepted.
        phi (NDArray):
            Finite azimuths in radians, with shape (N,). Scalar values
            are also accepted and must broadcast with mu.

    Returns:
        NDArray:
            Basis values with shape (N, B), retaining length-one axes
            for scalar inputs. All basis values are zero for mu < 0.
    """

    n, m = np.asarray(n), np.asarray(m)
    mu, phi = np.asarray(mu), np.asarray(phi)
    if any(arg.ndim > 1 for arg in (n, m, mu, phi)):
        raise ValueError('Indices and angles must be scalars or 1D arrays.')
    if n.dtype.kind not in 'iu' or m.dtype.kind not in 'iu':
        raise ValueError('Harmonic indices must be integers.')

    n, m = np.broadcast_arrays(np.atleast_1d(n), np.atleast_1d(m))
    mu, phi = np.broadcast_arrays(np.atleast_1d(mu), np.atleast_1d(phi))
    if np.any(n < 0) or np.any(m < 0) or np.any(m > n):
        raise ValueError(f'Invalid harmonic indices: n={n}, m={m}.')
    _check_limits(mu, -1.0, 1.0)
    _check_limits(phi)

    n, m = n[np.newaxis, ...], m[np.newaxis, ...]
    mu, phi = mu[..., np.newaxis], phi[..., np.newaxis]

    theta = np.arccos(2.0 * np.maximum(mu, 0.0) - 1.0)
    norm = np.where(m == 0, np.sqrt(2), np.sqrt(4))
    # Select the zeroth derivative from the leading derivative axis.
    legendre = sph_legendre_p(n, m, theta)[0]
    basis = norm * legendre * np.cos(m * phi)
    return np.where(mu < 0.0, 0.0, basis)


def estimate_hemispherical_coefficients(
    max_degree: int, value: NDArray, mu: NDArray, phi: NDArray
) -> NDArray:
    """Fit a normalized, azimuth-even hemisphere expansion.

    The zeroth coefficient is fixed at sqrt(pi/2), giving a hemisphere
    integral of pi. Higher coefficients are fitted by least squares in
    the real cosine basis. The fitted expansion can take negative values.

    Arguments:
        max_degree (int):
            Nonnegative maximum degree of the real cosine basis.
        value (NDArray):
            Sampled function values with shape (N, ...), normalized to
            a hemisphere integral of pi.
        mu (NDArray):
            Polar-angle cosines of N sampled directions in [0, 1].
        phi (NDArray):
            Azimuths of the same N directions in radians.

    Returns:
        NDArray:
            Least-squares coefficients with shape (..., B), where
            B = (max_degree + 1) * (max_degree + 2) / 2. The last axis is
            sorted by degree and then order, with 0 <= m <= n.
    """

    value = np.asarray(value)
    if value.ndim < 1 or value.shape[0] == 0:
        raise ValueError('value must have a nonempty sample axis.')
    n, m = _hemispherical_indices(max_degree)

    basis = hemispherical_basis(n, m, mu, phi)
    if basis.shape[0] != value.shape[0]:
        raise ValueError(
            'Values and directions must have equal sample counts.'
        )

    target = np.asarray(
        value,
        dtype=np.result_type(value.dtype, float),
    ).reshape(value.shape[0], -1)

    coeff = np.empty((n.size, target.shape[1]), dtype=target.dtype)
    coeff[0] = np.sqrt(np.pi / 2.0)
    if n.size > 1:
        coeff[1:] = np.linalg.lstsq(
            basis[:, 1:],
            target - 0.5,
            rcond=None,
        )[0]

    return coeff.T.reshape(value.shape[1:] + (n.size,))


def evaluate_hemispherical_expansion(
    coeff: NDArray, mu: float | NDArray, phi: float | NDArray
) -> NDArray:
    """Evaluate a real cosine hemisphere expansion.

    Arguments:
        coeff (NDArray):
            Coefficients with shape (..., B), sorted by degree and then
            order. B must equal (L + 1) * (L + 2) / 2 for some degree L.
        mu (float | NDArray):
            Finite polar-angle cosines in [-1, 1], scalar or shape (N,).
        phi (float | NDArray):
            Finite azimuths in radians, scalar or shape (N,). Must
            broadcast with mu.

    Returns:
        NDArray:
            Expansion values with shape (N, ...). Scalar directions
            retain a length-one sample axis. Zero for mu < 0.
    """

    coeff = np.asarray(coeff)
    if coeff.ndim < 1:
        raise ValueError('coeff must have a coefficient axis.')

    max_degree = _hemispherical_degree(coeff.shape[-1])
    n, m = _hemispherical_indices(max_degree)
    basis = hemispherical_basis(n, m, mu, phi)

    return np.tensordot(basis, coeff, axes=([-1], [-1]))


def _shadowing_pattern(
    opening_angle: float,
    solar_mu: NDArray,
    observer_mu: NDArray,
    relative_azimuth: NDArray,
) -> NDArray:
    """Return the angular prefactor for projected direct reflection.

    The prefactor is sqrt(cos(gamma)**2 + sin(gamma)**2 * h**2),
    where gamma is opening_angle and h is the illuminated, visible
    wall-area fraction for a hemispherical crater. For incidence and
    emergence zenith angles i and e, h = max(2*pi - 2*i - 2*e - beta, 0)
    / (2*pi), where beta is the angle between 2*solar_mu*s - k and
    2*observer_mu*o - k. Here s, o, and k are unit Sun, observer, and
    aperture-normal directions. The flat prefactor is one.

    Arguments:
        opening_angle (float):
            Crater opening half-angle in [0, pi/2] radians.
        solar_mu (NDArray):
            Solar incidence cosines in [0, 1].
        observer_mu (NDArray):
            Emergence cosines in [0, 1].
        relative_azimuth (NDArray):
            Signed Sun-to-observer azimuth differences in radians.
            All angular inputs must broadcast.

    Returns:
        NDArray:
            Prefactors in [0, 1], with the broadcast angular-input shape.
            Hemispherical craters give zero when their illuminated and
            visible wall regions have no common area.
    """

    solar_mu, observer_mu, relative_azimuth = np.broadcast_arrays(
        np.asarray(solar_mu, dtype=float),
        np.asarray(observer_mu, dtype=float),
        np.asarray(relative_azimuth, dtype=float),
    )
    if opening_angle == 0.0:
        return np.ones_like(observer_mu)

    solar_mu = np.clip(solar_mu, 0.0, 1.0)
    observer_mu = np.clip(observer_mu, 0.0, 1.0)
    cos_2i = 2.0 * solar_mu**2 - 1.0
    cos_2e = 2.0 * observer_mu**2 - 1.0
    sin_2i = 2.0 * solar_mu * np.sqrt(1.0 - solar_mu**2)
    sin_2e = 2.0 * observer_mu * np.sqrt(1.0 - observer_mu**2)
    cos_phi = np.cos(relative_azimuth)
    cross = np.hypot(
        sin_2e * np.sin(relative_azimuth),
        cos_2i * sin_2e * cos_phi - sin_2i * cos_2e,
    )
    dot = cos_2i * cos_2e + sin_2i * sin_2e * cos_phi
    # atan2 remains stable for nearly opposite boundary directions.
    beta = np.arctan2(cross, dot)
    overlap = np.maximum(
        2.0 * np.pi
        - 2.0 * np.arccos(solar_mu)
        - 2.0 * np.arccos(observer_mu)
        - beta,
        0.0,
    ) / (2.0 * np.pi)
    overlap = np.where(overlap <= 8.0 * np.finfo(float).eps, 0.0, overlap)

    if opening_angle == np.pi / 2.0:
        return overlap
    return np.hypot(
        np.cos(opening_angle),
        np.sin(opening_angle) * overlap,
    )


@dataclass
class SphericalCrater:
    """Mutable spherical-crater illumination, reflection, and thermal fields.

    Wall temperatures are normalized as u = T / T_ss and approximated
    by u = 1 + d1 + d2. The first- and second-order corrections d1 and d2
    are expanded about the subsolar reference temperature u = 1, assuming
    abs(d1) << 1.

    Arguments:
        solar_mu (float):
            Finite cosine of the solar zenith angle relative to the
            aperture normal, in [-1, 1].
        opening_angle (float):
            Crater opening half-angle in radians, in [0, pi]. Zero is
            flat and pi/2 is hemispherical; pi has zero aperture area.
        albedo (float):
            Intrinsic solar reflectance of the wall, in [0, 1).
        emissivity (float):
            Intrinsic thermal emissivity/absorptivity of the wall,
            in (0, 1].
        coupling_coefficient (float):
            Positive dimensionless bath-coupling coefficient
            Gamma * sqrt(omega/2) / (emissivity * SIGMA_SB * T_ss**3).
            The normalized conductive input is
            coupling_coefficient * (u_b - u), where
            u_b = subsurface_temperature_ratio.
        subsurface_temperature_ratio (float):
            Nonnegative dimensionless temperature u_b = T_b / T_ss of
            the prescribed subsurface heat bath.

    Notes:
        All arguments become mutable attributes. Wall coordinates theta
        and phi are in radians, with theta in [0, opening_angle] measured
        at the sphere center from the crater bottom. phi is measured
        from +x toward +y and lies in [-pi, pi]. The Sun's horizontal
        component points along +x.

        The wall normal is
            n = (-sin(theta)*cos(phi), -sin(theta)*sin(phi), cos(theta)).
        For 0 < opening_angle < pi, projected coordinates in units of
        the aperture radius a are
            x/a = sin(theta)*cos(phi)/sin(opening_angle),
            y/a = sin(theta)*sin(phi)/sin(opening_angle).

    References:
        Lagerros, J. S. V. (1998), A&A 332, 1123--1132, for spherical
        crater geometry and the instantaneous u4 model, Eq. (18).
    """

    solar_mu: float
    opening_angle: float
    albedo: float
    emissivity: float
    coupling_coefficient: float
    subsurface_temperature_ratio: float
    _irradiation_variance_coefficients: NDArray = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Initialize the crater and its irradiation-variance expansion."""

        self._validate_parameters()
        resource = files('neastris.material').joinpath(
            'data', 'irradiation_variance.h5'
        )
        with as_file(resource) as path:
            with h5py.File(path, 'r') as source:
                self._irradiation_variance_coefficients = source[
                    'coefficients'
                ][...]

    @property
    def shape_parameter(self) -> float:
        """Return the spherical-section view-factor parameter.

        Returns:
            float:
                S = sin(opening_angle / 2)**2, equal to the wall area
                divided by the area of the complete sphere.
        """

        return np.sin(self.opening_angle / 2.0) ** 2

    def irradiation_variance(self, solar_mu: float | NDArray) -> NDArray:
        """Return the m0 variance for this crater's opening half-angle.

        Arguments:
            solar_mu (float | NDArray):
                Solar-incidence cosine in [0, 1].

        Returns:
            NDArray:
                Dimensionless approximation to mean(m0**2) - mean(m0)**2,
                with the same shape as solar_mu. Scalar input gives a
                zero-dimensional array.
        """

        opening_angle, solar_mu = np.broadcast_arrays(
            self.opening_angle,
            np.asarray(solar_mu, dtype=np.float64),
        )
        _check_limits(opening_angle, 0.0, np.pi / 2.0)
        _check_limits(solar_mu, 0.0, 1.0)

        return np.asarray(
            legval2d(
                4 * opening_angle / np.pi - 1,
                2 * solar_mu - 1,
                self._irradiation_variance_coefficients,
            )
        )

    @property
    def crater_reflection_coupling(self):
        """Return the uniform reflected-solar heating term.

        Returns:
            float:
                Dimensionless a * S * (1 - S) * solar_mu / (1 - a * S),
                where a is albedo and S is shape_parameter. The term adds
                to the local direct-heating coefficient m0.
        """

        μ = self.solar_mu
        S = self.shape_parameter
        a = self.albedo
        return a * (1 - S) * S * μ / (1 - a * S)

    @property
    def crater_thermal_coupling(self):
        """Return the wall-averaged radiative coupling coefficient.

        Returns:
            float:
                Dimensionless beta = emissivity * S
                / (1 - (1 - emissivity) * S), multiplying the wall-area
                mean of the normalized T**4.
        """

        S = self.shape_parameter
        ε = self.emissivity
        return ε * S / (1 - (1 - ε) * S)

    def d1(self, theta: NDArray, phi: NDArray) -> NDArray:
        """Return the first-order temperature correction about u = 1.

        Arguments:
            theta (NDArray):
                Wall polar angles in [0, opening_angle], in radians.
                Scalar values are also accepted.
            phi (NDArray):
                Wall azimuths in [-pi, pi], in radians. Must broadcast
                with theta; scalar values are also accepted.

        Returns:
            NDArray:
                Dimensionless d1 = DeltaT_1 / T_ss in u = 1 + d1 + d2,
                with the broadcast shape of theta and phi.
        """

        S = self.shape_parameter
        β = self.crater_thermal_coupling
        ζ = self.coupling_coefficient
        u_b = self.subsurface_temperature_ratio
        H0 = 4 + ζ
        H1 = 4 * (1 - β) + ζ

        m0bar = (1 - S) * np.maximum(self.solar_mu, 0.0)
        q0bar = m0bar + self.crater_reflection_coupling
        d1bar = (q0bar - (1 - β) + ζ * (u_b - 1)) / H1

        return d1bar + (self.m0(theta, phi) - m0bar) / H0

    def d2(self, theta: NDArray, phi: NDArray) -> NDArray:
        """Return the second-order temperature correction about u = 1.

        Includes the wall-area mean square of d1. The opening half-angle
        must be in [0, pi/2], and solar_mu must be in [0, 1].

        Arguments:
            theta (NDArray):
                Wall polar angles in [0, opening_angle], in radians.
                Scalar values are also accepted.
            phi (NDArray):
                Wall azimuths in [-pi, pi], in radians. Must broadcast
                with theta; scalar values are also accepted.

        Returns:
            NDArray:
                Dimensionless d2 = DeltaT_2 / T_ss in u = 1 + d1 + d2,
                with the broadcast shape of theta and phi.
        """

        S = self.shape_parameter
        β = self.crater_thermal_coupling
        ζ = self.coupling_coefficient
        u_b = self.subsurface_temperature_ratio
        H0 = 4 + ζ
        H1 = 4 * (1 - β) + ζ

        m0bar = (1 - S) * np.maximum(self.solar_mu, 0.0)
        q0bar = m0bar + self.crater_reflection_coupling
        d1bar = (q0bar - (1 - β) + ζ * (u_b - 1)) / H1

        m0var = self.irradiation_variance(self.solar_mu)
        d1sqbar = d1bar**2 + m0var / H0**2
        return -6.0 / H0 * (self.d1(theta, phi) ** 2 - β * ζ / H1 * d1sqbar)

    def t1(self, theta: NDArray, phi: NDArray) -> NDArray:
        """Return u = 1 + d1 + d2 through second order about u = 1.

        Arguments:
            theta (NDArray):
                Wall polar angles in [0, opening_angle], in radians.
                Scalar values are also accepted.
            phi (NDArray):
                Wall azimuths in [-pi, pi], in radians. Must broadcast
                with theta; scalar values are also accepted.

        Returns:
            NDArray:
                Normalized temperature u = T / T_ss = 1 + d1 + d2,
                with the broadcast shape of theta and phi. Multiplication
                by T_ss gives the wall temperature in kelvin.
                The perturbative approximation can produce nonpositive
                temperatures when corrections are too large.
        """

        return 1.0 + self.d1(theta, phi) + self.d2(theta, phi)

    def _validate_parameters(self) -> None:
        """Validate the current values of the mutable crater parameters."""

        for name, params in (
            ('solar_mu', (-1.0, 1.0, True, True)),
            ('opening_angle', (0.0, np.pi, True, True)),
            ('albedo', (0.0, 1.0, True, False)),
            ('emissivity', (0.0, 1.0, False, True)),
            ('coupling_coefficient', (0.0, np.inf, False, True)),
            ('subsurface_temperature_ratio', (0.0, np.inf, True, True)),
        ):
            value = np.asarray(getattr(self, name))
            if value.ndim != 0:
                raise ValueError(f'{name} must be a scalar.')
            _check_limits(value, *params)

    def _sample(self, size: int, seed: int = 42) -> tuple[NDArray, NDArray]:
        """Sample wall positions uniformly in spherical wall area.

        Arguments:
            size (int):
                Positive number of wall positions to sample.
            seed (int):
                Random seed for reproducible positions. Defaults to 42.

        Returns:
            tuple[NDArray, NDArray]:
                Polar angles theta and azimuths phi, each with shape (size,).
                theta lies in [0, opening_angle] and phi in [-pi, pi].
        """

        rng = np.random.default_rng(seed)
        phi = np.pi * rng.uniform(-1, 1, size=size)
        theta = np.arccos(
            rng.uniform(np.cos(self.opening_angle), 1.0, size=size)
        )
        return theta, phi

    def visibility(
        self, theta: NDArray, phi: NDArray, mu0: NDArray, phi0: NDArray
    ) -> NDArray:
        """Return the emergence cosine for visible wall positions.

        Arguments:
            theta (NDArray):
                Finite polar angles from the crater bottom in [0, pi],
                in radians. Scalar values are also accepted.
            phi (NDArray):
                Finite wall azimuths in [-pi, pi], in radians.
            mu0 (NDArray):
                Finite cosine of the observer's zenith angle relative to
                the aperture normal, in [-1, 1].
            phi0 (NDArray):
                Finite observer azimuths in [-pi, pi], in radians, from
                +x toward +y. All four inputs must broadcast.

        Returns:
            NDArray:
                Nonnegative emergence cosines with the broadcast shape of
                all four inputs. Zero for positions blocked by the rim,
                facing away from the observer, or outside the crater.
        """

        self._validate_parameters()
        theta, phi = np.asarray(theta), np.asarray(phi)
        mu0, phi0 = np.asarray(mu0), np.asarray(phi0)

        _check_limits(theta, 0.0, np.pi, True, True)
        _check_limits(phi, -np.pi, np.pi, True, True)
        _check_limits(mu0, -1.0, 1.0, True, True)
        _check_limits(phi0, -np.pi, np.pi, True, True)

        theta, phi, mu0, phi0 = np.broadcast_arrays(theta, phi, mu0, phi0)

        m_tilde_obs = mu0 * np.cos(theta) - np.sqrt(1.0 - mu0**2) * np.sin(
            theta
        ) * np.cos(phi - phi0)

        S = self.shape_parameter
        height = np.maximum(0.0, np.cos(theta) + 2.0 * S - 1)

        mask = (
            (m_tilde_obs > 0.0)
            & (2.0 * mu0 * m_tilde_obs > height)
            & (theta <= self.opening_angle)
        )
        return np.where(mask, m_tilde_obs, 0.0)

    def m0(self, theta: NDArray, phi: NDArray) -> NDArray:
        """Return the direct solar-heating coefficient on the crater wall.

        Arguments:
            theta (NDArray):
                Finite polar angles from the crater bottom in [0, pi],
                in radians. Scalar values are also accepted.
            phi (NDArray):
                Finite wall azimuths in [-pi, pi], in radians. Must
                broadcast with theta; scalar values are also accepted.

        Returns:
            NDArray:
                Nonnegative solar-incidence cosines with the broadcast
                shape of theta and phi. Zero for blocked or unilluminated
                positions, and for positions outside the crater.
        """

        return self.visibility(theta, phi, self.solar_mu, 0.0)

    def u4(self, theta: NDArray, phi: NDArray) -> NDArray:
        """Return the instantaneous radiative-equilibrium field (T / T_ss)**4.

        This separate equilibrium model neglects conduction and stored heat.
        T_ss**4 = (1 - albedo) * F_sun / (emissivity * SIGMA_SB).
        The field includes scattered sunlight and wall self-heating, and
        vanishes for solar_mu <= 0.

        Arguments:
            theta (NDArray):
                Finite polar angles from the crater bottom in [0, pi],
                in radians. Scalar values are also accepted.
            phi (NDArray):
                Finite wall azimuths in [-pi, pi], in radians. Must
                broadcast with theta; scalar values are also accepted.

        Returns:
            NDArray:
                Dimensionless equilibrium fields with the broadcast shape
                of theta and phi. Zero outside the crater.

        References:
            Lagerros, J. S. V. (1998), A&A 332, 1123--1132, Eq. (18).
        """

        direct = self.m0(theta, phi)
        S = self.shape_parameter
        background = (
            S
            * max(self.solar_mu, 0.0)
            * ((1.0 - S) * self.albedo + self.emissivity)
            / (1.0 - S * self.albedo)
        )
        return np.where(
            theta <= self.opening_angle, np.asarray(direct + background), 0.0
        )

    def bb(
        self,
        theta: NDArray,
        phi: NDArray,
        wavelength_temperature: float | NDArray,
    ) -> NDArray:
        """Return the dimensionless Planck factor at the wall temperature.

        The factor is 1 / (exp(X / u) - 1), where
        X = h * c / (k_B * wavelength_temperature) and
        u = t1(theta, phi) = 1 + d1 + d2 is the normalized wall
        temperature T / T_ss.
        The spectral radiance per meter of wavelength is this factor times
        2 * h * c**2 / wavelength**5, using the physical wavelength in meters.

        Arguments:
            theta (NDArray):
                Wall polar angles in [0, opening_angle], in radians.
                Scalar values are also accepted.
            phi (NDArray):
                Wall azimuths in [-pi, pi], in radians. Must broadcast
                with theta; scalar values are also accepted.
            wavelength_temperature (float | NDArray):
                Finite, positive wavelength-temperature products
                wavelength * T_ss in m K. Must broadcast with the wall
                coordinates.

        Returns:
            NDArray:
                Dimensionless Planck factors with the broadcast shape of
                theta, phi, and wavelength_temperature. Zero at nonpositive
                wall temperatures.
        """

        wavelength_temperature = np.asarray(
            wavelength_temperature,
            dtype=np.float64,
        )
        _check_limits(wavelength_temperature, lower=0, lower_inclusive=False)

        u, wavelength_temperature = np.broadcast_arrays(
            self.t1(theta, phi),
            wavelength_temperature,
        )
        radiance = np.zeros(u.shape, dtype=np.float64)
        active = u > 0.0

        with np.errstate(over='ignore', under='ignore'):
            exponent = (
                PLANCK_CONSTANT
                * SPEED_OF_LIGHT
                / BOLTZMANN_CONSTANT
                / wavelength_temperature[active]
                / u[active]
            )
            # expm1 avoids cancellation for small X/u.
            radiance[active] = np.exp(-exponent) / (-np.expm1(-exponent))
        return radiance

    def intensity(
        self,
        observer_mu: float | NDArray,
        relative_azimuth: float | NDArray,
        wavelength_temperature: float | NDArray,
        n_sample: int = 1000,
        seed: int = 42,
    ) -> NDArray:
        """Return the wall-area mean of the scaled thermal intensity.

        The result averages bb * visibility over spherical wall area, using
        local temperatures from t1. The Planck spectral prefactor, emissivity,
        and physical wall area are external multiplicative factors.

        Arguments:
            observer_mu (float | NDArray):
                Finite cosines of the observer's zenith angle relative to
                the aperture normal, in [-1, 1].
            relative_azimuth (float | NDArray):
                Finite observer azimuths relative to the solar direction,
                from +x toward +y, in [-pi, pi] radians. Direction arrays
                are flattened and paired with observer_mu; their lengths
                must match unless one contains a single value.
            wavelength_temperature (float | NDArray):
                Finite, positive wavelength-temperature products
                wavelength * T_ss in m K. Scalar input represents one
                wavelength-temperature product.
            n_sample (int):
                Positive number of wall samples used for the area average.
                Defaults to 1000.
            seed (int):
                Random seed for reproducible wall sampling. Defaults to 42.

        Returns:
            NDArray:
                Dimensionless wall-area averages with shape (M, L), for M
                paired observer directions and L wavelengths. Scalar
                inputs retain length-one axes.
        """

        observer_mu = np.asarray(observer_mu).reshape([-1, 1, 1])
        relative_azimuth = np.asarray(relative_azimuth).reshape([-1, 1, 1])
        wavelength_temperature = np.asarray(wavelength_temperature).reshape(
            [1, 1, -1],
        )

        theta, phi = self._sample(n_sample, seed=seed)
        theta = theta.reshape([1, -1, 1])
        phi = phi.reshape([1, -1, 1])

        bb = self.bb(theta, phi, wavelength_temperature)
        vis = self.visibility(theta, phi, observer_mu, relative_azimuth)

        return np.mean(bb * vis, axis=1)

    def shadowing(
        self,
        observer_mu: float | NDArray,
        relative_azimuth: float | NDArray,
        n_sample: int = 1000,
        seed: int = 42,
    ) -> NDArray:
        """Return reflection relative to a flat Lambert facet.

        The reference facet has the same area as the crater aperture and
        the same albedo. Lambert reflection and multiple scattering give
        the ratio <(m0 + C) * v_obs>_wall
        / ((1 - S) * solar_mu * observer_mu), where
        C = crater_reflection_coupling, S = shape_parameter, and
        v_obs = visibility. The crater must have opening_angle < pi.
        At albedo = 0, the ratio is defined by its continuous limit after
        cancelling the common albedo factor.

        Arguments:
            observer_mu (float | NDArray):
                Finite cosines of the observer's zenith angle relative to
                the aperture normal, in [-1, 1].
            relative_azimuth (float | NDArray):
                Finite observer azimuths relative to the solar direction,
                from +x toward +y, in [-pi, pi] radians. Direction arrays
                are flattened and paired with observer_mu; their lengths
                must match unless one contains a single value.
            n_sample (int):
                Positive number of wall samples used for the area average.
                Defaults to 1000.
            seed (int):
                Random seed for reproducible wall sampling. Defaults to 42.

        Returns:
            NDArray:
                Dimensionless ratios with shape (M,) for M paired observer
                directions. Scalar inputs retain a length-one axis.
                Zero when solar_mu <= 0 or observer_mu <= 0. A flat crater
                gives one for illuminated, visible directions. Ratios can
                exceed one.

        References:
            Lagerros, J. S. V. (1998), A&A 332, 1123--1132, Eqs. (10), (14).
        """

        self._validate_parameters()
        observer_mu, relative_azimuth = np.broadcast_arrays(
            np.asarray(observer_mu, dtype=np.float64).reshape(-1),
            np.asarray(relative_azimuth, dtype=np.float64).reshape(-1),
        )
        _check_limits(observer_mu, -1.0, 1.0)
        _check_limits(relative_azimuth, -np.pi, np.pi)
        if not isinstance(n_sample, (int, np.integer)) or n_sample <= 0:
            raise ValueError('n_sample must be a positive integer.')
        if self.opening_angle == np.pi:
            raise ValueError('shadowing requires a nonzero crater aperture.')

        result = np.zeros(observer_mu.shape)
        active = (self.solar_mu > 0.0) & (observer_mu > 0.0)
        if not np.any(active):
            return result
        if self.opening_angle == 0.0:
            result[active] = 1.0
            return result

        theta, phi = self._sample(n_sample, seed=seed)
        reflected = self.m0(theta, phi) + self.crater_reflection_coupling
        visible = self.visibility(
            theta,
            phi,
            observer_mu[active, np.newaxis],
            relative_azimuth[active, np.newaxis],
        )
        mean_intensity = np.mean(reflected * visible, axis=1)
        # The aperture/wall area ratio is 1 - S.
        aperture_fraction = np.cos(self.opening_angle / 2.0) ** 2
        result[active] = (
            mean_intensity
            / self.solar_mu
            / observer_mu[active]
            / aperture_fraction
        )
        return result
