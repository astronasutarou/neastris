#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Spherical-crater illumination, temperature perturbations, and emission.

The temperature perturbation model expands about a prescribed subsurface
temperature. The u4 method provides the separate instantaneous radiative
equilibrium model of Lagerros (1998).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.special import sph_legendre_p

from ..constants import (
    BOLTZMANN_CONSTANT,
    PLANCK_CONSTANT,
    SIGMA_SB,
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


@dataclass
class SphericalCrater:
    """Mutable spherical-crater illumination and thermal fields.

    Temperature corrections are expanded about subsurface_temperature
    and are intended to be small relative to that reference temperature.
    The thermal-coupling coefficient uses the gray-wall approximation
    albedo = 1 - emissivity.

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
        thermal_inertia (float):
            Positive wall thermal inertia in J/(m²·K·s^0.5).
        rotation_period (float):
            Positive rotation period in seconds, setting the angular
            forcing frequency to 2 * pi / rotation_period.
        subsolar_temperature (float):
            Positive subsolar reference temperature T_SS in kelvin,
            used to normalize heating and temperature corrections.
        subsurface_temperature (float):
            Positive subsurface temperature in kelvin, about which the
            surface-temperature expansion is evaluated.
        scale_parameter (float):
            Positive dimensionless multiplier of emissivity in the
            conduction parameter. Keyword-only; defaults to 1.0.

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
    thermal_inertia: float
    rotation_period: float
    subsolar_temperature: float
    subsurface_temperature: float
    scale_parameter: float = field(default=1.0, kw_only=True)

    def __post_init__(self) -> None:
        """Validate the crater's illumination and material parameters."""

        self._validate_parameters()

    @property
    def u_ss(self) -> float:
        """Return the normalized subsurface temperature.

        Returns:
            float:
                subsurface_temperature / subsolar_temperature.
        """

        return self.subsurface_temperature / self.subsolar_temperature

    @property
    def shape_parameter(self) -> float:
        """Return the spherical-section view-factor parameter.

        Returns:
            float:
                S = sin(opening_angle / 2)**2, equal to the wall area
                divided by the area of the complete sphere.
        """

        return np.sin(self.opening_angle / 2.0) ** 2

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

        The formula corresponds to albedo = 1 - emissivity for a gray wall.

        Returns:
            float:
                Dimensionless beta = emissivity * S / (1 - albedo * S),
                multiplying the wall-area mean of the normalized T**4.
        """

        S = self.shape_parameter
        ε = self.emissivity
        a = self.albedo
        return ε * S / (1 - a * S)

    @property
    def conduction_parameter(self):
        """Return the dimensionless linear heat-exchange parameter.

        The parameter is thermal_inertia * sqrt(omega / 2) divided by
        scale_parameter * emissivity * SIGMA_SB * subsolar_temperature**3,
        where omega = 2 * pi / rotation_period.

        Returns:
            float:
                Dimensionless coefficient of the normalized temperature
                difference from the subsurface reference.
        """

        Γ = self.thermal_inertia
        ω = 2 * np.pi / self.rotation_period
        ε = self.emissivity * self.scale_parameter
        σ = SIGMA_SB
        T0 = self.subsolar_temperature
        return Γ * np.sqrt(ω / 2.0) / (ε * σ * T0**3)

    def d1(self, theta: NDArray, phi: NDArray) -> NDArray:
        """Return the first-order normalized temperature correction.

        Arguments:
            theta (NDArray):
                Wall polar angles in [0, opening_angle], in radians.
                Scalar values are also accepted.
            phi (NDArray):
                Wall azimuths in [-pi, pi], in radians. Must broadcast
                with theta; scalar values are also accepted.

        Returns:
            NDArray:
                Dimensionless first-order correction DeltaT_1 / T_SS,
                with the broadcast shape of theta and phi.
        """

        S = self.shape_parameter
        β = self.crater_thermal_coupling
        ζ = self.conduction_parameter
        H0 = 4 * self.u_ss**3 + ζ
        H1 = 4 * (1 - β) * self.u_ss**3 + ζ

        m0bar = (1 - S) * np.maximum(self.solar_mu, 0.0)
        q0bar = m0bar + self.crater_reflection_coupling
        d1bar = (q0bar - (1 - β) * self.u_ss**3) / H1

        return d1bar + (self.m0(theta, phi) - m0bar) / H0

    def d2(self, theta: NDArray, phi: NDArray) -> NDArray:
        """Return the approximate second-order temperature correction.

        The uniform coupling correction neglects the wall-area variance of
        direct solar heating.

        Arguments:
            theta (NDArray):
                Wall polar angles in [0, opening_angle], in radians.
                Scalar values are also accepted.
            phi (NDArray):
                Wall azimuths in [-pi, pi], in radians. Must broadcast
                with theta; scalar values are also accepted.

        Returns:
            NDArray:
                Dimensionless second-order correction DeltaT_2 / T_SS,
                with the broadcast shape of theta and phi.
        """

        S = self.shape_parameter
        β = self.crater_thermal_coupling
        ζ = self.conduction_parameter
        H0 = 4 * self.u_ss**3 + ζ
        H1 = 4 * (1 - β) * self.u_ss**3 + ζ

        m0bar = (1 - S) * np.maximum(self.solar_mu, 0.0)
        q0bar = m0bar + self.crater_reflection_coupling
        d1bar = (q0bar - (1 - β) * self.u_ss**3) / H1

        ## Last term lacks the contribution from <m0^2> - <m0>^2.
        return -6.0 * self.u_ss**2 / H0 * (
            self.d1(theta, phi)**2 - β * ζ / H1 * d1bar**2
        )

    def t1(self, theta: NDArray, phi: NDArray) -> NDArray:
        """Return the wall temperature through second-order perturbations.

        Arguments:
            theta (NDArray):
                Wall polar angles in [0, opening_angle], in radians.
                Scalar values are also accepted.
            phi (NDArray):
                Wall azimuths in [-pi, pi], in radians. Must broadcast
                with theta; scalar values are also accepted.

        Returns:
            NDArray:
                subsurface_temperature + (d1 + d2) * subsolar_temperature
                in kelvin, with the broadcast shape of theta and phi.
                The perturbative approximation can produce nonpositive
                temperatures when corrections are too large.
        """

        return (
            self.subsurface_temperature
            + (self.d1(theta, phi) + self.d2(theta, phi))
            * self.subsolar_temperature
        )

    def _validate_parameters(self) -> None:
        """Validate the current values of the mutable crater parameters."""

        for name, params in (
            ('solar_mu', (-1.0, 1.0, True, True)),
            ('opening_angle', (0.0, np.pi, True, True)),
            ('albedo', (0.0, 1.0, True, False)),
            ('emissivity', (0.0, 1.0, False, True)),
            ('thermal_inertia', (0.0, np.inf, False, True)),
            ('rotation_period', (0.0, np.inf, False, True)),
            ('subsolar_temperature', (0.0, np.inf, False, True)),
            ('subsurface_temperature', (0.0, np.inf, False, True)),
            ('scale_parameter', (0.0, np.inf, False, True)),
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
        """Return the instantaneous radiative-equilibrium field (T / T_SS)**4.

        This separate equilibrium model neglects conduction and stored heat.
        T_SS**4 = (1 - albedo) * F_sun / (emissivity * SIGMA_SB).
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
        wavelength: float | NDArray,
    ) -> NDArray:
        """Return the dimensionless Planck factor at the wall temperature.

        The factor is 1 / (exp(h * c / (wavelength * k_B * T_wall)) - 1),
        where T_wall = t1(theta, phi) is the perturbative temperature
        in kelvin.
        The spectral radiance per meter of wavelength is this factor times
        2 * h * c**2 / wavelength**5.

        Arguments:
            theta (NDArray):
                Wall polar angles in [0, opening_angle], in radians.
                Scalar values are also accepted.
            phi (NDArray):
                Wall azimuths in [-pi, pi], in radians. Must broadcast
                with theta; scalar values are also accepted.
            wavelength (float | NDArray):
                Finite, positive wavelengths in meters. Must broadcast
                with the wall coordinates.

        Returns:
            NDArray:
                Dimensionless Planck factors with the broadcast shape of
                theta, phi, and wavelength. Zero at nonpositive wall
                temperatures.
        """

        wavelength = np.asarray(wavelength, dtype=np.float64)
        temperature = np.asarray(self.subsolar_temperature, dtype=np.float64)
        _check_limits(wavelength, lower=0, lower_inclusive=False)
        _check_limits(temperature, lower=0, lower_inclusive=False)

        u, wavelength, temperature = np.broadcast_arrays(
            self.t1(theta, phi),
            wavelength,
            temperature,
        )
        radiance = np.zeros(u.shape, dtype=np.float64)
        active = (u > 0.0) & (temperature > 0.0)

        with np.errstate(over='ignore', under='ignore'):
            exponent = (
                PLANCK_CONSTANT
                * SPEED_OF_LIGHT
                / BOLTZMANN_CONSTANT
                / wavelength[active]
                / u[active]
            )
            # expm1 avoids cancellation for small X/u.
            radiance[active] = np.exp(-exponent) / (-np.expm1(-exponent))
        return radiance

    def intensity(
        self,
        observer_mu: float | NDArray,
        relative_azimuth: float | NDArray,
        wavelength: float | NDArray,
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
            wavelength (float | NDArray):
                Finite, positive wavelengths in meters. Scalar input
                represents one wavelength.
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
        wavelength = np.asarray(wavelength).reshape([1, 1, -1])

        theta, phi = self._sample(n_sample, seed=seed)
        theta = theta.reshape([1, -1, 1])
        phi = phi.reshape([1, -1, 1])

        bb = self.bb(theta, phi, wavelength)
        vis = self.visibility(theta, phi, observer_mu, relative_azimuth)

        return np.mean(bb * vis, axis=1)
