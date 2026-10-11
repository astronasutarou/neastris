#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Analytic illumination and thermal fields for a spherical crater.

Instantaneous radiative equilibrium, no heat conduction, an opaque diffuse
gray wall, and no coupling to other macroscopic facets. The thermal field
follows Lagerros (1998), A&A 332, 1123--1132, Eq. (18).
"""

from __future__ import annotations

from dataclasses import dataclass

from importlib.resources import as_file, files
from typing import Callable
import h5py
import numpy as np
from numpy.typing import NDArray
from scipy.special import sph_harm_y
from scipy.interpolate import RegularGridInterpolator


__all__ = [
    'SphericalCrater',
    'hemispherical_basis',
    'estimate_hemispherical_coefficients',
    'evaluate_hemispherical_expansion',
]

_PROJECTED_BEAMING_FACTOR_GRID = 'coeff-n6-21x21x31.h5'

_PLANCK_CONSTANT = np.array(6.62607015e-34)  # in J·s
_PLANCK_CONSTANT.setflags(write=False)
_BOLTZMANN_CONSTANT = np.array(1.380649e-23)  # in J/K
_BOLTZMANN_CONSTANT.setflags(write=False)
_SPEED_OF_LIGHT = np.array(2.99792458e8)  # in m/s
_SPEED_OF_LIGHT.setflags(write=False)


def _check_limits(
    value: float | NDArray,
    lower: float = -np.inf,
    upper: float = np.inf,
    lower_inclusive: bool = True,
    upper_inclusive: bool = True,
) -> bool:
    """Check the limits of the argument.

    Arguments:
        value (float | NDArray):
            Value to check.
        lower (float):
            Lower limit.
        upper (float):
            Upper limit.
        lower_inclusive (bool):
            Whether the lower limit is inclusive.
        upper_inclusive (bool):
            Whether the upper limit is inclusive.

    Returns:
        bool: True if all values are finite and within the limits.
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
    """Return the maximum degree of the hemispherical harmonics.

    Arguments:
        num_terms (int):
            Number of hemispherical harmonics terms.

    Returns:
        int: Maximum degree of the hemispherical harmonics.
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

    The basis uses P_n^m(2 * mu - 1) * cos(m * phi) and is orthonormal
    under dOmega = dmu * dphi. Cosine modes represent functions even in phi.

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
    basis = norm * np.real(sph_harm_y(n, m, theta, 0.0)) * np.cos(m * phi)
    return np.where(mu < 0.0, 0.0, basis)


def estimate_hemispherical_coefficients(
    max_degree: int, value: NDArray, mu: NDArray, phi: NDArray
) -> NDArray:
    """Estimate hemisphere expansion coefficients from uniform samples.

    Arguments:
        max_degree (int):
            Nonnegative maximum degree of the real cosine basis.
        value (NDArray):
            Sampled function values with shape (N, ...).
        mu (NDArray):
            Polar-angle cosines of N directions sampled uniformly over
            the hemisphere, in [0, 1].
        phi (NDArray):
            Azimuths of the same N directions in radians.

    Returns:
        NDArray:
            Monte Carlo coefficient estimates with shape (..., B), where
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

    basis = basis.reshape(
        (basis.shape[0],) + (1,) * (value.ndim - 1) + (basis.shape[1],)
    )
    value = value[..., np.newaxis]

    return np.mean(value * basis, axis=0) * 2 * np.pi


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


def compile_projected_beaming_factor(
    srcfile: str=_PROJECTED_BEAMING_FACTOR_GRID
) -> Callable[[NDArray, NDArray, NDArray, float, NDArray], NDArray]:
    """Compile the projected beaming factor from a source HDF5 file.

    Arguments:
        srcfile (str):
            Path to the source HDF5 file containing the coefficients.
            The HDF5 file should contains the following datasets:

            *solar_mu*:
                Array of solar zenith angle cosines corresponding to the
                first dimension of the database with shape (N_mu, )
            *opening_angle*:
                Array of crater opening half-angles corresponding to the
                second dimension of the database with shape (N_op, )
            *log_lambda_T*:
                Array of logarithmic wavelength-temperature products
                corresponding to the third dimension of the database with
                shape (N_lT, )
            *database*:
                The grid of coefficients for the projected beaming factor
                with shape (N_mu, N_op, N_lT, N_cf), where N_cf is the
                number of Hemispherical expansion coefficients.

    Returns:
        Callable[[NDArray, NDArray, NDArray, float, NDArray], NDArray]:
            Projected beaming factor as a callable function of solar_mu,
            observer_mu, relative_azimuth, opening_angle, and wavelength.
    """

    resource = files('astris.material').joinpath(
        'data', srcfile
    )

    with as_file(resource) as path:
        with h5py.File(path, 'r') as fp:
            grid = fp['database'][...]
            solar_mu = fp['solar_mu'][...]
            opening_angle = fp['opening_angle'][...]
            log_lambda_T = fp['log_lambda_T'][...]

            interp = RegularGridInterpolator(
                (solar_mu, opening_angle, log_lambda_T),
                grid,
                bounds_error=False,
                fill_value=0.0,
            )

    def _projected_beaming_factor(
            solar_mu: float | NDArray,
            observer_mu: float | NDArray,
            relative_azimuth: float | NDArray,
            opening_angle: float,
            wavelength: float | NDArray):

        log_lambda_T_val = np.log10(wavelength * 300)

        return evaluate_hemispherical_expansion(
            interp((solar_mu, opening_angle, log_lambda_T_val)),
            observer_mu,
            relative_azimuth,
        )

    return _projected_beaming_factor


@dataclass
class SphericalCrater:
    """Mutable spherical-crater illumination and thermal fields.

    Arguments:
        solar_mu (float):
            Cosine of the solar zenith angle relative to the aperture normal.
            Must be finite and in [-1, 1].
        opening_angle (float):
            Crater opening half-angle in radians, in [0, pi].
            Zero gives a flat surface and pi/2 gives a hemisphere.
        albedo (float):
            Intrinsic solar reflectance of the wall, in [0, 1).
        emissivity (float):
            Intrinsic thermal emissivity/absorptivity of the wall,
            in (0, 1].

    Notes:
        All arguments become mutable attributes. Wall coordinates theta
        and phi are in radians. theta is measured at the sphere center
        from the crater bottom; phi is measured from +x toward +y.
        The Sun's horizontal component points along +x (solar azimuth zero).

        The wall normal is
            n = (-sin(theta)*cos(phi), -sin(theta)*sin(phi), cos(theta)).
        For 0 < opening_angle < pi, projected coordinates in units of the
        aperture radius a are
            x/a = sin(theta)*cos(phi)/sin(opening_angle),
            y/a = sin(theta)*sin(phi)/sin(opening_angle).

    References:
        Lagerros, J. S. V. (1998), A&A 332, 1123--1132, Eq. (18).
    """

    solar_mu: float
    opening_angle: float
    albedo: float
    emissivity: float

    def __post_init__(self) -> None:
        """Validate the crater's illumination and material parameters."""

        self._validate_parameters()

    @property
    def shape_parameter(self) -> float:
        """Return the dimensionless shape parameter sin(opening_angle/2)**2."""

        return np.sin(self.opening_angle / 2.0) ** 2

    def _validate_parameters(self) -> None:
        """Validate the current values of the mutable crater parameters."""

        for name, params in (
            ('solar_mu', (-1.0, 1.0, True, True)),
            ('opening_angle', (0.0, np.pi, True, True)),
            ('albedo', (0.0, 1.0, True, False)),
            ('emissivity', (0.0, 1.0, False, True)),
        ):
            value = np.asarray(getattr(self, name))
            if value.ndim != 0:
                raise ValueError(f'{name} must be a scalar.')
            _check_limits(value, *params)

    def _sample(self, size: int, seed: int = 42) -> NDArray:
        """Return random samples of polar angles from the crater bottom."""

        rng = np.random.default_rng(seed)
        phi = np.pi * rng.uniform(-1, 1, size=size)
        theta = np.arccos(
            rng.uniform(np.cos(self.opening_angle), 1.0, size=size)
        )
        return theta, phi

    def visibility(
        self, theta: NDArray, phi: NDArray, mu0: NDArray, phi0: NDArray
    ) -> NDArray:
        """Return the emergence cosine where a wall position is visible.

        Arguments:
            theta (NDArray):
                Finite, nonnegative polar angles from the crater bottom,
                in radians. Scalar values are also accepted.
            phi (NDArray):
                Finite wall azimuths in radians. Must broadcast with theta.
            mu0 (NDArray):
                Cosine of the observer's zenith angle relative to the
                aperture normal, in [-1, 1].
            phi0 (NDArray):
                Finite observer azimuth in radians, from +x toward +y.

        Returns:
            NDArray:
                Nonnegative emergence cosines with the broadcast shape of
                theta and phi. Zero for positions blocked by the rim,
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
        """Return direct solar incidence cosines on the crater wall.

        Arguments:
            theta (NDArray):
                Finite, nonnegative polar angles from the crater bottom,
                in radians. Scalar values are also accepted.
            phi (NDArray):
                Finite wall azimuths in radians. Must broadcast with theta.

        Returns:
            NDArray:
                Direct solar incidence cosines with the broadcast shape of
                theta and phi. Zero for blocked or unilluminated positions,
                and for positions outside the crater.
        """

        return self.visibility(theta, phi, self.solar_mu, 0.0)

    def u4(self, theta: NDArray, phi: NDArray) -> NDArray:
        """Return (T / T_SS)**4 including scattered light and self-heating.

        T_SS**4 = (1 - albedo) * F_sun / (emissivity * sigma).
        No observer visibility mask is applied. For μ_sun <= 0 the field
        vanishes, as this instantaneous model has no stored heat.

        Arguments:
            theta (NDArray):
                Finite, nonnegative polar angles from the crater bottom,
                in radians. Scalar values are also accepted.
            phi (NDArray):
                Finite wall azimuths in radians. Must broadcast with theta.

        Returns:
            NDArray:
                Dimensionless thermal fields with the broadcast shape of
                theta and phi, including the uniform heating background.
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
        temperature: float = 300.0,
    ) -> NDArray:
        """Return the dimensionless blackbody radiance factor.

        The factor is exp(-X / u) / (1 - exp(-X / u)), where
        X = h * c / (wavelength * k_B * temperature) and
        u = u4(theta, phi)**0.25. The local temperature is temperature * u.
        Zero local temperatures produce zero radiance.

        Arguments:
            theta (NDArray):
                Finite, nonnegative polar angles from the crater bottom,
                in radians. Scalar values are also accepted.
            phi (NDArray):
                Finite wall azimuths in radians. Must broadcast with theta.
            wavelength (float or NDArray):
                Finite, positive wavelengths in meters. Must broadcast with
                the wall coordinates and temperature.
            temperature (float):
                Finite, positive reference temperatures in kelvin.
                Defaults to 300.0 K.

        Returns:
            NDArray:
                Dimensionless radiance factors with the broadcast shape
                of all inputs.
        """

        wavelength = np.asarray(wavelength, dtype=np.float64)
        temperature = np.asarray(temperature, dtype=np.float64)
        _check_limits(wavelength, lower=0, lower_inclusive=False)
        _check_limits(temperature, lower=0, lower_inclusive=False)

        u, wavelength, temperature = np.broadcast_arrays(
            self.u4(theta, phi) ** 0.25,
            wavelength,
            temperature,
        )
        radiance = np.zeros(u.shape, dtype=np.float64)
        active = (u > 0.0) & (temperature > 0.0)

        with np.errstate(over='ignore', under='ignore'):
            exponent = (
                _PLANCK_CONSTANT
                * _SPEED_OF_LIGHT
                / _BOLTZMANN_CONSTANT
                / wavelength[active]
                / temperature[active]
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
        temperature: float = 300.0,
        n_sample: int = 1000,
        seed: int = 42,
    ) -> NDArray:
        """Return the wall-area mean of the scaled thermal intensity.

        The result averages bb * visibility over the crater wall.
        visibility includes the emergence cosine and rim occultation.

        Arguments:
            observer_mu (float or NDArray):
                Finite cosines of the observer's zenith angle relative
                to the aperture normal, in [-1, 1].
            relative_azimuth (float or NDArray):
                Finite observer azimuths relative to the solar direction,
                from +x toward +y, in [-pi, pi] radians. Paired with
                observer_mu; both must have the same number of values
                unless one contains a single value.
            wavelength (float or NDArray):
                Finite, positive wavelengths in meters.
            temperature (float):
                Finite, positive reference temperatures in kelvin.
                The local wall temperature is temperature * u4**0.25.
                Defaults to 300.0 K.
            n_sample (int):
                Number of wall samples used for the area average.
                Defaults to 1000.
            seed (int):
                Random seed for reproducible wall sampling. Defaults to 42.

        Returns:
            NDArray:
                Dimensionless values with shape (M, L), for M paired
                observer directions and L wavelengths at the reference
                temperature. Scalar inputs retain length-one axes.
        """

        observer_mu = np.asarray(observer_mu).reshape([-1, 1, 1])
        relative_azimuth = np.asarray(relative_azimuth).reshape([-1, 1, 1])
        wavelength = np.asarray(wavelength).reshape([1, 1, -1])
        temperature = np.asarray(temperature).reshape([1, 1, 1])

        theta, phi = self._sample(n_sample, seed=seed)
        theta = theta.reshape([1, -1, 1])
        phi = phi.reshape([1, -1, 1])

        bb = self.bb(theta, phi, wavelength, temperature)
        vis = self.visibility(theta, phi, observer_mu, relative_azimuth)

        return np.mean(bb * vis, axis=1)
