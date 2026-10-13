#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Surface roughness models."""

from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.resources import as_file, files

import h5py
import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import RegularGridInterpolator

from .crater import (
    _hemispherical_degree,
    _hemispherical_indices,
    hemispherical_basis,
)


__all__ = ['SmoothSurface', 'CraterSurface']

_PROJECTED_BEAMING_FACTOR_GRID = 'coeff-n4-21x21x31.h5'


def _compile_projected_beaming_factor(
    opening_angle: float,
    srcfile: str = _PROJECTED_BEAMING_FACTOR_GRID,
) -> Callable[[NDArray, NDArray, NDArray, NDArray, NDArray], NDArray]:
    """Compile a facet-wise projected beaming factor from bundled data.

    Arguments:
        opening_angle (float):
            Fixed crater opening half-angle in radians.
        srcfile (str):
            HDF5 filename in neastris.material/data. The file must contain
            the following datasets:

            *solar_mu*:
                Solar incidence cosines with shape (Ns,). These values
                define the first axis of database and are dimensionless.
            *opening_angle*:
                Crater opening half-angles in radians with shape (Ng,).
                These values define the second axis of database.
            *log_lambda_T*:
                Base-10 logarithms of wavelength-temperature products
                expressed in m K, with shape (Nw,). These values define
                the third axis of database. At evaluation, the coordinate
                is log10(wavelength * surface_temperature), using
                wavelengths in meters and temperatures in kelvin.
            *database*:
                Real cosine hemispherical expansion coefficients of
                g = mu_obs * beaming_factor, with shape (Ns, Ng, Nw, B).
                Each database[i, j, k, :] is the coefficient vector at
                solar_mu[i], opening_angle[j], and log_lambda_T[k].
                The final axis is sorted by harmonic degree n and then
                order m, with 0 <= m <= n <= maximum_degree. It contains
                B = (maximum_degree + 1) * (maximum_degree + 2) / 2 terms.
                Observer directions are represented by the corresponding
                basis functions of observer_mu and relative_azimuth.

            Each coordinate dataset must be strictly ascending or
            descending and match the length of its database axis.

    Returns:
        Callable[[NDArray, NDArray, NDArray, NDArray, NDArray], NDArray]:
            A function of solar_mu, observer_mu, relative_azimuth,
            wavelength, and surface_temperature at the fixed opening_angle.
            The output appends a wavelength axis to the broadcast shape
            of the directions and temperatures.
    """

    resource = files('neastris.material').joinpath('data', srcfile)
    with as_file(resource) as path:
        with h5py.File(path, 'r') as fp:
            grid = fp['database'][...]
            axes = (
                fp['solar_mu'][...],
                fp['opening_angle'][...],
                fp['log_lambda_T'][...],
            )

    if grid.ndim != 4:
        raise ValueError('database must have shape (Ns, Ng, Nw, B).')
    n, m = _hemispherical_indices(_hemispherical_degree(grid.shape[-1]))

    # Preserve the normalized hemispherical integral at zero solar incidence.
    grid[axes[0] == 0.0, ..., 0] = np.sqrt(np.pi / 2.0)

    interp = RegularGridInterpolator(
        (axes[1],),
        np.moveaxis(grid, 1, 0),
        bounds_error=False,
        fill_value=0.0,
    )
    grid = interp([[opening_angle]])[0]
    interp = RegularGridInterpolator(
        (axes[0], axes[2]),
        grid,
        bounds_error=False,
        fill_value=0.0,
    )

    def _projected_beaming_factor(
        solar_mu: float | NDArray,
        observer_mu: float | NDArray,
        relative_azimuth: float | NDArray,
        wavelength: float | NDArray,
        surface_temperature: float | NDArray,
    ) -> NDArray:
        """Return mu_obs times the crater's angular beaming factor.

        Arguments:
            solar_mu (float | NDArray):
                Finite solar incidence cosines in [-1, 1], with any shape.
            observer_mu (float | NDArray):
                Finite emergence cosines in [-1, 1].
            relative_azimuth (float | NDArray):
                Finite relative azimuths in radians. Direction inputs
                must broadcast; scalars are also accepted.
            wavelength (float | NDArray):
                Observation wavelengths in meters, with a final axis
                of length L. Leading axes must broadcast to the direction
                and temperature shape. Scalar and shared shape (L,)
                inputs are accepted.
            surface_temperature (float | NDArray):
                Facet surface temperatures in kelvin. Must broadcast with
                the direction inputs, without a wavelength axis.

        Returns:
            NDArray:
                The broadcast direction and temperature shape followed
                by L wavelengths.
                Input shape (N, T) gives (N, T, L); scalar directions
                give (1, L).
                For solar_mu < 0, returns max(observer_mu, 0) at positive
                wavelengths and temperatures. Otherwise zero below the
                observer horizon, outside the data grid, or at nonpositive
                wavelengths or temperatures.
        """

        solar_mu, observer_mu, relative_azimuth, surface_temperature = (
            np.broadcast_arrays(
                np.atleast_1d(solar_mu),
                np.atleast_1d(observer_mu),
                np.atleast_1d(relative_azimuth),
                np.atleast_1d(surface_temperature),
            )
        )
        wavelength = np.atleast_1d(wavelength)

        result = np.zeros(solar_mu.shape + (wavelength.shape[-1],))
        wavelength = np.broadcast_to(wavelength, result.shape)

        night = solar_mu < 0.0
        result[night] = np.where(
            (wavelength[night] > 0.0)
            & (surface_temperature[night] > 0.0)[..., np.newaxis],
            np.maximum(observer_mu[night], 0.0)[..., np.newaxis],
            0.0,
        )

        active = (
            (observer_mu >= 0.0)
            & (solar_mu >= 0.0)
            & (surface_temperature > 0.0)
            & np.any(wavelength > 0.0, axis=-1)
        )
        if not np.any(active):
            return result

        basis = hemispherical_basis(
            n,
            m,
            observer_mu[active],
            relative_azimuth[active],
        )

        wavelength = wavelength[active]
        lambda_T = wavelength * surface_temperature[active][..., np.newaxis]
        positive = lambda_T > 0.0
        log_lambda_T = np.zeros_like(lambda_T, dtype=np.float64)
        np.log10(lambda_T, out=log_lambda_T, where=positive)

        coeff = interp((solar_mu[active][..., np.newaxis], log_lambda_T))
        result[active] = np.where(
            positive,
            np.einsum('plb,pb->pl', coeff, basis),
            0.0,
        )
        return result

    return _projected_beaming_factor


class SmoothSurface:
    """Mixin representing a smooth surface."""

    @property
    def effective_emissivity(self) -> float:
        """Return the material's intrinsic emissivity."""

        return self.emissivity

    def projected_beaming_factor(
        self,
        solar_mu: NDArray,
        observer_mu: NDArray,
        relative_azimuth: NDArray,
        wavelength: NDArray,
        surface_temperature: NDArray,
    ) -> NDArray:
        """Return nonnegative emergence cosines for a smooth surface.

        Arguments:
            solar_mu (NDArray):
                Signed cosines of the angles between the facet normal
                and the direction toward the Sun. The smooth-surface
                angular pattern is independent of solar incidence.
            observer_mu (NDArray):
                Signed cosines of the angles between the facet normal
                and the direction toward the observer. Scalar values
                are also accepted.
            relative_azimuth (NDArray):
                Signed Sun-to-observer azimuth differences around the
                facet normal, in radians. The smooth-surface angular
                pattern is independent of relative azimuth. Angular
                inputs may have any broadcast-compatible shapes.
            wavelength (NDArray):
                Observation wavelengths in meters, with a final
                wavelength axis and optional leading direction axes.
                Scalar and shared shape (L,) inputs are accepted. The
                smooth-surface angular pattern is independent of wavelength.
            surface_temperature (NDArray):
                Facet surface temperatures in kelvin. Must broadcast with
                the angular inputs, without a wavelength axis. Scalar
                values are also accepted. The smooth-surface angular
                pattern is independent of temperature.

        Returns:
            NDArray:
                Nonnegative observer_mu values with a trailing
                length-one wavelength axis. Broadcast shape (N, T) gives
                (N, T, 1); scalar inputs give (1, 1).
        """

        _, observer_mu, _, _ = np.broadcast_arrays(
            np.atleast_1d(solar_mu),
            np.atleast_1d(observer_mu),
            np.atleast_1d(relative_azimuth),
            np.atleast_1d(surface_temperature),
        )
        return np.maximum(observer_mu, 0.0)[..., np.newaxis]


@dataclass(frozen=True, kw_only=True)
class CraterSurface:
    """Mixin representing spherical-section crater roughness.

    Uses the material's validated emissivity.

    Arguments:
        opening_angle (float):
            Opening half-angle of spherical-section craters in radians,
            in [0, pi/2]. Zero is flat and pi/2 is hemispherical.
            Defaults to 0.0.
        covering_factor (float):
            Fraction of the facet's projected area covered by crater
            openings, in [0, 1]. Defaults to 0.0.
            Both arguments are keyword-only.
    """

    opening_angle: float = 0.0
    covering_factor: float = 0.0
    _projected_beaming_factor: (
        Callable[[NDArray, NDArray, NDArray, NDArray, NDArray], NDArray] | None
    ) = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate crater parameters and prepare the emission model."""

        super().__post_init__()

        for name in ('opening_angle', 'covering_factor'):
            value = np.asarray(getattr(self, name), dtype=np.float64)
            if value.ndim != 0:
                raise ValueError(f'{name} must be a scalar')
            object.__setattr__(self, name, float(value))
        if not 0.0 <= self.opening_angle <= np.pi / 2.0:
            raise ValueError('opening_angle must lie in [0, pi/2] radians')
        if not 0.0 <= self.covering_factor <= 1.0:
            raise ValueError('covering_factor must lie in [0, 1]')

        if self.opening_angle > 0.0 and self.covering_factor > 0.0:
            object.__setattr__(
                self,
                '_projected_beaming_factor',
                _compile_projected_beaming_factor(self.opening_angle),
            )

    @property
    def effective_emissivity(self) -> float:
        """Return the cratered surface's effective emissivity.

        This is emissivity * (1 - fc + fc * (1 - beta) / (1 - S)),
        where fc is covering_factor, S = sin(opening_angle / 2)**2,
        and beta = emissivity * S / (1 - (1 - emissivity) * S) is the
        crater's self-absorption ratio. The result lies in [emissivity, 1].
        """

        s = np.sin(self.opening_angle / 2.0) ** 2
        reflected_fraction = (1.0 - self.emissivity) * s

        # (1 - beta) / (1 - S) = 1 / (1 - reflected_fraction).
        return self.emissivity * (
            1.0
            + self.covering_factor
            * reflected_fraction
            / (1.0 - reflected_fraction)
        )

    def projected_beaming_factor(
        self,
        solar_mu: NDArray,
        observer_mu: NDArray,
        relative_azimuth: NDArray,
        wavelength: NDArray,
        surface_temperature: NDArray,
    ) -> NDArray:
        """Return area-weighted smooth and crater projected beaming factors.

        The result is (1 - covering_factor) * max(observer_mu, 0)
        + covering_factor * crater_projected_beaming_factor. If either
        opening_angle or covering_factor is zero, the surface is smooth.
        For solar_mu < 0, the crater angular pattern is also smooth.

        Arguments:
            solar_mu (NDArray):
                Signed cosines of the angles between the facet normal
                and the direction toward the Sun, with any shape.
            observer_mu (NDArray):
                Signed cosines of the angles between the facet normal
                and the direction toward the observer.
            relative_azimuth (NDArray):
                Signed Sun-to-observer azimuth differences around the
                facet normal, in radians. Angular inputs must broadcast;
                scalar values are also accepted.
            wavelength (NDArray):
                Observation wavelengths in meters.
                Shape (L,) is shared across directions; shape (N, T, L)
                gives separate wavelengths for angular inputs (N, T).
                Leading axes must broadcast to the angular shape.
                Scalar values are also accepted. Nonpositive values
                suppress the crater contribution.
            surface_temperature (NDArray):
                Facet surface temperatures in kelvin. Must broadcast with
                the angular inputs, without a wavelength axis. Scalar
                values are also accepted. Nonpositive temperatures
                suppress the crater contribution.

        Returns:
            NDArray:
                Dimensionless factors with a trailing wavelength axis.
                Broadcast shape (N, T) gives (N, T, L); scalar inputs give
                (1, L). Smooth surfaces have a length-one wavelength axis.
        """

        solar_mu, observer_mu, relative_azimuth, surface_temperature = (
            np.broadcast_arrays(
                np.atleast_1d(solar_mu),
                np.atleast_1d(observer_mu),
                np.atleast_1d(relative_azimuth),
                np.atleast_1d(surface_temperature),
            )
        )
        smooth = np.maximum(observer_mu, 0.0)[..., np.newaxis]
        if self._projected_beaming_factor is None:
            return smooth

        crater = self._projected_beaming_factor(
            solar_mu,
            observer_mu,
            relative_azimuth,
            wavelength,
            surface_temperature,
        )

        return (
            1.0 - self.covering_factor
        ) * smooth + self.covering_factor * crater
