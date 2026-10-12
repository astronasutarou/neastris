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

_PROJECTED_BEAMING_FACTOR_GRID = 'coeff-n6-21x21x31.h5'


def _compile_projected_beaming_factor(
    opening_angle: float,
    srcfile: str = _PROJECTED_BEAMING_FACTOR_GRID,
    *,
    reference_temperature: float = 300.0,
) -> Callable[[NDArray, NDArray, NDArray, NDArray], NDArray]:
    """Compile a facet-wise projected beaming factor from bundled data.

    Arguments:
        opening_angle (float):
            Fixed crater opening half-angle in radians.
        srcfile (str):
            HDF5 filename in astris.material/data. The file must contain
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
                is log10(wavelength * reference_temperature), using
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
        reference_temperature (float):
            Positive reference temperature in kelvin used for the
            wavelength-temperature product. Defaults to 300.0 K.

    Returns:
        Callable[[NDArray, NDArray, NDArray, NDArray], NDArray]:
            A function of solar_mu, observer_mu, relative_azimuth,
            and wavelength at the fixed opening_angle. The output appends
            a wavelength axis to the broadcast shape of the directions.
    """

    if not reference_temperature > 0.0:
        raise ValueError('reference_temperature must be positive.')

    resource = files('astris.material').joinpath('data', srcfile)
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

    interp = RegularGridInterpolator(
        (axes[1],), np.moveaxis(grid, 1, 0),
        bounds_error=False, fill_value=0.0,
    )
    grid = interp([[opening_angle]])[0]
    solar_grid = axes[0]
    spectral_interp = RegularGridInterpolator(
        (axes[2],), np.moveaxis(grid, 1, 0),
        bounds_error=False, fill_value=0.0,
    )

    def _projected_beaming_factor(
        solar_mu: float | NDArray,
        observer_mu: float | NDArray,
        relative_azimuth: float | NDArray,
        wavelength: float | NDArray,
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
                Finite, positive wavelengths in meters, shape (L,).
                Scalar values are also accepted.

        Returns:
            NDArray:
                The broadcast direction shape followed by L wavelengths.
                Input shape (N, T) gives (N, T, L); scalar directions
                give (1, L).
                Zero for nonpositive solar_mu, below the observer horizon,
                or outside the data grid.
        """

        solar_mu, observer_mu, relative_azimuth = np.broadcast_arrays(
            np.atleast_1d(solar_mu),
            np.atleast_1d(observer_mu),
            np.atleast_1d(relative_azimuth),
        )
        wavelength = np.atleast_1d(wavelength)
        result = np.zeros(solar_mu.shape + (wavelength.size,))
        active = (observer_mu >= 0.0) & (solar_mu > 0.0)
        if not np.any(active) or wavelength.size == 0:
            return result

        basis = hemispherical_basis(
            n, m, observer_mu[active], relative_azimuth[active],
        )

        log_lambda_T = np.log10(wavelength) + np.log10(reference_temperature)
        spectral_coeff = np.moveaxis(
            spectral_interp(log_lambda_T[..., np.newaxis]), 0, 1,
        )
        solar_interp = RegularGridInterpolator(
            (solar_grid,), spectral_coeff, bounds_error=False, fill_value=0.0,
        )
        coeff = solar_interp(solar_mu[active][..., np.newaxis])

        result[active] = np.einsum('plb,pb->pl', coeff, basis)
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
                Positive wavelengths in meters, as a one-dimensional
                array. Scalar values are also accepted. The smooth-surface
                angular pattern is independent of wavelength.

        Returns:
            NDArray:
                Nonnegative observer_mu values with a trailing
                length-one wavelength axis. Broadcast shape (N, T) gives
                (N, T, 1); scalar inputs give (1, 1).
        """

        _, observer_mu, _ = np.broadcast_arrays(
            np.atleast_1d(solar_mu), np.atleast_1d(observer_mu),
            np.atleast_1d(relative_azimuth),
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
    _projected_beaming_factor: Callable[
        [NDArray, NDArray, NDArray, NDArray], NDArray
    ] | None = field(default=None, init=False, repr=False, compare=False)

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
                self, '_projected_beaming_factor',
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
    ) -> NDArray:
        """Return area-weighted smooth and crater projected beaming factors.

        The result is (1 - covering_factor) * max(observer_mu, 0)
        + covering_factor * crater_projected_beaming_factor. If either
        opening_angle or covering_factor is zero, the surface is smooth.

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
                Positive wavelengths in meters, with shape (L,).
                Scalar values are also accepted.

        Returns:
            NDArray:
                Dimensionless factors with a trailing wavelength axis.
                Broadcast shape (N, T) gives (N, T, L); scalar inputs give
                (1, L). Smooth surfaces have a length-one wavelength axis.
        """

        solar_mu, observer_mu, relative_azimuth = np.broadcast_arrays(
            np.atleast_1d(solar_mu), np.atleast_1d(observer_mu),
            np.atleast_1d(relative_azimuth),
        )
        smooth = np.maximum(observer_mu, 0.0)[..., np.newaxis]
        if self._projected_beaming_factor is None:
            return smooth

        crater = self._projected_beaming_factor(
            solar_mu, observer_mu, relative_azimuth, wavelength,
        )

        return (
            (1.0 - self.covering_factor) * smooth
            + self.covering_factor * crater
        )
