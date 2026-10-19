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

from ..constants import SIGMA_SB

from .crater import (
    _hemispherical_degree,
    _hemispherical_indices,
    _shadowing_pattern,
    hemispherical_basis,
)


__all__ = ['SmoothSurface', 'CraterSurface']

_PROJECTED_BEAMING_FACTOR_GRID = 'thermal-coeff-n6-11x11x11x21.h5'
_SHADOWING_FACTOR_GRID = 'shadow-coeff-n4-5x5x5.h5'


def _broadcast_beaming_inputs(
    solar_mu: NDArray,
    observer_mu: NDArray,
    relative_azimuth: NDArray,
    parameters: NDArray,
) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Broadcast paired directions and facet thermal parameters.

    Arguments:
        solar_mu (NDArray):
            Solar incidence cosines with a leading facet axis.
        observer_mu (NDArray):
            Emergence cosines, broadcast with solar_mu.
        relative_azimuth (NDArray):
            Relative azimuths in radians, broadcast with the cosines.
        parameters (NDArray):
            Per-facet or per-facet-and-time parameters. Scalar values
            are also accepted.

    Returns:
        tuple[NDArray, NDArray, NDArray, NDArray]:
            Direction inputs and thermal parameters with a common shape,
            preserving their leading facet and sampling-time axes.
    """

    directions = np.broadcast_arrays(
        np.atleast_1d(solar_mu),
        np.atleast_1d(observer_mu),
        np.atleast_1d(relative_azimuth),
    )
    parameters = np.atleast_1d(parameters)
    ndim = max(directions[0].ndim, parameters.ndim)
    return tuple(
        np.broadcast_arrays(
            *(
                array.reshape(array.shape + (1,) * (ndim - array.ndim))
                for array in (*directions, parameters)
            )
        )
    )


def _compile_projected_beaming_factor(
    opening_angle: float,
    srcfile: str = _PROJECTED_BEAMING_FACTOR_GRID,
) -> Callable[[NDArray, NDArray, NDArray, NDArray, NDArray, float], NDArray]:
    """Compile projected beaming factors at a fixed crater opening angle.

    Arguments:
        opening_angle (float):
            Fixed crater opening half-angle in radians.
        srcfile (str):
            HDF5 filename in neastris.material/data. The file must contain
            the following datasets:

            *opening_angle*:
                Crater opening half-angles in radians with shape (Ng,),
                defining the first database axis.
            *solar_mu*:
                Dimensionless solar incidence cosines with shape (Ns,),
                defining the second database axis.
            *log_thermal_parameter*:
                Base-10 logarithms of dimensionless thermal parameters
                with shape (Nt,), defining the third database axis.
            *log_lambda_T*:
                Base-10 logarithms of wavelength-temperature products
                in m K with shape (Nw,), defining the fourth database
                axis. Evaluation uses log10(wavelength *
                subsolar_temperature), with wavelengths in meters and
                temperatures in kelvin.
            *database*:
                Real cosine hemispherical expansion coefficients of
                g = mu_obs * beaming_factor with shape (Ng, Ns, Nt, Nw, B).
                Each database[i, j, k, l, :] corresponds to opening_angle[i],
                solar_mu[j], log_thermal_parameter[k], and log_lambda_T[l].
                The final axis is ordered by degree n and then order m,
                with 0 <= m <= n <= maximum_degree and
                B = (maximum_degree + 1) * (maximum_degree + 2) / 2.
                Observer directions enter through the basis functions of
                observer_mu and relative_azimuth. The axes attribute lists
                the coordinate names in this order, then coefficients.

            Coordinate grids must be strictly ascending or descending
            and match the lengths of their database axes. File attributes
            specify the fixed albedo, emissivity, and
            subsurface_temperature_ratio used to generate the coefficients.

    Returns:
        Callable:
            A function of solar_mu, observer_mu, relative_azimuth,
            thermal_parameter, wavelength, and subsolar_temperature.
            Its first axis represents facets and its final axis represents
            wavelengths.
    """

    axis_names = (
        'opening_angle',
        'solar_mu',
        'log_thermal_parameter',
        'log_lambda_T',
    )
    resource = files('neastris.material').joinpath('data', srcfile)
    with as_file(resource) as path:
        with h5py.File(path, 'r') as fp:
            data = fp['database']
            grid = data[...]
            if grid.ndim != 5:
                raise ValueError(
                    'database must have shape (Ng, Ns, Nt, Nw, B).',
                )
            if 'axes' in data.attrs and tuple(data.attrs['axes']) != (
                axis_names + ('coefficients',)
            ):
                raise ValueError(
                    'database axes must be opening_angle, solar_mu, '
                    'log_thermal_parameter, log_lambda_T, coefficients.',
                )
            axes = tuple(fp[name][...] for name in axis_names)

    n, m = _hemispherical_indices(_hemispherical_degree(grid.shape[-1]))

    # Preserve the normalized hemispherical integral at zero solar incidence.
    grid[:, axes[1] == 0.0, :, :, 0] = np.sqrt(np.pi / 2.0)

    angle_interp = RegularGridInterpolator(
        (axes[0],),
        grid,
        bounds_error=False,
        fill_value=0.0,
    )
    grid = angle_interp([[opening_angle]])[0]
    spectral_interp = RegularGridInterpolator(
        (axes[3],),
        np.moveaxis(grid, 2, 0),
        bounds_error=False,
        fill_value=0.0,
    )

    def _projected_beaming_factor(
        solar_mu: float | NDArray,
        observer_mu: float | NDArray,
        relative_azimuth: float | NDArray,
        thermal_parameter: NDArray,
        wavelength: float | NDArray,
        subsolar_temperature: float,
    ) -> NDArray:
        """Return mu_obs times the crater's angular beaming factor.

        Arguments:
            solar_mu (float | NDArray):
                Solar incidence cosines in [-1, 1], with shape (N, ...).
                The first axis corresponds to the facets.
            observer_mu (float | NDArray):
                Emergence cosines in [-1, 1].
            relative_azimuth (float | NDArray):
                Relative azimuths in radians. Angular inputs must broadcast;
                scalars and length-one facet axes are also accepted.
            thermal_parameter (NDArray):
                Dimensionless crater thermal parameters with shape (N,)
                or (N, T), for each facet or each facet and sampling time.
                Positive values are interpolated in log10 space.
                Nonpositive values suppress the crater contribution.
            wavelength (float | NDArray):
                Shared observation wavelengths in meters with shape (L,).
                Scalar input is evaluated as one wavelength.
            subsolar_temperature (float):
                Subsolar reference temperature in kelvin, common to all
                directions.

        Returns:
            NDArray:
                The broadcast direction shape followed by L wavelengths.
                Input shape (N, T) gives (N, T, L). Scalar directions give
                (N, L) for parameters with shape (N,), or (N, T, L)
                for parameters with shape (N, T).
                For solar_mu < 0, returns max(observer_mu, 0) at positive
                wavelengths and temperatures. Otherwise zero below the
                observer horizon, outside the data grid, or at nonpositive
                wavelengths, temperatures, or thermal parameters.
        """

        solar_mu, observer_mu, relative_azimuth, thermal_parameter = (
            _broadcast_beaming_inputs(
                solar_mu,
                observer_mu,
                relative_azimuth,
                thermal_parameter,
            )
        )
        wavelength = np.atleast_1d(wavelength)

        result = np.zeros(solar_mu.shape + (wavelength.size,))
        if not subsolar_temperature > 0.0:
            return result

        night = solar_mu < 0.0
        result[night] = np.where(
            wavelength > 0.0,
            np.maximum(observer_mu[night], 0.0)[..., np.newaxis],
            0.0,
        )

        active = (
            (observer_mu >= 0.0)
            & (solar_mu >= 0.0)
            & (thermal_parameter > 0.0)
        )
        if not np.any(active) or not np.any(wavelength > 0.0):
            return result

        basis = hemispherical_basis(
            n,
            m,
            observer_mu[active],
            relative_azimuth[active],
        )

        lambda_T = wavelength * subsolar_temperature
        positive = lambda_T > 0.0
        log_lambda_T = np.zeros_like(lambda_T, dtype=np.float64)
        np.log10(lambda_T, out=log_lambda_T, where=positive)

        # Shared wavelengths are interpolated once for all facets and times.
        spectral_coeff = np.moveaxis(
            spectral_interp(log_lambda_T[..., np.newaxis]),
            0,
            2,
        )
        parameter_interp = RegularGridInterpolator(
            (axes[1], axes[2]),
            spectral_coeff,
            bounds_error=False,
            fill_value=0.0,
        )
        points = np.stack(
            (solar_mu[active], np.log10(thermal_parameter[active])),
            axis=-1,
        )
        coeff = parameter_interp(points)
        result[active] = np.where(
            positive,
            np.einsum('plb,pb->pl', coeff, basis),
            0.0,
        )
        return result

    return _projected_beaming_factor


def _compile_shadowing_factor(
    opening_angle: float,
    emissivity: float,
    srcfile: str = _SHADOWING_FACTOR_GRID,
) -> Callable[[NDArray, NDArray, NDArray], NDArray]:
    """Compile crater reflection ratios at fixed angle and emissivity.

    Arguments:
        opening_angle (float):
            Fixed crater opening half-angle in radians.
        emissivity (float):
            Fixed intrinsic wall emissivity. The coefficient model
            assumes albedo = 1 - emissivity.
        srcfile (str):
            HDF5 filename in neastris.material/data. The file must contain
            the following datasets:

            *opening_angle*:
                Crater opening half-angles in radians with shape (Ng,),
                defining the first database axis.
            *emissivity*:
                Dimensionless wall emissivities with shape (Ne,),
                defining the second database axis.
            *solar_mu*:
                Dimensionless solar incidence cosines with shape (Ns,),
                defining the third database axis.
            *database*:
                Real cosine hemispherical expansion coefficients F_nm of
                patterned projected direct reflection, with shape
                (Ng, Ne, Ns, B). They define observer_mu * R_direct
                = p_gamma * sum(F_nm * H_nm), where
                p_gamma = sqrt(cos(gamma)**2 + sin(gamma)**2 * h**2),
                gamma is opening_angle, and h is the common illuminated,
                visible wall-area fraction for a hemispherical crater.
                Each database[i, j, k, :] corresponds to opening_angle[i],
                emissivity[j], and solar_mu[k]. The last axis is ordered by
                degree n and then order m, with 0 <= m <= n <= L and
                B = (L + 1) * (L + 2) / 2. All coefficients, including the
                zeroth, describe direct reflection; multiple scattering
                is added analytically as K = a*S*(1-S)/(1-a*S), with
                a = 1 - emissivity and S = sin(gamma/2)**2. The complete
                ratio is R = K + p_gamma * max(sum(F_nm*H_nm), 0)
                / observer_mu.
                Observer directions enter through the basis functions of
                observer_mu and relative_azimuth. The axes attribute lists
                the coordinate names in this order, then coefficients.

            Coordinate grids must be strictly ascending or descending
            and match the lengths of the database axes. File attributes
            record the albedo relation and coefficient-generation settings.
            format_version must be 2, and database.quantity must be
            patterned_direct_reflection. Earlier coefficient files must
            be regenerated with script/build_shadowing_coefficients.py.

    Returns:
        Callable:
            A function of solar_mu, observer_mu, and relative_azimuth,
            returning reflection ratios with their broadcast shape.
    """

    axis_names = ('opening_angle', 'emissivity', 'solar_mu')
    resource = files('neastris.material').joinpath('data', srcfile)
    with as_file(resource) as path:
        with h5py.File(path, 'r') as fp:
            data = fp['database']
            grid = data[...]
            if grid.ndim != 4:
                raise ValueError('database must have shape (Ng, Ne, Ns, B).')
            if 'axes' in data.attrs and tuple(data.attrs['axes']) != (
                axis_names + ('coefficients',)
            ):
                raise ValueError(
                    'database axes must be opening_angle, emissivity, '
                    'solar_mu, coefficients.',
                )
            if (
                fp.attrs.get('format_version') != 2
                or data.attrs.get('quantity') != 'patterned_direct_reflection'
            ):
                raise ValueError(
                    'shadowing coefficients must use format_version 2 and '
                    'patterned_direct_reflection; regenerate with '
                    'script/build_shadowing_coefficients.py',
                )
            axes = tuple(fp[name][...] for name in axis_names)

    parameters_in_grid = all(
        np.min(axis) <= value <= np.max(axis)
        for axis, value in zip(axes[:2], (opening_angle, emissivity))
    )
    solar_min, solar_max = np.min(axes[2]), np.max(axes[2])
    multiple_scattering = 0.0
    if parameters_in_grid:
        s = np.sin(opening_angle / 2.0) ** 2
        albedo = 1.0 - emissivity
        multiple_scattering = albedo * s * (1.0 - s) / (1.0 - albedo * s)

    n, m = _hemispherical_indices(_hemispherical_degree(grid.shape[-1]))
    fixed_interp = RegularGridInterpolator(
        axes[:2],
        grid,
        bounds_error=False,
        fill_value=0.0,
    )
    grid = fixed_interp([[opening_angle, emissivity]])[0]
    solar_interp = RegularGridInterpolator(
        (axes[2],),
        grid,
        bounds_error=False,
        fill_value=0.0,
    )

    def _shadowing_factor(
        solar_mu: float | NDArray,
        observer_mu: float | NDArray,
        relative_azimuth: float | NDArray,
    ) -> NDArray:
        """Return interpolated crater-to-flat Lambert reflection ratios.

        Arguments:
            solar_mu (float | NDArray):
                Solar incidence cosines in [-1, 1].
            observer_mu (float | NDArray):
                Emergence cosines in [-1, 1].
            relative_azimuth (float | NDArray):
                Signed Sun-to-observer azimuth differences around the
                facet normal, in radians. All inputs must broadcast.

        Returns:
            NDArray:
                Nonnegative reflection ratios with the broadcast input
                shape. Scalar inputs retain a length-one axis. Zero when
                solar_mu <= 0 or observer_mu <= 0, or when opening_angle,
                emissivity, or solar_mu is outside its coefficient grid.
                The direct contribution is clipped to zero before adding
                the analytic multiple-scattering ratio. Where the pattern
                vanishes, only multiple scattering remains. Values above
                one are retained.
        """

        solar_mu, observer_mu, relative_azimuth = np.broadcast_arrays(
            np.atleast_1d(solar_mu),
            np.atleast_1d(observer_mu),
            np.atleast_1d(relative_azimuth),
        )
        result = np.zeros(solar_mu.shape)
        active = (
            (solar_mu > 0.0)
            & (observer_mu > 0.0)
            & (solar_mu >= solar_min)
            & (solar_mu <= solar_max)
        )
        if not parameters_in_grid or not np.any(active):
            return result

        solar = solar_mu[active]
        observer = observer_mu[active]
        azimuth = relative_azimuth[active]
        pattern = _shadowing_pattern(opening_angle, solar, observer, azimuth)
        direct = np.zeros_like(observer, dtype=float)
        contributing = pattern > 0.0
        if np.any(contributing):
            coefficients = solar_interp(
                solar[contributing][..., np.newaxis],
            )
            basis = hemispherical_basis(
                n,
                m,
                observer[contributing],
                azimuth[contributing],
            )
            direct[contributing] = (
                pattern[contributing]
                / observer[contributing]
                * np.maximum(
                    np.einsum('pb,pb->p', coefficients, basis),
                    0.0,
                )
            )
        result[active] = multiple_scattering + direct
        return result

    return _shadowing_factor


class SmoothSurface:
    """Mixin representing a smooth surface."""

    @property
    def effective_emissivity(self) -> float:
        """Return the material's intrinsic emissivity."""

        return self.emissivity

    def reflected_radiance(
        self,
        irradiance: NDArray,
        solar_mu: NDArray,
        observer_mu: NDArray,
        relative_azimuth: NDArray,
    ) -> NDArray:
        """Return reflection from a smooth surface.

        Arguments:
            irradiance (NDArray):
                Incident solar irradiance in W/m², including incidence
                and macroscopic solar visibility.
            solar_mu (NDArray):
                Signed solar-incidence cosines.
            observer_mu (NDArray):
                Signed observer-incidence cosines.
            relative_azimuth (NDArray):
                Signed Sun-to-observer azimuth differences in radians.
                All inputs must broadcast to a common shape.

        Returns:
            NDArray:
                Reflected radiances in W/(sr·m²) with the broadcast
                input shape. Zero unless both incidence cosines are
                positive. Observer projection and macroscopic observer
                visibility are excluded.
        """

        irradiance, solar_mu, observer_mu, relative_azimuth = (
            np.broadcast_arrays(
                irradiance,
                solar_mu,
                observer_mu,
                relative_azimuth,
            )
        )
        active = (solar_mu > 0.0) & (observer_mu > 0.0)
        radiance = np.zeros(solar_mu.shape, dtype=np.float64)
        radiance[active] = irradiance[active] * self.brdf(
            solar_mu[active],
            observer_mu[active],
            relative_azimuth[active],
        )
        return radiance

    def thermal_radiance(
        self,
        temperature: NDArray,
        wavelength: NDArray,
        solar_mu: NDArray,
        observer_mu: NDArray,
        relative_azimuth: NDArray,
        angular_frequency: float,
        subsolar_temperature: float,
    ) -> NDArray:
        """Return thermal radiance from a smooth surface.

        Arguments:
            temperature (NDArray):
                Surface temperatures in kelvin, with shape (N,) or
                (N, T). Scalars are also accepted.
            wavelength (NDArray):
                Shared wavelengths in meters, as a scalar or an array
                with shape (L,).
            solar_mu (NDArray):
                Signed solar-incidence cosines.
            observer_mu (NDArray):
                Signed observer-incidence cosines.
            relative_azimuth (NDArray):
                Signed Sun-to-observer azimuth differences in radians.
                Directions and temperatures must broadcast, preserving
                their leading facet axis.
            angular_frequency (float):
                Spin angular frequency in radians per second.
            subsolar_temperature (float):
                Common subsolar reference temperature in kelvin.
                The smooth-surface pattern depends only on observer_mu.

        Returns:
            NDArray:
                Thermal radiances in W/(sr·m²·μm), with a trailing
                wavelength axis. Shape (N, T) gives (N, T, L).
                Scalar directions and temperatures give shape (1, L).
                Zero for nonpositive temperatures or observer_mu <= 0.
        """

        _, observer_mu, _, temperature = _broadcast_beaming_inputs(
            solar_mu,
            observer_mu,
            relative_azimuth,
            temperature,
        )
        radiance = self.isotropic_thermal_radiance(temperature, wavelength)
        return np.where(observer_mu[..., np.newaxis] > 0.0, radiance, 0.0)

    def shadowing_factor(
        self,
        solar_mu: NDArray,
        observer_mu: NDArray,
        relative_azimuth: NDArray,
    ) -> NDArray:
        """Return the cratered surface's shadowing factor.

        The shadowing factor accounts for the reduction in observed
        radiance due to mutual shadowing within craters. It depends on
        the solar and observer geometry relative to the cratered surface.

        Arguments:
            solar_mu (NDArray):
                Signed cosines of the angles between the facet normal
                and the direction toward the Sun, with shape (N, )
            observer_mu (NDArray):
                Signed cosines of the angles between the facet normal
                and the direction toward the observer with shape (N, )
            relative_azimuth (NDArray):
                Signed Sun-to-observer azimuth differences around the
                facet normal, in radians, with shape (N, ).

        Returns:
            NDArray:
                Dimensionless shadowing factors with the same shape as
                the broadcasted input arrays.
        """
        return np.ones_like(observer_mu)

    def projected_beaming_factor(
        self,
        solar_mu: NDArray,
        observer_mu: NDArray,
        relative_azimuth: NDArray,
        normalized_thermal_parameter: NDArray,
        wavelength: NDArray,
        subsolar_temperature: float,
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
            normalized_thermal_parameter (NDArray):
                Normalized dimensionless thermal parameters with shape
                (N,) or (N, T), for each facet or facet and sampling time.
                The smooth-surface angular pattern is independent of
                their values.
            wavelength (NDArray):
                Shared observation wavelengths in meters, with shape
                (L,). Scalar input is evaluated as one wavelength. The
                smooth-surface angular pattern is independent of wavelength.
            subsolar_temperature (float):
                Subsolar reference temperature in kelvin, common to all
                directions. The smooth-surface angular pattern is
                independent of temperature.

        Returns:
            NDArray:
                Nonnegative observer_mu values with a trailing
                length-one wavelength axis. Broadcast shape (N, T) gives
                (N, T, 1). Scalar directions preserve the thermal-parameter
                shape with a trailing length-one wavelength axis.
        """

        _, observer_mu, _, _ = _broadcast_beaming_inputs(
            solar_mu,
            observer_mu,
            relative_azimuth,
            normalized_thermal_parameter,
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
        beaming_strength (float):
            Positive dimensionless parameter eta in the crater thermal
            parameter (Gamma / eta) * sqrt(omega / 2)
            / (emissivity * SIGMA_SB * T**3). Larger values weaken
            conduction and increase crater temperature contrasts.
            Defaults to 1.0. All arguments are keyword-only.
    """

    opening_angle: float = 0.0
    covering_factor: float = 0.0
    beaming_strength: float = 1.0
    _projected_beaming_factor: (
        Callable[[NDArray, NDArray, NDArray, NDArray, NDArray, float], NDArray]
        | None
    ) = field(default=None, init=False, repr=False, compare=False)
    _shadowing_factor: (
        Callable[[NDArray, NDArray, NDArray], NDArray] | None
    ) = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate crater parameters and prepare the emission model."""

        super().__post_init__()

        for name in ('opening_angle', 'covering_factor', 'beaming_strength'):
            value = np.asarray(getattr(self, name), dtype=np.float64)
            if value.ndim != 0:
                raise ValueError(f'{name} must be a scalar')
            object.__setattr__(self, name, float(value))
        if not 0.0 <= self.opening_angle <= np.pi / 2.0:
            raise ValueError('opening_angle must lie in [0, pi/2] radians')
        if not 0.0 <= self.covering_factor <= 1.0:
            raise ValueError('covering_factor must lie in [0, 1]')

        if (
            not np.isfinite(self.beaming_strength)
            or self.beaming_strength <= 0.0
        ):
            raise ValueError('beaming_strength must be finite and positive')

        if self.opening_angle > 0.0 and self.covering_factor > 0.0:
            object.__setattr__(
                self,
                '_projected_beaming_factor',
                _compile_projected_beaming_factor(self.opening_angle),
            )
            object.__setattr__(
                self,
                '_shadowing_factor',
                _compile_shadowing_factor(self.opening_angle, self.emissivity),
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

    def reflected_radiance(
        self,
        irradiance: NDArray,
        solar_mu: NDArray,
        observer_mu: NDArray,
        relative_azimuth: NDArray,
    ) -> NDArray:
        """Return reflection including crater shadowing and scattering.

        Arguments:
            irradiance (NDArray):
                Incident solar irradiance in W/m², including incidence
                and macroscopic solar visibility.
            solar_mu (NDArray):
                Signed solar-incidence cosines.
            observer_mu (NDArray):
                Signed observer-incidence cosines.
            relative_azimuth (NDArray):
                Signed Sun-to-observer azimuth differences in radians.
                All inputs must broadcast to a common shape.

        Returns:
            NDArray:
                Reflected radiances in W/(sr·m²) with the broadcast
                input shape, mixing smooth and crater-covered areas.
                Zero unless both incidence cosines are positive.
                Observer projection and macroscopic observer visibility
                are excluded.
        """

        radiance = SmoothSurface.reflected_radiance(
            self,
            irradiance,
            solar_mu,
            observer_mu,
            relative_azimuth,
        )
        _, solar_mu, observer_mu, relative_azimuth = np.broadcast_arrays(
            irradiance,
            solar_mu,
            observer_mu,
            relative_azimuth,
        )
        active = (solar_mu > 0.0) & (observer_mu > 0.0)
        shadow = self.shadowing_factor(
            solar_mu[active],
            observer_mu[active],
            relative_azimuth[active],
        )
        radiance[active] *= (
            1.0 - self.covering_factor + self.covering_factor * shadow
        )
        return radiance

    def thermal_radiance(
        self,
        temperature: NDArray,
        wavelength: NDArray,
        solar_mu: NDArray,
        observer_mu: NDArray,
        relative_azimuth: NDArray,
        angular_frequency: float,
        subsolar_temperature: float,
    ) -> NDArray:
        """Return directional thermal radiance including crater roughness.

        Arguments:
            temperature (NDArray):
                Surface temperatures in kelvin, with shape (N,) or
                (N, T). Scalars are also accepted. These temperatures
                also approximate the subsurface temperature used for
                the crater thermal parameter.
            wavelength (NDArray):
                Shared wavelengths in meters, as a scalar or an array
                with shape (L,).
            solar_mu (NDArray):
                Signed solar-incidence cosines.
            observer_mu (NDArray):
                Signed observer-incidence cosines.
            relative_azimuth (NDArray):
                Signed Sun-to-observer azimuth differences in radians.
                Directions and temperatures must broadcast, preserving
                their leading facet axis.
            angular_frequency (float):
                Spin angular frequency in radians per second.
            subsolar_temperature (float):
                Common subsolar reference temperature in kelvin,
                setting the crater emission's wavelength scale.

        Returns:
            NDArray:
                Thermal radiances in W/(sr·m²·μm), with a trailing
                wavelength axis. Shape (N, T) gives (N, T, L).
                Scalar directions and temperatures give shape (1, L).
                Smooth and crater-covered areas are mixed internally.
                Observer projection and macroscopic observer visibility
                are excluded. Zero for nonpositive temperatures or
                observer_mu <= 0.
        """

        solar_mu, observer_mu, relative_azimuth, temperature = (
            _broadcast_beaming_inputs(
                solar_mu,
                observer_mu,
                relative_azimuth,
                temperature,
            )
        )
        temperature = np.asarray(temperature, dtype=np.float64)
        normalized_thermal_parameter = np.divide(
            self.thermal_inertia * np.sqrt(angular_frequency / 2.0),
            4.0 * self.emissivity * SIGMA_SB * temperature**3,
            out=np.zeros_like(temperature),
            where=temperature > 0.0,
        )
        beaming = self.projected_beaming_factor(
            solar_mu,
            observer_mu,
            relative_azimuth,
            normalized_thermal_parameter,
            wavelength,
            subsolar_temperature,
        )
        radiance = (
            self.isotropic_thermal_radiance(temperature, wavelength) * beaming
        )
        return np.divide(
            radiance,
            observer_mu[..., np.newaxis],
            out=np.zeros_like(radiance),
            where=observer_mu[..., np.newaxis] > 0.0,
        )

    def shadowing_factor(
        self,
        solar_mu: NDArray,
        observer_mu: NDArray,
        relative_azimuth: NDArray,
    ) -> NDArray:
        """Return the cratered surface's shadowing factor.

        The shadowing factor accounts for the reduction in observed
        radiance due to mutual shadowing within craters. It depends on
        the solar and observer geometry relative to the cratered surface.

        Arguments:
            solar_mu (NDArray):
                Signed cosines of the angles between the facet normal
                and the direction toward the Sun, with shape (N, )
            observer_mu (NDArray):
                Signed cosines of the angles between the facet normal
                and the direction toward the observer with shape (N, )
            relative_azimuth (NDArray):
                Signed Sun-to-observer azimuth differences around the
                facet normal, in radians, with shape (N, ).

        Returns:
            NDArray:
                Dimensionless shadowing factors with the same shape as
                the broadcasted input arrays.
        """
        smooth = np.ones_like(observer_mu)
        if self._shadowing_factor is None:
            return smooth
        return self._shadowing_factor(solar_mu, observer_mu, relative_azimuth)

    def projected_beaming_factor(
        self,
        solar_mu: NDArray,
        observer_mu: NDArray,
        relative_azimuth: NDArray,
        normalized_thermal_parameter: NDArray,
        wavelength: NDArray,
        subsolar_temperature: float,
    ) -> NDArray:
        """Return area-weighted smooth and crater projected beaming factors.

        The result is (1 - covering_factor) * max(observer_mu, 0)
        + covering_factor * crater_projected_beaming_factor. If either
        opening_angle or covering_factor is zero, the surface is smooth.
        For solar_mu < 0, the crater angular pattern is also smooth.
        Crater thermal parameters are
        4 * normalized_thermal_parameter / beaming_strength.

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
            normalized_thermal_parameter (NDArray):
                Normalized dimensionless parameters
                Gamma * sqrt(omega / 2) / (4 * emissivity * SIGMA_SB * T**3),
                with shape (N,) or (N, T). Surface temperatures approximate
                the subsurface temperatures. Nonpositive values suppress
                the daytime crater contribution.
            wavelength (NDArray):
                Shared observation wavelengths in meters, with shape
                (L,). Scalar input is evaluated as one wavelength.
                Nonpositive values suppress the crater contribution.
            subsolar_temperature (float):
                Subsolar reference temperature in kelvin, common to all
                directions. Nonpositive values suppress the crater
                contribution.

        Returns:
            NDArray:
                Dimensionless factors with a trailing wavelength axis.
                Broadcast shape (N, T) gives (N, T, L). Scalar directions
                preserve the thermal-parameter shape with a trailing
                wavelength axis. Smooth surfaces have a length-one
                wavelength axis.
        """

        (
            solar_mu,
            observer_mu,
            relative_azimuth,
            normalized_thermal_parameter,
        ) = _broadcast_beaming_inputs(
            solar_mu,
            observer_mu,
            relative_azimuth,
            normalized_thermal_parameter,
        )
        smooth = np.maximum(observer_mu, 0.0)[..., np.newaxis]
        if self._projected_beaming_factor is None:
            return smooth

        thermal_parameter = (
            4.0 / self.beaming_strength
        ) * normalized_thermal_parameter
        crater = self._projected_beaming_factor(
            solar_mu,
            observer_mu,
            relative_azimuth,
            thermal_parameter,
            wavelength,
            subsolar_temperature,
        )

        return (
            1.0 - self.covering_factor
        ) * smooth + self.covering_factor * crater
