#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Surface roughness models."""

from collections.abc import Callable
from dataclasses import dataclass, field
from hashlib import sha256
from importlib.resources import as_file, files

import h5py
import numpy as np
from numpy.polynomial.legendre import legval, legvander
from numpy.typing import NDArray

from ..constants import SIGMA_SB
from .legendre import _legendre_coordinate

from .crater import (
    _hemispherical_degree,
    _hemispherical_indices,
    _shadowing_pattern,
    hemispherical_basis,
)


__all__ = ['SmoothSurface', 'CraterSurface']

_PROJECTED_BEAMING_FACTOR_GRID = 'thermal-coeff-n6-d6.h5'
_SHADOWING_FACTOR_GRID = 'shadow-coeff-n8-d8.h5'


def _broadcast_beaming_inputs(
    solar_mu: NDArray,
    observer_mu: NDArray,
    relative_azimuth: NDArray,
    parameters: NDArray,
    *additional_parameters: NDArray,
) -> tuple[NDArray, ...]:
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
        additional_parameters (NDArray):
            Further facet or facet-and-time parameters to broadcast.

    Returns:
        tuple[NDArray, ...]:
            Direction inputs and thermal parameters with a common shape,
            preserving their leading facet and sampling-time axes.
    """

    directions = np.broadcast_arrays(
        np.atleast_1d(solar_mu),
        np.atleast_1d(observer_mu),
        np.atleast_1d(relative_azimuth),
    )
    parameters = tuple(
        np.atleast_1d(value)
        for value in (parameters, *additional_parameters)
    )
    ndim = max(directions[0].ndim, *(value.ndim for value in parameters))
    return tuple(
        np.broadcast_arrays(
            *(
                array.reshape(array.shape + (1,) * (ndim - array.ndim))
                for array in (*directions, *parameters)
            )
        )
    )


def _coefficient_fingerprint(
    grid: NDArray, axes: tuple[NDArray, ...]
) -> str:
    """Hash the coefficients and parameter grids used by the compiler."""

    digest = sha256()
    for array in (grid, *axes):
        digest.update(repr((array.shape, array.dtype.str)).encode('ascii'))
        digest.update(np.ascontiguousarray(array))
    return digest.hexdigest()


def _compile_projected_beaming_factor(
    opening_angle: float,
    srcfile: str = _PROJECTED_BEAMING_FACTOR_GRID,
) -> Callable[
    [NDArray, NDArray, NDArray, NDArray, NDArray, NDArray, float], NDArray,
]:
    """Compile thermal beaming from a five-dimensional Legendre expansion.

    Arguments:
        opening_angle (float):
            Fixed crater opening half-angle in radians.
        srcfile (str):
            HDF5 filename in neastris.material/data, with format_version 3.
            The database dataset has shape (Dg, Ds, Dc, Du, Dw, B).
            Its first five axes are Legendre degrees for opening_angle,
            solar_mu, log_coupling_coefficient,
            subsurface_temperature_ratio, and log_lambda_T, in that order.
            Each degree axis includes degree zero. The final axis contains
            real cosine hemisphere coefficients ordered by degree n and
            order m, with 0 <= m <= n <= L and
            B = (L + 1) * (L + 2) / 2.

            Separate datasets with the five parameter names store their
            physical sampling grids. Their minimum and maximum define
            the coordinate maps to [-1, 1]; their lengths need not match
            the polynomial degree axes. opening_angle is in radians,
            solar_mu is dimensionless, and log_coupling_coefficient is
            log10(Gamma * sqrt(omega/2)
            / (emissivity * SIGMA_SB * T_ss**3)).
            subsurface_temperature_ratio is u_b = T_b / T_ss in [0, 1].
            log_lambda_T is log10(wavelength * T_ss), with wavelengths
            in meters and T_ss in kelvin.

            database.parameter_basis is legendre, database.quantity is
            projected_beaming_factor, and database.axes lists those five
            names followed by coefficients. The angular response is
            g = mu_obs * beaming_factor, normalized to hemisphere integral
            pi. Its constant angular mode is sqrt(pi/2). File attributes
            record the fixed albedo, emissivity, and sampling settings.
            Earlier files must be regenerated with
            scripts/build_thermal_coefficients.py.

    Returns:
        Callable:
            A function of solar_mu, observer_mu, relative_azimuth,
            coupling_coefficient, subsurface_temperature_ratio, wavelength,
            and subsolar_temperature. Its output has the broadcast facet
            and time axes followed by the shared wavelength axis.
    """

    axis_names = (
        'opening_angle', 'solar_mu', 'log_coupling_coefficient',
        'subsurface_temperature_ratio', 'log_lambda_T',
    )
    grid, axes = _read_legendre_coefficients(
        srcfile, axis_names, 'projected_beaming_factor',
    )
    source = (str(srcfile), _coefficient_fingerprint(grid, axes))
    n, m = _hemispherical_indices(_hemispherical_degree(grid.shape[-1]))
    angle_in_grid = np.min(axes[0]) <= opening_angle <= np.max(axes[0])
    if angle_in_grid:
        weights = legvander(
            _legendre_coordinate(opening_angle, axes[0]), grid.shape[0] - 1,
        ).ravel()
        grid = np.tensordot(weights, grid, axes=(0, 0))

    def _projected_beaming_factor(
        solar_mu: float | NDArray,
        observer_mu: float | NDArray,
        relative_azimuth: float | NDArray,
        coupling_coefficient: NDArray,
        subsurface_temperature_ratio: NDArray,
        wavelength: float | NDArray,
        subsolar_temperature: float,
    ) -> NDArray:
        """Return the projected crater beaming pattern.

        Arguments:
            solar_mu (float | NDArray):
                Solar incidence cosines with a leading facet axis.
            observer_mu (float | NDArray):
                Emergence cosines, broadcast with solar_mu.
            relative_azimuth (float | NDArray):
                Signed relative azimuths in radians.
            coupling_coefficient (NDArray):
                Positive crater bath-coupling coefficients, with shape
                (N,) or (N, T), evaluated in log10 space.
            subsurface_temperature_ratio (NDArray):
                Bath temperatures divided by the common T_ss, with
                shape (N,) or (N, T). Scalars are also accepted. Values
                above the upper fit bound use the endpoint response.
            wavelength (float | NDArray):
                Shared wavelengths in meters, with shape (L,).
                A scalar is evaluated as one wavelength.
            subsolar_temperature (float):
                Common positive subsolar reference temperature in kelvin.

        Returns:
            NDArray:
                Dimensionless g with the broadcast direction and parameter
                shape followed by L wavelengths. For solar_mu < 0,
                returns max(observer_mu, 0) at positive wavelengths and
                temperatures. Daytime contributions are zero for hidden
                directions and parameters outside the coefficient domain,
                except for bath ratios clipped to their upper bound.
        """

        (
            solar_mu, observer_mu, relative_azimuth,
            coupling_coefficient, subsurface_temperature_ratio,
        ) = _broadcast_beaming_inputs(
            solar_mu, observer_mu, relative_azimuth,
            coupling_coefficient, subsurface_temperature_ratio,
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
        subsurface_temperature_ratio = np.minimum(
            subsurface_temperature_ratio, np.max(axes[3]),
        )
        log_coupling = np.zeros_like(coupling_coefficient, dtype=np.float64)
        np.log10(
            coupling_coefficient, out=log_coupling,
            where=coupling_coefficient > 0.0,
        )
        active = (
            angle_in_grid & (observer_mu >= 0.0) & (solar_mu >= 0.0)
            & (solar_mu >= np.min(axes[1]))
            & (solar_mu <= np.max(axes[1]))
            & (coupling_coefficient > 0.0)
            & (log_coupling >= np.min(axes[2]))
            & (log_coupling <= np.max(axes[2]))
            & (subsurface_temperature_ratio >= np.min(axes[3]))
            & (subsurface_temperature_ratio <= np.max(axes[3]))
        )
        if not np.any(active):
            return result

        lambda_T = wavelength * subsolar_temperature
        log_lambda_T = np.zeros_like(lambda_T, dtype=np.float64)
        np.log10(lambda_T, out=log_lambda_T, where=lambda_T > 0.0)
        spectral_active = (
            (lambda_T > 0.0) & (log_lambda_T >= np.min(axes[4]))
            & (log_lambda_T <= np.max(axes[4]))
        )
        if not np.any(spectral_active):
            return result

        # Shared wavelengths are contracted before facet-specific parameters.
        spectral_basis = legvander(
            _legendre_coordinate(log_lambda_T[spectral_active], axes[4]),
            grid.shape[3] - 1,
        )
        coefficients = np.tensordot(grid, spectral_basis, axes=(3, 1))
        coefficients = np.moveaxis(coefficients, -1, -2)
        parameter_basis = [
            legvander(_legendre_coordinate(values[active], axis), degree - 1)
            for values, axis, degree in zip(
                (solar_mu, log_coupling, subsurface_temperature_ratio),
                axes[1:4], grid.shape[:3],
            )
        ]
        features = (
            parameter_basis[0][:, :, np.newaxis, np.newaxis]
            * parameter_basis[1][:, np.newaxis, :, np.newaxis]
            * parameter_basis[2][:, np.newaxis, np.newaxis, :]
        ).reshape(np.count_nonzero(active), -1)
        coeff = features @ coefficients.reshape(features.shape[1], -1)
        coeff = coeff.reshape(features.shape[0], spectral_basis.shape[0], -1)
        basis = hemispherical_basis(
            n, m, observer_mu[active], relative_azimuth[active],
        )
        values = np.zeros((features.shape[0], wavelength.size))
        values[:, spectral_active] = np.einsum('plb,pb->pl', coeff, basis)
        result[active] = values
        return result

    _projected_beaming_factor._coefficient_source = source
    return _projected_beaming_factor


def _read_legendre_coefficients(
    srcfile: str, axis_names: tuple[str, ...], quantity: str,
) -> tuple[NDArray, tuple[NDArray, ...]]:
    """Load a tensor Legendre expansion and its physical parameter domains.

    Arguments:
        srcfile (str):
            HDF5 filename in neastris.material/data.
        axis_names (tuple[str, ...]):
            Ordered names of the physical sampling grids.
        quantity (str):
            Required angular-response quantity recorded by the file.

    Returns:
        tuple[NDArray, tuple[NDArray, ...]]:
            Legendre coefficients, followed by the physical sampling grids.
    """

    resource = files('neastris.material').joinpath('data', srcfile)
    with as_file(resource) as path:
        with h5py.File(path, 'r') as fp:
            data = fp['database']
            if data.ndim != len(axis_names) + 1:
                raise ValueError(
                    'database must have shape (degree axes..., B).',
                )
            if tuple(data.attrs.get('axes', ())) != (
                *axis_names, 'coefficients',
            ):
                raise ValueError(f'database axes must be {axis_names}.')
            if (
                fp.attrs.get('format_version') != 3
                or data.attrs.get('parameter_basis') != 'legendre'
                or data.attrs.get('quantity') != quantity
            ):
                raise ValueError(
                    'coefficients must use Legendre format_version 3; '
                    'regenerate the coefficient file with its build script',
                )
            coefficients = data[...]
            axes = tuple(fp[name][...] for name in axis_names)
    for axis in axes:
        if (
            axis.ndim != 1 or axis.size < 2
            or not np.all(np.isfinite(axis))
            or not (np.all(np.diff(axis) > 0) or np.all(np.diff(axis) < 0))
        ):
            raise ValueError('coefficient grids must be strictly monotonic')
    return coefficients, axes


def _compile_shadowing_factor(
    opening_angle: float,
    emissivity: float,
    srcfile: str = _SHADOWING_FACTOR_GRID,
) -> Callable[[NDArray, NDArray, NDArray], NDArray]:
    """Compile crater reflection from a three-dimensional Legendre expansion.

    Arguments:
        opening_angle (float):
            Fixed crater opening half-angle in radians.
        emissivity (float):
            Fixed intrinsic wall emissivity. The model assumes
            albedo = 1 - emissivity.
        srcfile (str):
            HDF5 filename in neastris.material/data, with format_version 3.
            The database dataset has shape (Dg, De, Ds, B), containing
            Legendre coefficients for opening_angle, emissivity, solar_mu,
            and then the real cosine hemisphere modes. Dg, De, and Ds
            count polynomial degrees, including degree zero. The physical
            sampling grids are stored in datasets named opening_angle,
            emissivity, and solar_mu. Their minimum and maximum define the
            map to [-1, 1]; their lengths need not match the degree axes.

            database.parameter_basis is legendre, and database.axes lists
            those three parameter names followed by coefficients.
            database.quantity is patterned_direct_reflection. The B modes
            are ordered by degree n and order m, with 0 <= m <= n <= L
            and B = (L + 1) * (L + 2) / 2. They represent coefficients
            F_nm in observer_mu * R_direct = p_gamma * sum(F_nm * H_nm).
            The pattern is p_gamma = sqrt(cos(gamma)**2
            + sin(gamma)**2 * h**2), where h is the common illuminated,
            visible wall-area fraction for a hemispherical crater.
            Multiple scattering is added analytically as
            a*S*(1-S)/(1-a*S), with a = 1 - emissivity and
            S = sin(opening_angle/2)**2. Earlier files must be regenerated
            with scripts/build_shadowing_coefficients.py.

    Returns:
        Callable:
            A function of solar_mu, observer_mu, and relative_azimuth,
            returning nonnegative crater-to-flat Lambert reflection
            ratios with the broadcast direction shape.
    """

    axis_names = ('opening_angle', 'emissivity', 'solar_mu')
    grid, axes = _read_legendre_coefficients(
        srcfile, axis_names, 'patterned_direct_reflection',
    )
    source = (str(srcfile), _coefficient_fingerprint(grid, axes))
    parameters_in_grid = all(
        np.min(axis) <= value <= np.max(axis)
        for axis, value in zip(axes[:2], (opening_angle, emissivity))
    )
    solar_min, solar_max = np.min(axes[2]), np.max(axes[2])
    multiple_scattering = 0.0
    n, m = _hemispherical_indices(_hemispherical_degree(grid.shape[-1]))
    if parameters_in_grid:
        s = np.sin(opening_angle / 2.0) ** 2
        albedo = 1.0 - emissivity
        multiple_scattering = albedo * s * (1.0 - s) / (1.0 - albedo * s)
        for value, axis in zip((opening_angle, emissivity), axes[:2]):
            weights = legvander(
                _legendre_coordinate(value, axis), grid.shape[0] - 1,
            ).ravel()
            grid = np.tensordot(weights, grid, axes=(0, 0))

    def _shadowing_factor(
        solar_mu: float | NDArray,
        observer_mu: float | NDArray,
        relative_azimuth: float | NDArray,
    ) -> NDArray:
        """Return the crater-to-flat Lambert reflection ratio.

        Arguments:
            solar_mu (float | NDArray):
                Solar incidence cosines in [-1, 1].
            observer_mu (float | NDArray):
                Emergence cosines in [-1, 1].
            relative_azimuth (float | NDArray):
                Signed relative azimuths in radians. All inputs broadcast.

        Returns:
            NDArray:
                Nonnegative reflection ratios with the broadcast shape.
                Scalars retain a length-one axis. Zero for hidden or
                unilluminated apertures and parameters outside the fit
                domain. Direct reflection is clipped before adding the
                analytic multiple-scattering term; values above one remain.
        """

        solar_mu, observer_mu, relative_azimuth = np.broadcast_arrays(
            np.atleast_1d(solar_mu),
            np.atleast_1d(observer_mu),
            np.atleast_1d(relative_azimuth),
        )
        result = np.zeros(solar_mu.shape)
        active = (
            (solar_mu > 0.0) & (observer_mu > 0.0)
            & (solar_mu >= solar_min) & (solar_mu <= solar_max)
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
            coefficients = legval(
                _legendre_coordinate(solar[contributing], axes[2]), grid,
            ).T
            basis = hemispherical_basis(
                n, m, observer[contributing], azimuth[contributing],
            )
            direct[contributing] = (
                pattern[contributing] / observer[contributing]
                * np.maximum(np.einsum('pb,pb->p', coefficients, basis), 0.0)
            )
        result[active] = multiple_scattering + direct
        return result

    _shadowing_factor._coefficient_source = source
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
        coupling_coefficient: NDArray,
        subsurface_temperature_ratio: NDArray,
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
            coupling_coefficient (NDArray):
                Dimensionless crater coupling coefficients with shape
                (N,) or (N, T), for each facet or facet and sampling time.
                The smooth-surface angular pattern is independent of
                their values.
            subsurface_temperature_ratio (NDArray):
                Bath-to-subsolar temperature ratios with shape (N,) or
                (N, T). The smooth pattern is independent of their values.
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

        _, observer_mu, _, _, _ = _broadcast_beaming_inputs(
            solar_mu,
            observer_mu,
            relative_azimuth,
            coupling_coefficient,
            subsurface_temperature_ratio,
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
            Positive dimensionless parameter eta in the applied bath-coupling
            coefficient (Gamma / eta) * sqrt(omega / 2)
            / (emissivity * SIGMA_SB * T_ss**3). Larger values weaken
            conduction and increase crater temperature contrasts.
            Defaults to 0.5. All arguments are keyword-only.
    """

    opening_angle: float = 0.0
    covering_factor: float = 0.0
    beaming_strength: float = 0.5
    _projected_beaming_factor: (
        Callable[
            [NDArray, NDArray, NDArray, NDArray, NDArray, NDArray, float],
            NDArray,
        ]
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
                Common subsolar reference temperature in kelvin,
                setting the crater coupling and wavelength scales. The
                crater bath ratio is temperature / subsolar_temperature
                at each facet and sampling time.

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
        coupling_coefficient = np.divide(
            self.thermal_inertia * np.sqrt(angular_frequency / 2.0),
            self.emissivity * SIGMA_SB * subsolar_temperature**3,
            out=np.zeros_like(temperature),
            where=(temperature > 0.0) & (subsolar_temperature > 0.0),
        )
        subsurface_temperature_ratio = np.divide(
            temperature, subsolar_temperature,
            out=np.zeros_like(temperature), where=subsolar_temperature > 0.0,
        )
        beaming = self.projected_beaming_factor(
            solar_mu,
            observer_mu,
            relative_azimuth,
            coupling_coefficient,
            subsurface_temperature_ratio,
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
        coupling_coefficient: NDArray,
        subsurface_temperature_ratio: NDArray,
        wavelength: NDArray,
        subsolar_temperature: float,
    ) -> NDArray:
        """Return area-weighted smooth and crater projected beaming factors.

        The result is (1 - covering_factor) * max(observer_mu, 0)
        + covering_factor * crater_projected_beaming_factor. If either
        opening_angle or covering_factor is zero, the surface is smooth.
        For solar_mu < 0, the crater angular pattern is also smooth.
        The coefficient passed to the crater evaluator is
        coupling_coefficient / beaming_strength.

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
            coupling_coefficient (NDArray):
                Dimensionless crater coupling coefficients
                Gamma * sqrt(omega / 2) / (emissivity * SIGMA_SB * T_ss**3),
                with shape (N,) or (N, T). T_ss is the common subsolar
                reference temperature. Nonpositive values suppress the
                daytime crater contribution.
            subsurface_temperature_ratio (NDArray):
                Bath-to-subsolar temperature ratios with shape (N,) or
                (N, T), taken from the smooth-facet surface temperature.
                Values above the upper fit bound use the endpoint
                response. Values below the fit domain suppress the
                daytime crater contribution.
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
            coupling_coefficient,
            subsurface_temperature_ratio,
        ) = _broadcast_beaming_inputs(
            solar_mu,
            observer_mu,
            relative_azimuth,
            coupling_coefficient,
            subsurface_temperature_ratio,
        )
        smooth = np.maximum(observer_mu, 0.0)[..., np.newaxis]
        if self._projected_beaming_factor is None:
            return smooth

        crater = self._projected_beaming_factor(
            solar_mu,
            observer_mu,
            relative_azimuth,
            coupling_coefficient / self.beaming_strength,
            subsurface_temperature_ratio,
            wavelength,
            subsolar_temperature,
        )

        return (
            1.0 - self.covering_factor
        ) * smooth + self.covering_factor * crater


def _crater_coefficient_sources(
    material: CraterSurface,
) -> tuple[tuple[str, str], ...]:
    """Identify the coefficient tables used by the active crater factors."""

    if material.opening_angle == 0.0 or material.covering_factor == 0.0:
        return ()

    sources = []
    for factor in (
        material._projected_beaming_factor,
        material._shadowing_factor,
    ):
        source = getattr(factor, '_coefficient_source', None)
        if not isinstance(source, tuple):
            raise ValueError('unknown source for active crater coefficients')
        sources.append(source)
    return tuple(sources)
