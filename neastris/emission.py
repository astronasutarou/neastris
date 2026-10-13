#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Planck spectral radiance per micrometer of wavelength."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

__all__ = [
    'Blackbody',
]

_PLANCK_CONSTANT = np.array(6.62607015e-34)  # in J·s
_PLANCK_CONSTANT.setflags(write=False)
_SPEED_OF_LIGHT = np.array(2.99792458e8)  # in m/s
_SPEED_OF_LIGHT.setflags(write=False)
_BOLTZMANN_CONSTANT = np.array(1.380649e-23)  # in J/K
_BOLTZMANN_CONSTANT.setflags(write=False)


@dataclass
class Blackbody:
    """Planck radiation evaluated for a temperature array.

    Arguments:
        temperature (NDArray):
            Temperatures in kelvin. The array must broadcast with the
            wavelengths, for example shape (N, T, 1) for N facets and T
            times. Nonpositive temperatures produce zero radiance.
    """

    temperature: NDArray

    def radiance(self, wavelength: NDArray) -> NDArray:
        """Calculate the blackbody radiance for the given wavelength.

        Nonpositive temperatures produce exactly zero radiance.

        Arguments:
            wavelength (NDArray):
                Positive wavelengths in meters, as a one-dimensional
                array. Scalar input represents one wavelength.

        Returns:
            NDArray:
                Blackbody spectral radiance in W/(sr·m²·μm). Temperatures
                of shape (N, T, 1) and L wavelengths give shape (N, T, L).
                A scalar temperature gives shape (1, L).
        """

        temperature = np.maximum(
            np.asarray(self.temperature, dtype=np.float64), 0.0
        )
        wavelength = np.atleast_1d(np.asarray(wavelength, dtype=np.float64))[
            np.newaxis, :
        ]
        temperature, wavelength = np.broadcast_arrays(temperature, wavelength)
        radiance = np.zeros(temperature.shape, dtype=np.float64)
        # Include NaNs in the calculation so they propagate to the output.
        active = temperature != 0.0
        temperature = temperature[active]
        wavelength = wavelength[active]
        with np.errstate(over='ignore', under='ignore'):
            exponent = (
                _PLANCK_CONSTANT
                * _SPEED_OF_LIGHT
                / _BOLTZMANN_CONSTANT
                / wavelength
                / temperature
            )
            # 1 / (exp(x) - 1), stable for both small and large x.
            planck_factor = np.exp(-exponent) / (-np.expm1(-exponent))
            radiance[active] = (
                (2 * _PLANCK_CONSTANT * _SPEED_OF_LIGHT**2)
                / wavelength**5
                * planck_factor
                * 1e-6
            )  # Convert from per meter to per micrometer
        return radiance

    def __call__(self, wavelength: NDArray) -> NDArray:
        """Evaluate radiance with the same inputs as the radiance method.

        Arguments:
            wavelength (NDArray):
                Positive wavelengths in meters. Scalar input represents
                one wavelength.

        Returns:
            NDArray:
                Blackbody spectral radiance in W/(sr·m²·μm), with the
                same broadcast shape as radiance(wavelength).
        """

        return self.radiance(wavelength)
