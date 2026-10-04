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

PLANCK_CONSTANT = 6.62607015e-34  # in J·s
SPEED_OF_LIGHT = 2.99792458e8  # in m/s
BOLTZMANN_CONSTANT = 1.380649e-23  # in J/K


@dataclass
class Blackbody:
    """Planck radiation evaluated for a temperature array.

    Arguments:
        temperature (NDArray):
            Temperatures in kelvin. The array must broadcast with the
            wavelength array used by radiance. To evaluate independent
            temperatures and wavelengths, use a trailing singleton axis,
            for example a temperature shape of (N, T, 1).
    """

    temperature: NDArray

    def radiance(self, wavelength: NDArray) -> NDArray:
        """Calculate the blackbody radiance for the given wavelength.

        Arguments:
            wavelength (NDArray):
                Wavelengths in meters, normally as a one-dimensional
                array. Scalar input is expanded to a one-element array.
                A leading singleton axis is added before broadcasting
                against the temperature array.

        Returns:
            NDArray:
                Blackbody spectral radiance in W/(sr·m²·μm). The result
                has the broadcast shape of temperature and
                np.atleast_1d(wavelength)[np.newaxis, :]. For temperatures
                of shape (N, T, 1) and L wavelengths, this is (N, T, L).
        """

        temperature = self.temperature
        wavelength = np.atleast_1d(wavelength)[np.newaxis, :]

        exponent = (PLANCK_CONSTANT * SPEED_OF_LIGHT) / (
            wavelength * BOLTZMANN_CONSTANT * temperature
        )
        return (
            (2 * PLANCK_CONSTANT * SPEED_OF_LIGHT**2)
            / (wavelength**5 * (np.exp(exponent) - 1))
            * 1e-6
        )  # Convert from per meter to per micrometer

    def __call__(self, wavelength: NDArray) -> NDArray:
        """Evaluate radiance with the same inputs as the radiance method.

        Arguments:
            wavelength (NDArray):
                Wavelengths in meters. Scalar input is expanded to a
                one-element array; values broadcast with temperature.

        Returns:
            NDArray:
                Blackbody spectral radiance in W/(sr·m²·μm), with the
                same broadcast shape as radiance(wavelength).
        """
        return self.radiance(wavelength)
