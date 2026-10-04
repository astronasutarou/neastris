#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""File description"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


PLANCK_CONSTANT = 6.62607015e-34  # in J·s
SPEED_OF_LIGHT = 2.99792458e8  # in m/s
BOLTZMANN_CONSTANT = 1.380649e-23  # in J/K


@dataclass
class Blackbody:
    """Blackbody radiation."""

    temperature: NDArray

    def radiance(self, wavelength: NDArray) -> NDArray:
        """Calculate the blackbody radiance for the given wavelength.

        Arguments:
            wavelength (NDArray):
                Wavelength of evaluation in meters.

        Returns:
            NDArray:
                Blackbody radiance at the given wavelength in W/sr/m²/μm.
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
        return self.radiance(wavelength)
