#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Physical constants in SI units."""

import numpy as np

__all__ = [
    'PLANCK_CONSTANT',
    'SPEED_OF_LIGHT',
    'BOLTZMANN_CONSTANT',
    'SIGMA_SB',
    'SOLAR_CONSTANT',
]

PLANCK_CONSTANT = np.array(6.62607015e-34)  # J·s
PLANCK_CONSTANT.setflags(write=False)
SPEED_OF_LIGHT = np.array(2.99792458e8)  # m/s
SPEED_OF_LIGHT.setflags(write=False)
BOLTZMANN_CONSTANT = np.array(1.380649e-23)  # J/K
BOLTZMANN_CONSTANT.setflags(write=False)
SIGMA_SB = np.array(5.670374419e-8)  # W/(m²·K⁴)
SIGMA_SB.setflags(write=False)
SOLAR_CONSTANT = np.array(1361.1664)  # W/m² at 1 au
SOLAR_CONSTANT.setflags(write=False)
