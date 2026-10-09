#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Concrete surface materials combining thermal properties and BRDFs."""

from dataclasses import dataclass

from .base import BaseMaterial
from .brdf import LambertBRDF, LommelSeeligerBRDF, LSLBRDF

__all__ = ['LambertMaterial', 'LommelSeeligerMaterial', 'LSLMaterial']


@dataclass(frozen=True)
class LambertMaterial(LambertBRDF, BaseMaterial):
    """Surface material with a constant Lambert BRDF of albedo / pi.

    Thermal properties and constructor arguments follow BaseMaterial.
    """

    pass


@dataclass(frozen=True)
class LommelSeeligerMaterial(LommelSeeligerBRDF, BaseMaterial):
    """Surface material with a normalized Lommel-Seeliger reflection law.

    Other constructor arguments follow BaseMaterial. The LS coefficient
    is albedo / C, where C = 2 * (1 - ln(2)) / 3. It is a normalization
    coefficient and can exceed one.

    Arguments:
        albedo (float):
            Hemispherical–hemispherical reflectance in [0, 1).
            Defaults to 0.3. Values above 2 * C emit UserWarning because
            directional–hemispherical reflectance can exceed one.
    """

    pass


@dataclass(frozen=True)
class LSLMaterial(LSLBRDF, BaseMaterial):
    """Surface material mixing Lambert and Lommel-Seeliger reflection.

    Both components have hemispherical–hemispherical reflectance equal
    to albedo. Other constructor arguments follow BaseMaterial.

    Arguments:
        albedo (float):
            Hemispherical–hemispherical reflectance. Defaults to 0.3.
            Must lie in [0, 1). Values above
            1 / (f + (1 - f) / (2 * C)) emit UserWarning because
            directional–hemispherical reflectance can exceed one.
            Here f is lambert_fraction and C = 2 * (1 - ln(2)) / 3.
        lambert_fraction (float):
            Weight of the normalized Lambert BRDF in [0, 1]. The
            normalized Lommel-Seeliger weight is 1 - lambert_fraction.
            Defaults to 0.1.
    """

    pass
