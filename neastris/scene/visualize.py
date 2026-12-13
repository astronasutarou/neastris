#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Scene polygon visualization."""

from __future__ import annotations

from typing import TYPE_CHECKING

from matplotlib.cbook import normalize_kwargs
from matplotlib.colors import Normalize
from matplotlib.pyplot import get_cmap
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import numpy as np

if TYPE_CHECKING:
    from .base import BaseScene

__all__ = ['make_patches']


def make_patches(
    scene: BaseScene,
    t: float = 0.0,
    mode: str = 'normal',
    cmap: str = 'inferno',
    wavelength: float = 5.0,
    percentile: tuple[float, float] = (0.0, 98.0),
    norm: Normalize | None = None,
    **options,
) -> Poly3DCollection:
    """Return colored facet polygons in the external coordinate frame.

    In normal mode, RGB channels encode external-frame unit normal
    components n as 1 / (1 + exp(-n)). Scalar modes use linear
    normalization with the specified percentile limits unless a Matplotlib
    normalization object is supplied. Radiation modes color
    facets by radiance per unit visible projected area; facets with zero
    visible projected area receive a value of zero.

    Arguments:
        scene (BaseScene):
            Scene whose facet geometry and physical quantities are evaluated.
        t (float):
            Finite scalar time in seconds from the initial model
            geometry. Negative times rotate in the opposite direction.
            Defaults to 0.0.
        mode (str):
            Face color quantity. Following options are available:

            - Surface normal: unit normal in the external frame.
              [normal]
            - Surface temperature: temperature at zero depth in kelvin.
              [temp, temperature]
            - Solar heating factor: visible fraction times the positive
              solar-incidence cosine.
              [solar, irradiation, lambert]
            - Observer projection factor: visible fraction times the
              positive observer-incidence cosine.
              [observer, visibility]
            - Thermal spectral radiance: thermal emission toward the
              observer per unit projected area, solid angle, and wavelength,
              in W/(m²·sr·μm), including surface angular effects.
              [thermal, radiance]
            - Reflected radiance: reflected sunlight toward the observer
              per unit projected area and solid angle, in W/(m²·sr),
              integrated over wavelength.
              [visible, reflected]

            Defaults to 'normal'.
        cmap (str):
            Matplotlib colormap name for scalar modes. Ignored for
            'normal'. Defaults to 'inferno'.
        wavelength (float):
            Wavelength in micrometers, used only by 'thermal' and
            'radiance'. Defaults to 5.0.
        percentile (tuple[float, float]):
            Lower and upper percentiles used to fill unspecified scalar
            color limits. Defaults to (0.0, 98.0).
        norm (Normalize or None):
            Matplotlib normalization object for scalar modes, such as
            Normalize, LogNorm, or AsinhNorm. Unspecified limits use the
            percentile limits. If None, use linear normalization.
            Supply explicit color limits through
            this object. Ignored for 'normal'. Defaults to None.
        **options:
            Additional Poly3DCollection keyword arguments, including
            Matplotlib property aliases. Edge color defaults to
            'black' and linewidth to 0.0. Face color defaults to
            the selected mode and can be overridden.

    Returns:
        Poly3DCollection:
            A Matplotlib 3D polygon collection with one polygon per
            facet, in facet order, using external-frame coordinates
            after model spin and placement according to the Scene pole.
            Scalar modes support direct use with Figure.colorbar unless
            face colors are explicitly overridden.
    """

    vtx = scene.vertices(t)
    values = None

    if mode == 'normal':
        nmr = scene.normals(t)
        fc = 1 / (1 + np.exp(-nmr))
    elif mode in ('temp', 'temperature'):
        values = scene.surface_temperature(t)
    elif mode in ('solar', 'irradiation', 'lambert'):
        values = scene.thermal_input_factor(t)
    elif mode in ('observer', 'visibility'):
        values = scene.observer_visibility(t)
    elif mode in ('thermal', 'radiance'):
        ax = scene.projected_area(t)
        values = np.divide(
            scene.thermal_intensity(t, wavelength * 1e-6)[:, 0],
            ax,
            out=np.zeros_like(ax),
            where=ax != 0,
        )
    elif mode in ('visible', 'reflected'):
        ax = scene.projected_area(t)
        values = np.divide(
            scene.reflected_intensity(t),
            ax,
            out=np.zeros_like(ax),
            where=ax != 0,
        )
    else:
        raise ValueError(f'Unsupported mode: {mode}')

    options = normalize_kwargs(options, Poly3DCollection)
    mapping = {}
    if values is not None:
        values = np.asarray(values).ravel()
        lower, upper = np.percentile(values, percentile)
        if norm is None:
            norm = Normalize()
        norm.autoscale_None([lower, upper])
        fc = get_cmap(cmap)(norm(values))
        mapping = {'norm': norm, 'cmap': cmap}

    explicit_colors = 'facecolor' in options or 'color' in options
    patches = Poly3DCollection(
        vtx,
        facecolors=options.pop('facecolor', fc),
        edgecolors=options.pop('edgecolor', 'black'),
        linewidths=options.pop('linewidth', 0.0),
        **mapping,
        **options,
    )
    if values is not None and not explicit_colors:
        patches.set_array(values)
    return patches
