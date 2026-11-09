#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Scene polygon visualization."""

from __future__ import annotations

from typing import TYPE_CHECKING

from matplotlib.cbook import normalize_kwargs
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
    percentile: tuple[float, float] = (2.0, 98.0),
    scale: str = 'linear',
    **options,
) -> Poly3DCollection:
    """Return colored facet polygons in the external coordinate frame.

    In normal mode, RGB channels encode external-frame unit normal
    components n as 1 / (1 + exp(-n)). Scalar modes use the specified
    percentiles across facets at time t as color limits. Temperature
    modes also accept explicit limits through vmin and vmax.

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
            - Isotropic spectral radiance: direction-independent thermal
              emission per unit area, solid angle, and wavelength.
              [thermal, radiance]
            - Spectral radiant intensity: directional thermal radiance
              times the visible projected area.
              [intensity]
            - Reflected radiant intensity: reflected solar power per
              unit solid angle, integrated over wavelength.
              [visible, reflected]

            Defaults to 'normal'.
        cmap (str):
            Matplotlib colormap name for scalar modes. Ignored for
            'normal'. Defaults to 'inferno'.
        wavelength (float):
            Wavelength in micrometers, used only by 'thermal',
            'radiance', and 'intensity'. Defaults to 5.0.
        percentile (tuple[float, float]):
            Lower and upper percentiles for scalar color limits.
            Defaults to (2.0, 98.0).
        scale (str):
            Sclale of the color mapping funtion.
            'linear', 'log', and 'asinh' are available.
        **options:
            vmin and vmax override the lower and upper color limits
            for 'temp' and 'temperature', in kelvin. They are ignored
            for other modes.
            Additional Poly3DCollection keyword arguments, including
            Matplotlib property aliases. Edge color defaults to
            'black' and linewidth to 0.0. Face color defaults to
            the selected mode and can be overridden.

    Returns:
        Poly3DCollection:
            A Matplotlib 3D polygon collection with one polygon per
            facet, in facet order, using external-frame coordinates
            after model spin and placement according to the Scene pole.
    """

    vtx = scene.vertices(t)

    if scale == 'linear':
        func = lambda x, m, M: (x - m) / (M - m)
    elif scale == 'log':
        func = lambda x, m, M: (
            np.log1p(np.maximum(x - m, 0.0)) / np.log1p(M - m)
        )
    elif scale == 'asinh':
        func = lambda x, m, M: (
            np.asinh(np.maximum(x - m, 0.0)) / np.asinh(M - m)
        )
    else:
        # fallbck to the linear scaling
        func = lambda x, m, M: (x - m) / (M - m)

    if mode == 'normal':
        nmr = scene.normals(t)
        fc = 1 / (1 + np.exp(-nmr))
    elif mode in ('temp', 'temperature'):
        ts = scene.surface_temperature(t)
        tm, tM = np.percentile(ts, percentile)
        tm = options.pop('vmin', tm)
        tM = options.pop('vmax', tM)
        if tM - tm > 0:
            fc = get_cmap(cmap)(func(ts, tm, tM))
        else:
            fc = get_cmap(cmap)(0.5 * np.ones_like(ts))
    elif mode in ('solar', 'irradiation', 'lambert'):
        lx = scene.thermal_input_factor(t)
        lm, lM = np.percentile(lx, percentile)
        lm = options.pop('vmin', lm)
        lM = options.pop('vmax', lM)
        if lM - lm > 0:
            fc = get_cmap(cmap)(func(lx, lm, lM))
        else:
            fc = get_cmap(cmap)(0.5 * np.ones_like(lx))
    elif mode in ('observer', 'visibility'):
        lx = scene.observer_visibility(t)
        lm, lM = np.percentile(lx, percentile)
        lm = options.pop('vmin', lm)
        lM = options.pop('vmax', lM)
        if lM - lm > 0:
            fc = get_cmap(cmap)(func(lx, lm, lM))
        else:
            fc = get_cmap(cmap)(0.5 * np.ones_like(lx))
    elif mode in ('thermal', 'radiance'):
        lx = scene.isotropic_thermal_radiance(t, wavelength * 1e-6)[:, 0]
        lm, lM = np.percentile(lx, percentile)
        lm = options.pop('vmin', lm)
        lM = options.pop('vmax', lM)
        if lM - lm > 0:
            fc = get_cmap(cmap)(func(lx, lm, lM))
        else:
            fc = get_cmap(cmap)(0.5 * np.ones_like(lx))
    elif mode == 'intensity':
        lx = scene.thermal_intensity(t, wavelength * 1e-6)[:, 0]
        lm, lM = np.percentile(lx, percentile)
        lm = options.pop('vmin', lm)
        lM = options.pop('vmax', lM)
        if lM - lm > 0:
            fc = get_cmap(cmap)(func(lx, lm, lM))
        else:
            fc = get_cmap(cmap)(0.5 * np.ones_like(lx))
    elif mode in ('visible', 'reflected'):
        lx = scene.reflected_intensity(t)
        lm, lM = np.percentile(lx, percentile)
        lm = options.pop('vmin', lm)
        lM = options.pop('vmax', lM)
        if lM - lm > 0:
            fc = get_cmap(cmap)(func(lx, lm, lM))
        else:
            fc = get_cmap(cmap)(0.5 * np.ones_like(lx))
    else:
        raise ValueError(f'Unsupported mode: {mode}')

    options = normalize_kwargs(options, Poly3DCollection)
    return Poly3DCollection(
        vtx,
        facecolors=options.pop('facecolor', fc),
        edgecolors=options.pop('edgecolor', 'black'),
        linewidths=options.pop('linewidth', 0.0),
        **options,
    )
