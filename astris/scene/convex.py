#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Analytic illumination of convex asteroid models."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .base import BaseScene
from .fourier import _mu_fourier_coefficients

__all__ = ['ConvexScene']


@dataclass(frozen=True, eq=False)
class ConvexScene(BaseScene):
    """Immutable scene with analytic illumination for a convex body.

    Facets are assumed to have no mutual occultation. Heating uses the
    Fourier series of max(solar_mu, 0), with harmonic k taking k times
    the fundamental phase. Arguments are the same as BaseScene.
    """

    _thermal_input_coefficients: NDArray = field(init=False, repr=False)
    _thermal_input_phase: NDArray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Initialize placement, convex illumination, and thermal response."""

        super().__post_init__()
        amplitude, phase, offset = self._solar_mu()
        coefficients = _mu_fourier_coefficients(
            self.expansion_order, amplitude, offset
        )
        coefficients.setflags(write=False)
        phase.setflags(write=False)
        object.__setattr__(self, '_thermal_input_coefficients', coefficients)
        object.__setattr__(self, '_thermal_input_phase', phase)
        self._thermal_response_parameters()

    def _solar_mu(self) -> tuple[NDArray, NDArray, NDArray]:
        """Return amplitude, phase, and offset for signed solar incidence.

        The signed incidence cosine is
        amplitude * cos(body.angular_frequency * t - phase) + offset.
        The offset is the model normal's z component times pole_vector[0].

        Returns:
            tuple[NDArray, NDArray, NDArray]:
                Arrays with shape (N,), in facet order. Amplitudes are
                nonnegative, phases are radians, and offsets are
                dimensionless. Zero amplitude has phase zero.
        """

        cos_coeff, sin_coeff, offset = self._incidence_coefficients(
            self.sun_direction
        )
        amplitude = np.hypot(cos_coeff, sin_coeff)
        phase = np.where(
            amplitude == 0.0, 0.0, np.arctan2(sin_coeff, cos_coeff)
        )
        return amplitude, phase, offset

    def _fourier_parameters(self) -> tuple[NDArray, NDArray]:
        """Return solar-heating coefficients and fundamental phases.

        Harmonic k uses k * phase; the constant term is coeff[:, 0] / 2.

        Returns:
            tuple[NDArray, NDArray]:
                Read-only coefficients with shape (N, expansion_order + 1)
                and fundamental phases with shape (N,), in facet order.
                Coefficients are dimensionless and phases are radians.
        """

        return self._thermal_input_coefficients, self._thermal_input_phase

    def _harmonic_parameters(self, order: int) -> tuple[NDArray, NDArray]:
        """Return the coefficient and phase of one solar-heating harmonic.

        Arguments:
            order (int):
                Harmonic order in [0, expansion_order].

        Returns:
            tuple[NDArray, NDArray]:
                Dimensionless coefficients and phases in radians, each
                with shape (N,). Phase is order times the fundamental
                phase; order zero has constant contribution a_0 / 2.
        """

        return (
            self._thermal_input_coefficients[:, order],
            order * self._thermal_input_phase,
        )

    def _observer_visibility(self, t: float | NDArray) -> NDArray:
        """Return observer projection factors for unoccluded convex facets.

        Arguments:
            t (float or NDArray):
                Finite sampling times in seconds as a scalar or
                one-dimensional array, measured from the initial geometry.
                Scalar input is evaluated as one sampling time.

        Returns:
            NDArray:
                Positive observer incidence cosines with shape (N, T)
                for T sampling times, in facet and time order. Facets
                pointing away from the observer contribute zero.
                Scalar input gives shape (N, 1).
        """

        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        if t.ndim != 1 or not np.all(np.isfinite(t)):
            raise ValueError(
                't must be a finite scalar or one-dimensional array'
            )
        return np.maximum(self.observer_mu(t), 0.0)
