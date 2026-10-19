"""Analytic reference for the crater's uniform multiple-scattering term."""

import numpy as np


def multiple_scattering(angle, emissivity):
    """Evaluate the analytic uniform-reflection contribution."""

    s = np.sin(angle / 2.0) ** 2
    albedo = 1.0 - emissivity
    return albedo * s * (1.0 - s) / (1.0 - albedo * s)
