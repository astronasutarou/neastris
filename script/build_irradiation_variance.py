#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fit crater irradiation variance and save Legendre coefficients to HDF5.

Rows follow the opening half-angle grid over [0, pi/2]; columns follow
solar-incidence cosines over [0, 1]. Both grids include their endpoints.
Coordinates x = 2 * opening_angle / pi and y = solar_mu lie in [0, 1].
The least-squares fit uses shifted Legendre products P_i(2*x-1) P_j(2*y-1),
with the same maximum degree in each coordinate.

The output HDF5 file contains the dimensionless coefficients dataset
C[i, j], where i is the opening-angle degree and j the solar-cosine degree.
Its coordinate_mapping attribute gives the standard Legendre arguments
(4 * opening_angle / pi - 1, 2 * solar_mu - 1). The opening_angle and
solar_mu datasets record the fitting grids. File attributes record the
maximum degree, integration sample count, random seed, and package version.

With --dump, standard output contains the sampled matrix, two blank lines,
and the fitted matrix at the same grid points. Values within each row have
one space between them. Wall positions are sampled uniformly in spherical
wall area; variance is the mean squared deviation from the analytic mean.
"""

from argparse import ArgumentParser, ArgumentTypeError
from pathlib import Path
import sys

import h5py
import numpy as np
from numpy.polynomial.legendre import leggrid2d, legvander2d
from numpy.typing import NDArray

from neastris import __version__
from neastris.material.crater import SphericalCrater


def _positive_int(value: str) -> int:
    """Parse a positive grid or sample count."""

    value = int(value)
    if value < 1:
        raise ArgumentTypeError('value must be a positive integer.')
    return value


def _irradiation_variance(
    opening_angle: NDArray,
    solar_mu: NDArray,
    n_sample: int,
    seed: int,
) -> NDArray:
    """Estimate the wall-area variance of direct solar incidence.

    Arguments:
        opening_angle (NDArray):
            One-dimensional grid of crater opening half-angles in radians.
        solar_mu (NDArray):
            One-dimensional grid of solar-incidence cosines.
        n_sample (int):
            Number of uniformly sampled wall positions per grid point.
        seed (int):
            Random seed shared by the grid evaluations.

    Returns:
        NDArray:
            Variances with shape (opening_angle.size, solar_mu.size).
    """

    variance = np.empty((opening_angle.size, solar_mu.size))
    for i, angle in enumerate(opening_angle):
        crater = SphericalCrater(
            solar_mu=0.0,
            opening_angle=angle,
            # Material and thermal parameters do not enter m0.
            albedo=0.0,
            emissivity=1.0,
            coupling_coefficient=1.0,
            subsurface_temperature_ratio=1.0,
        )
        theta, phi = crater._sample(n_sample, seed=seed)
        for j, mu in enumerate(solar_mu):
            crater.solar_mu = mu
            mean = (1 - crater.shape_parameter) * max(mu, 0.0)
            variance[i, j] = np.mean((crater.m0(theta, phi) - mean) ** 2)
    return variance


def _legendre_coefficients(values: NDArray, maximum_degree: int) -> NDArray:
    """Fit a shifted Legendre expansion on the full parameter grid.

    Arguments:
        values (NDArray):
            Values on the uniform opening-angle and solar-cosine grids,
            with shape (Ng, Ns), including both endpoints of each axis.
        maximum_degree (int):
            Maximum polynomial degree in each normalized coordinate.

    Returns:
        NDArray:
            Coefficient matrix with shape (maximum_degree + 1,
            maximum_degree + 1). Rows are opening-angle degrees, and
            columns are solar-incidence-cosine degrees.
    """

    x, y = np.meshgrid(
        np.linspace(0.0, 1.0, values.shape[0]),
        np.linspace(0.0, 1.0, values.shape[1]),
        indexing='ij',
    )
    basis = legvander2d(
        2 * x.ravel() - 1,
        2 * y.ravel() - 1,
        [maximum_degree, maximum_degree],
    )
    coefficients = np.linalg.lstsq(basis, values.ravel(), rcond=None)[0]
    return coefficients.reshape(maximum_degree + 1, maximum_degree + 1)


def main() -> None:
    """Save fitted coefficients and optionally print variance grids."""

    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='output HDF5 filename')
    parser.add_argument(
        '-f',
        '--overwrite',
        action='store_true',
        help='overwrite the output file if it exists',
    )
    parser.add_argument(
        '--dump',
        action='store_true',
        help='print sampled and fitted grids, separated by two blank lines',
    )
    parser.add_argument(
        '--num_opening_angle_grid',
        type=_positive_int,
        default=11,
        help='number of opening-angle grid points',
    )
    parser.add_argument(
        '--num_solar_mu_grid',
        type=_positive_int,
        default=11,
        help='number of solar-incidence-cosine grid points',
    )
    parser.add_argument(
        '-n',
        '--maximum_degree',
        type=int,
        default=4,
        help='maximum Legendre degree in each coordinate',
    )
    parser.add_argument(
        '-N',
        '--num_integration_sample',
        type=_positive_int,
        default=100000,
        help='number of uniformly sampled wall positions',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='seed of the default random number generator',
    )
    args = parser.parse_args()
    if args.maximum_degree < 0:
        parser.error('maximum_degree must be nonnegative.')
    if args.maximum_degree >= min(
        args.num_opening_angle_grid, args.num_solar_mu_grid
    ):
        parser.error('maximum_degree must be smaller than each grid size.')
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f'Output file already exists: {args.output}')
    opening_angle = np.linspace(
        0.0, np.pi / 2.0, num=args.num_opening_angle_grid
    )
    solar_mu = np.linspace(0.0, 1.0, num=args.num_solar_mu_grid)
    variance = _irradiation_variance(
        opening_angle, solar_mu, args.num_integration_sample, args.seed
    )
    coefficients = _legendre_coefficients(variance, args.maximum_degree)
    with h5py.File(args.output, 'w' if args.overwrite else 'x') as output:
        data = output.create_dataset('coefficients', data=coefficients)
        data.attrs['axes'] = ('opening_angle_degree', 'solar_mu_degree')
        data.attrs['basis'] = 'legendre'
        data.attrs['coordinate_mapping'] = (
            '4 * opening_angle / pi - 1',
            '2 * solar_mu - 1',
        )
        data.attrs['quantity'] = 'mean(m0**2) - mean(m0)**2'
        data.attrs['units'] = '1'
        output.create_dataset(
            'opening_angle', data=opening_angle
        ).attrs['units'] = 'rad'
        output.create_dataset('solar_mu', data=solar_mu).attrs['units'] = '1'
        output.attrs['format_version'] = 1
        output.attrs['neastris_version'] = __version__
        output.attrs['maximum_degree'] = args.maximum_degree
        output.attrs['num_integration_sample'] = args.num_integration_sample
        output.attrs['seed'] = args.seed

    if not args.dump:
        return
    approximation = leggrid2d(
        4 * opening_angle / np.pi - 1,
        2 * solar_mu - 1,
        coefficients,
    )
    np.savetxt(sys.stdout, variance, fmt='%.10e', delimiter=' ')
    sys.stdout.write('\n\n')
    np.savetxt(sys.stdout, approximation, fmt='%.10e', delimiter=' ')


if __name__ == '__main__':
    main()
