#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate tensor-Legendre coefficients of crater thermal beaming.

Format version 3 stores a database of shape (Dg, Ds, Dt, Du, Dw, B).
The first five axes are Legendre degrees for opening_angle, solar_mu,
log_coupling_coefficient, subsurface_temperature_ratio, and log_lambda_T,
in that order. Each degree axis has legendre_degree + 1 entries. The
last axis contains real cosine hemispherical coefficients, ordered by
degree and then order, with B = (maximum_degree + 1) *
(maximum_degree + 2) / 2. These two expansion degrees are independent.

Separate datasets store the physical grids used for the least-squares
fit. Their endpoints map each coordinate to [-1, 1]; their lengths do
not describe the database's degree-axis lengths. The bath-temperature
ratio T_sub / T_ss is sampled on the full interval [0, 1]. The coupling
coordinate is log10 of Gamma * sqrt(omega/2)
/ (emissivity * SIGMA_SB * T_ss**3), and log_lambda_T is log10 of the
wavelength-temperature product in m K. Each angular expansion has
hemisphere integral pi; its zeroth coefficient is fixed analytically.
"""

from argparse import ArgumentTypeError
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from multiprocessing import get_context
from os import cpu_count
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm

from neastris import __version__
from neastris.material.crater import (
    SphericalCrater,
    estimate_hemispherical_coefficients,
)
from neastris.material.legendre import _fit_legendre_grid


_AXIS_NAMES = (
    'opening_angle',
    'solar_mu',
    'log_coupling_coefficient',
    'subsurface_temperature_ratio',
    'log_lambda_T',
)


def _positive_int(value: str) -> int:
    """Parse a positive integer for the worker count."""

    value = int(value)
    if value < 1:
        raise ArgumentTypeError('workers must be a positive integer.')
    return value


def _estimate_grid_point(task: tuple, config: dict) -> tuple:
    """Compute the coefficients at one crater parameter grid point.

    Arguments:
        task (tuple):
            Grid indices, (opening_angle, solar_mu,
            coupling_coefficient, subsurface_temperature_ratio), and
            sampled observer cosines and azimuths.
        config (dict):
            Wavelength-temperature products, fixed material parameters,
            sampling settings, and the maximum expansion degree.

    Returns:
        tuple:
            Grid indices and coefficients with shape (Nw, B).
    """

    index, parameters, mu, phi = task
    (
        opening_angle,
        solar_mu,
        coupling_coefficient,
        subsurface_temperature_ratio,
    ) = parameters
    crater = SphericalCrater(
        solar_mu,
        opening_angle,
        config['albedo'],
        config['emissivity'],
        coupling_coefficient,
        subsurface_temperature_ratio,
    )
    intensity = crater.intensity(
        mu,
        phi,
        config['lambda_T'],
        n_sample=config['num_integration_sample'],
        seed=config['seed'],
    )
    norm = 2.0 * np.mean(intensity, axis=0, keepdims=True)
    intensity = np.divide(
        intensity,
        norm,
        out=np.full_like(intensity, 0.5),
        where=norm > 0.0,
    )
    coefficients = estimate_hemispherical_coefficients(
        config['maximum_degree'], intensity, mu, phi
    )
    return index, coefficients


def _build_database(grids: tuple, config: dict, workers: int) -> np.ndarray:
    """Fit five-parameter Legendre series to crater angular coefficients.

    Arguments:
        grids (tuple):
            Grids of opening angle, solar incidence cosine, crater
            coupling coefficient, and subsurface-temperature ratio,
            in that order. Wavelength-temperature products are in config.
        config (dict):
            Fixed model, wavelength, sampling, and both expansion degrees.
        workers (int):
            Positive worker count. One evaluates grid points serially.

    Returns:
        np.ndarray:
            Legendre coefficients with shape (D, D, D, D, D, B), where
            D = legendre_degree + 1. The hemispherical zeroth coefficient
            is sqrt(pi/2) independently of all five parameters.
    """

    shape = tuple(grid.size for grid in grids)
    degree = config['maximum_degree']
    n_basis = (degree + 1) * (degree + 2) // 2
    database = np.empty(shape + (config['lambda_T'].size, n_basis))
    rng = np.random.default_rng(config['seed'])

    def tasks():
        """Yield grid points with sampled observer directions."""

        for index in np.ndindex(shape):
            params = tuple(grid[i] for grid, i in zip(grids, index))
            # Preserve serial draws independently of worker completion order.
            phi = np.pi * rng.uniform(
                -1, 1, size=config['num_estimate_sample']
            )
            mu = rng.uniform(0, 1, size=config['num_estimate_sample'])
            yield index, params, mu, phi

    task_iterator = tasks()
    with tqdm(total=int(np.prod(shape)), desc='grid') as progress:
        if workers == 1:
            for task in task_iterator:
                index, coefficients = _estimate_grid_point(task, config)
                database[index] = coefficients
                progress.update(1)
        else:
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=get_context('spawn')
            ) as executor:
                pending = set()
                for task in task_iterator:
                    pending.add(
                        executor.submit(_estimate_grid_point, task, config)
                    )
                    if len(pending) >= 2 * workers:
                        break

                try:
                    while pending:
                        done, pending = wait(
                            pending, return_when=FIRST_COMPLETED
                        )
                        for future in done:
                            index, coefficients = future.result()
                            database[index] = coefficients
                            progress.update(1)
                            task = next(task_iterator, None)
                            if task is not None:
                                pending.add(
                                    executor.submit(
                                        _estimate_grid_point, task, config
                                    )
                                )
                except BaseException:
                    for future in pending:
                        future.cancel()
                    raise

    axes = (
        grids[0],
        grids[1],
        np.log10(grids[2]),
        grids[3],
        np.log10(config['lambda_T']),
    )
    coefficients = _fit_legendre_grid(
        database, axes, config['legendre_degree'],
    )
    coefficients[..., 0] = 0.0
    coefficients[(0,) * 6] = np.sqrt(np.pi / 2.0)
    return coefficients


def main() -> None:
    """Sample crater responses and save five-dimensional Legendre fits."""

    from argparse import ArgumentParser as ap

    parser = ap(description='dump crater beaming function coefficients')

    parser.add_argument(
        'output', type=str, metavar='output', help='output HDF5 filename'
    )
    parser.add_argument(
        '-f',
        '--overwrite',
        action='store_true',
        help='overwrite the output file if it exists',
    )

    parser.add_argument(
        '-N',
        '--num_integration_sample',
        type=int,
        default=1000,
        help='number of samples for Monte-Carlo integration',
    )
    parser.add_argument(
        '-M',
        '--num_estimate_sample',
        type=int,
        default=2000,
        help='number of samples for Hemispherical coefficient estimate',
    )
    parser.add_argument(
        '-n',
        '--maximum_degree',
        type=int,
        default=4,
        help='maximum degree for Hemispherical expansion',
    )
    parser.add_argument(
        '--legendre_degree',
        type=int,
        default=4,
        help='maximum Legendre degree along each crater parameter axis',
    )
    parser.add_argument(
        '--seed',
        type=int,
        metavar='seed',
        default=42,
        help='seed of the default random number generator (default: 42)',
    )

    parser.add_argument(
        '--num_subsurface_temperature_ratio_grid',
        type=int,
        default=11,
        help='number of bath-to-subsolar temperature ratios over [0, 1]',
    )

    parser.add_argument(
        '--num_solar_mu_grid',
        type=int,
        default=11,
        help='number of grid points for solar incidence cosine',
    )
    parser.add_argument(
        '--range_solar_mu_grid',
        type=float,
        nargs=2,
        default=(0.0, 1.0),
        help='range of solar incidence cosine grid (min max)',
    )
    parser.add_argument(
        '--num_opening_angle_grid',
        type=int,
        default=11,
        help='number of grid points for crater opening angle',
    )
    parser.add_argument(
        '--range_opening_angle_grid',
        type=float,
        nargs=2,
        default=(0.0, np.pi / 2.0),
        help='range of crater opening angle grid (min max)',
    )
    parser.add_argument(
        '--num_wavelength_grid',
        type=int,
        default=21,
        help='number of grid points for log10 λT term',
    )
    parser.add_argument(
        '--range_wavelength_grid',
        type=float,
        nargs=2,
        default=(-4.0, -1.0),
        help='range of log10 λT term grid (min max)',
    )
    parser.add_argument(
        '--num_log_coupling_coefficient_grid',
        type=int,
        default=11,
        help='number of grid points for log10 coupling coefficient',
    )
    parser.add_argument(
        '--range_log_coupling_coefficient_grid',
        type=float,
        nargs=2,
        default=(-2.0, 2.0),
        help='range of log10 coupling coefficient grid (min max)',
    )
    parser.add_argument(
        '--workers',
        type=_positive_int,
        default=cpu_count() or 1,
        help='number of worker processes; use 1 for serial calculation',
    )

    args = parser.parse_args()
    if args.maximum_degree < 0:
        parser.error('maximum_degree must be nonnegative.')
    if args.legendre_degree < 0:
        parser.error('legendre_degree must be nonnegative.')
    if Path(args.output).exists() and not args.overwrite:
        raise FileExistsError(f'Output file already exists: {args.output}')

    solar_mu = np.linspace(
        *args.range_solar_mu_grid, num=args.num_solar_mu_grid
    )
    opening_angle = np.linspace(
        *args.range_opening_angle_grid, num=args.num_opening_angle_grid
    )
    lambda_T = np.logspace(
        *args.range_wavelength_grid, num=args.num_wavelength_grid
    )
    coupling_coefficient = np.logspace(
        *args.range_log_coupling_coefficient_grid,
        num=args.num_log_coupling_coefficient_grid,
    )
    subsurface_temperature_ratio = np.linspace(
        0.0, 1.0, num=args.num_subsurface_temperature_ratio_grid,
    )
    fit_axes = (
        opening_angle,
        solar_mu,
        np.log10(coupling_coefficient),
        subsurface_temperature_ratio,
        np.log10(lambda_T),
    )
    if any(
        grid.size < 2 or grid.size <= args.legendre_degree
        for grid in fit_axes
    ):
        parser.error(
            'legendre_degree must be below every grid size (at least 2).',
        )

    albedo, emissivity = 0.15, 0.85
    config = {
        'lambda_T': lambda_T,
        'albedo': albedo,
        'emissivity': emissivity,
        'num_integration_sample': args.num_integration_sample,
        'num_estimate_sample': args.num_estimate_sample,
        'maximum_degree': args.maximum_degree,
        'legendre_degree': args.legendre_degree,
        'seed': args.seed,
    }
    database = _build_database(
        (
            opening_angle,
            solar_mu,
            coupling_coefficient,
            subsurface_temperature_ratio,
        ),
        config,
        args.workers,
    )

    with h5py.File(args.output, 'w' if args.overwrite else 'x') as output:
        data = output.create_dataset(
            'database',
            data=database,
            compression='gzip',
            shuffle=True,
        )
        data.attrs['axes'] = (*_AXIS_NAMES, 'coefficients')
        data.attrs['quantity'] = 'projected_beaming_factor'
        data.attrs['basis'] = 'real_cosine_hemispherical'
        data.attrs['parameter_basis'] = 'legendre'
        data.attrs['coordinate_mapping'] = (
            '2 * (x - lower) / (upper - lower) - 1'
        )
        data.attrs['coefficient_order'] = 'degree_then_order'
        data.attrs['normalization'] = (
            'integral(g dOmega) = pi; isotropic for zero mean intensity'
        )
        units = ('rad', '1', 'Log10 dimensionless', '1', 'Log10 m K')
        for name, values, unit in zip(_AXIS_NAMES, fit_axes, units):
            output.create_dataset(
                name, data=values, compression='gzip', shuffle=True,
            ).attrs['units'] = unit

        output.attrs['format_version'] = 3
        output.attrs['legendre_degree'] = args.legendre_degree
        output.attrs['neastris_version'] = __version__
        output.attrs['maximum_degree'] = args.maximum_degree
        output.attrs['num_integration_sample'] = args.num_integration_sample
        output.attrs['num_estimate_sample'] = args.num_estimate_sample
        output.attrs['seed'] = args.seed
        output.attrs['albedo'] = albedo
        output.attrs['emissivity'] = emissivity

    print(f'Saved {args.output}: database shape {database.shape}')


if __name__ == '__main__':
    main()
