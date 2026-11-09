#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate normalized crater intensity coefficients in HDF5 format.

The database dataset has shape (Ng, Ns, Nt, Nw, B), with axes corresponding
to opening_angle, solar_mu, log_coupling_coefficient, log_lambda_T, and the
cosine-basis coefficients. Coefficients are ordered by degree and then
order. Separate datasets store all four coordinate grids. The
log_coupling_coefficient dataset stores log10 of the model's
coupling_coefficient, Gamma * sqrt(omega/2)
/ (emissivity * SIGMA_SB * T_SS**3).
The subsurface_temperature_ratio option specifies the fixed ratio
T_sub / T_SS (default: pi**(-1/4)), recorded as an HDF5 file attribute.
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
            coupling_coefficient), and sampled observer cosines
            and azimuths.
        config (dict):
            Wavelength-temperature products, fixed material parameters,
            sampling settings, and the maximum expansion degree.

    Returns:
        tuple:
            Grid indices and coefficients with shape (Nw, B).
    """

    index, parameters, mu, phi = task
    opening_angle, solar_mu, coupling_coefficient = parameters
    crater = SphericalCrater(
        solar_mu,
        opening_angle,
        config['albedo'],
        config['emissivity'],
        coupling_coefficient,
        config['subsurface_temperature_ratio'],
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
    """Evaluate and merge the crater coefficients over three grids.

    Arguments:
        grids (tuple):
            Grids of opening angle, solar incidence cosine, and crater
            coupling coefficient, in that order.
        config (dict):
            Fixed model, wavelength, sampling, and expansion settings.
        workers (int):
            Positive worker count. One evaluates grid points serially.

    Returns:
        np.ndarray:
            Coefficients with shape (Ng, Ns, Nt, Nw, B).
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

    return database


if __name__ == '__main__':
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
        '--seed',
        type=int,
        metavar='seed',
        default=42,
        help='seed of the default random number generator (default: 42)',
    )

    parser.add_argument(
        '--subsurface_temperature_ratio',
        type=float,
        default=np.pi ** (-1 / 4),
        help=(
            'dimensionless subsurface-to-subsolar temperature ratio '
            '(default: pi**(-1/4))'
        ),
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

    albedo, emissivity = 0.15, 0.85
    subsurface_temperature_ratio = args.subsurface_temperature_ratio
    config = {
        'lambda_T': lambda_T,
        'albedo': albedo,
        'emissivity': emissivity,
        'subsurface_temperature_ratio': subsurface_temperature_ratio,
        'num_integration_sample': args.num_integration_sample,
        'num_estimate_sample': args.num_estimate_sample,
        'maximum_degree': args.maximum_degree,
        'seed': args.seed,
    }
    database = _build_database(
        (opening_angle, solar_mu, coupling_coefficient),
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
        data.attrs['axes'] = (
            'opening_angle',
            'solar_mu',
            'log_coupling_coefficient',
            'log_lambda_T',
            'coefficients',
        )
        data.attrs['basis'] = 'real_cosine_hemispherical'
        data.attrs['coefficient_order'] = 'degree_then_order'
        data.attrs['normalization'] = (
            'integral(g dOmega) = pi; isotropic for zero mean intensity'
        )
        output.create_dataset(
            'solar_mu', data=solar_mu, compression='gzip', shuffle=True
        ).attrs['units'] = '1'
        output.create_dataset(
            'opening_angle',
            data=opening_angle,
            compression='gzip',
            shuffle=True,
        ).attrs['units'] = 'rad'
        output.create_dataset(
            'log_coupling_coefficient',
            data=np.log10(coupling_coefficient),
            compression='gzip',
            shuffle=True,
        ).attrs['units'] = 'Log10 dimensionless'
        output.create_dataset(
            'log_lambda_T',
            data=np.log10(lambda_T),
            compression='gzip',
            shuffle=True,
        ).attrs['units'] = 'Log10 m K'

        output.attrs['format_version'] = 2
        output.attrs['neastris_version'] = __version__
        output.attrs['maximum_degree'] = args.maximum_degree
        output.attrs['num_integration_sample'] = args.num_integration_sample
        output.attrs['num_estimate_sample'] = args.num_estimate_sample
        output.attrs['seed'] = args.seed
        output.attrs['albedo'] = albedo
        output.attrs['emissivity'] = emissivity
        output.attrs['subsurface_temperature_ratio'] = (
            subsurface_temperature_ratio
        )

    print(f'Saved {args.output}: database shape {database.shape}')
