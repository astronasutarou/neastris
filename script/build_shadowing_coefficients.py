#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate spherical-crater shadowing coefficients in HDF5 format.

The database dataset has shape (Ng, Ne, Ns, B), with axes corresponding
to opening_angle, emissivity, solar_mu, and real cosine hemisphere basis
coefficients. Separate datasets store the three coordinate grids.
Coefficients are ordered by degree and then order.

Format version 2 stores coefficients F_nm for projected direct
reflection: observer_mu * R_direct = p_gamma * sum(F_nm * H_nm).
Here p_gamma = sqrt(cos(gamma)**2 + sin(gamma)**2 * h**2), with gamma
being opening_angle and h the common illuminated, visible wall-area
fraction for a hemispherical crater. All coefficients are fitted by
least squares with p_gamma * H_nm as the design matrix.

Multiple scattering is reconstructed analytically as
K = a * S * (1 - S) / (1 - a * S), where a = 1 - emissivity and
S = sin(gamma / 2)**2. The complete crater-to-flat Lambert ratio is
R = K + p_gamma * max(sum(F_nm * H_nm), 0) / observer_mu for illuminated,
visible apertures. Direct-reflection coefficients do not depend on a.
"""

from argparse import ArgumentParser, ArgumentTypeError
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
    _hemispherical_indices,
    _shadowing_pattern,
    hemispherical_basis,
)


_AXIS_NAMES = ('opening_angle', 'emissivity', 'solar_mu')


def _positive_int(value: str) -> int:
    """Parse a positive integer for sampling, grids, or worker counts."""

    value = int(value)
    if value < 1:
        raise ArgumentTypeError('value must be a positive integer.')
    return value


def _estimate_grid_point(task: tuple, config: dict) -> tuple:
    """Fit the patterned direct-reflection coefficients at one grid point.

    Arguments:
        task (tuple):
            Grid indices, (opening_angle, emissivity, solar_mu), and
            sampled observer cosines and relative azimuths.
        config (dict):
            Wall sampling settings, random seed, and expansion degree.

    Returns:
        tuple:
            Grid indices and coefficients with shape (B,).
    """

    index, parameters, mu, phi = task
    opening_angle, emissivity, solar_mu = parameters
    crater = SphericalCrater(
        solar_mu=solar_mu,
        opening_angle=opening_angle,
        # Only direct reflection is fitted; its common albedo cancels.
        albedo=0.0,
        emissivity=emissivity,
        # Thermal parameters do not enter the reflected-light calculation.
        normalized_thermal_parameter=1.0,
        subsurface_temperature_ratio=1.0,
    )
    shadowing = crater.shadowing(
        mu,
        phi,
        n_sample=config['num_integration_sample'],
        seed=config['seed'],
    )
    projected_direct = np.maximum(mu * shadowing, 0.0)
    n, m = _hemispherical_indices(config['maximum_degree'])
    basis = hemispherical_basis(n, m, mu, phi)
    pattern = _shadowing_pattern(opening_angle, solar_mu, mu, phi)
    coefficients = np.linalg.lstsq(
        pattern[..., np.newaxis] * basis, projected_direct, rcond=None,
    )[0]
    return index, coefficients


def _build_database(grids: tuple, config: dict, workers: int) -> np.ndarray:
    """Evaluate and merge reflection coefficients over three grids.

    Arguments:
        grids (tuple):
            Opening-angle, emissivity, and solar-incidence-cosine grids,
            in that order.
        config (dict):
            Sampling settings, random seed, and expansion degree.
        workers (int):
            Positive worker count. One evaluates grid points serially.

    Returns:
        np.ndarray:
            Coefficients with shape (Ng, Ne, Ns, B).
    """

    shape = tuple(grid.size for grid in grids)
    degree = config['maximum_degree']
    n_basis = (degree + 1) * (degree + 2) // 2
    database = np.empty(shape + (n_basis,))
    rng = np.random.default_rng(config['seed'])

    def tasks():
        """Yield grid points with sampled observer directions."""

        for index in np.ndindex(shape):
            parameters = tuple(grid[i] for grid, i in zip(grids, index))
            # Parent draws make the result independent of completion order.
            phi = np.pi * rng.uniform(
                -1,
                1,
                size=config['num_estimate_sample'],
            )
            mu = rng.uniform(0, 1, size=config['num_estimate_sample'])
            yield index, parameters, mu, phi

    task_iterator = tasks()
    with tqdm(total=int(np.prod(shape)), desc='grid') as progress:
        if workers == 1:
            for task in task_iterator:
                index, coefficients = _estimate_grid_point(task, config)
                database[index] = coefficients
                progress.update(1)
        else:
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=get_context('spawn'),
            ) as executor:
                pending = set()
                for task in task_iterator:
                    pending.add(
                        executor.submit(_estimate_grid_point, task, config),
                    )
                    if len(pending) >= 2 * workers:
                        break

                try:
                    while pending:
                        done, pending = wait(
                            pending,
                            return_when=FIRST_COMPLETED,
                        )
                        for future in done:
                            index, coefficients = future.result()
                            database[index] = coefficients
                            progress.update(1)
                            task = next(task_iterator, None)
                            if task is not None:
                                pending.add(
                                    executor.submit(
                                        _estimate_grid_point,
                                        task,
                                        config,
                                    )
                                )
                except BaseException:
                    for future in pending:
                        future.cancel()
                    raise

    return database


def main() -> None:
    """Parse grid options and save the crater reflection database."""

    parser = ArgumentParser(
        description='dump crater shadowing function coefficients',
    )
    parser.add_argument('output', help='output HDF5 filename')
    parser.add_argument(
        '-f',
        '--overwrite',
        action='store_true',
        help='overwrite the output file if it exists',
    )
    parser.add_argument(
        '-N',
        '--num_integration_sample',
        type=_positive_int,
        default=1000,
        help='number of wall samples for Monte-Carlo integration',
    )
    parser.add_argument(
        '-M',
        '--num_estimate_sample',
        type=_positive_int,
        default=2000,
        help='number of observer samples for hemisphere coefficient fitting',
    )
    parser.add_argument(
        '-n',
        '--maximum_degree',
        type=int,
        default=4,
        help='maximum degree of the hemisphere expansion',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='seed of the default random number generator',
    )

    parser.add_argument(
        '--num_opening_angle_grid',
        type=_positive_int,
        default=11,
        help='number of grid points for crater opening half-angle in radians',
    )
    parser.add_argument(
        '--range_opening_angle_grid',
        type=float,
        nargs=2,
        default=(0.0, np.pi / 2.0),
        help='range of crater opening half-angle in radians grid (min max)',
    )
    parser.add_argument(
        '--num_emissivity_grid',
        type=_positive_int,
        default=11,
        help=(
            'number of grid points for emissivity in (0, 1], '
            'with albedo = 1 - emissivity'
        ),
    )
    parser.add_argument(
        '--range_emissivity_grid',
        type=float,
        nargs=2,
        default=(0.1, 1.0),
        help=(
            'range of emissivity in (0, 1], with albedo = 1 - emissivity '
            'grid (min max)'
        ),
    )
    parser.add_argument(
        '--num_solar_mu_grid',
        type=_positive_int,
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
        '--workers',
        type=_positive_int,
        default=cpu_count() or 1,
        help='number of worker processes; use 1 for serial calculation',
    )

    args = parser.parse_args()
    if args.maximum_degree < 0:
        parser.error('maximum_degree must be nonnegative.')
    if Path(args.output).exists() and not args.overwrite:
        raise FileExistsError(f'Output file already exists: {args.output}')

    grids = tuple(
        np.linspace(
            *getattr(args, f'range_{name}_grid'),
            num=getattr(args, f'num_{name}_grid'),
        )
        for name in _AXIS_NAMES
    )
    config = {
        'num_integration_sample': args.num_integration_sample,
        'num_estimate_sample': args.num_estimate_sample,
        'maximum_degree': args.maximum_degree,
        'seed': args.seed,
    }
    database = _build_database(grids, config, args.workers)

    with h5py.File(args.output, 'w' if args.overwrite else 'x') as output:
        data = output.create_dataset(
            'database',
            data=database,
            compression='gzip',
            shuffle=True,
        )
        data.attrs['axes'] = (*_AXIS_NAMES, 'coefficients')
        data.attrs['quantity'] = 'patterned_direct_reflection'
        data.attrs['basis'] = 'real_cosine_hemispherical'
        data.attrs['coefficient_order'] = 'degree_then_order'
        data.attrs['normalization'] = (
            'observer_mu * R_direct = pattern * hemisphere_expansion'
        )
        data.attrs['pattern'] = (
            'sqrt(cos(opening_angle)**2 + '
            'sin(opening_angle)**2 * hemisphere_overlap**2)'
        )
        data.attrs['multiple_scattering'] = (
            'a * S * (1 - S) / (1 - a * S), '
            'a = 1 - emissivity, S = sin(opening_angle / 2)**2'
        )
        units = ('rad', '1', '1')
        for name, values, unit in zip(_AXIS_NAMES, grids, units):
            output.create_dataset(
                name,
                data=values,
                compression='gzip',
                shuffle=True,
            ).attrs['units'] = unit
        output.attrs['format_version'] = 2
        output.attrs['neastris_version'] = __version__
        output.attrs['maximum_degree'] = args.maximum_degree
        output.attrs['num_integration_sample'] = args.num_integration_sample
        output.attrs['num_estimate_sample'] = args.num_estimate_sample
        output.attrs['seed'] = args.seed
        output.attrs['albedo_relation'] = 'albedo = 1 - emissivity'

    print(f'Saved {args.output}: database shape {database.shape}')


if __name__ == '__main__':
    main()
