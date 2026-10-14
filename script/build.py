#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate normalized crater intensity coefficients in HDF5 format.

The database dataset has shape (Ng, Nt, Ns, Nw, B), with axes corresponding
to opening_angle, log_thermal_parameter, solar_mu, log_lambda_T, and the
cosine-basis coefficients. Coefficients are ordered by degree and then
order. Separate datasets store all four coordinate grids.
The subsurface_temperature_ratio option specifies a fixed dimensionless
model parameter, recorded as an HDF5 file attribute.
"""

import h5py
import numpy as np
from tqdm import tqdm

from neastris import __version__
from neastris.material.crater import (
    SphericalCrater,
    estimate_hemispherical_coefficients,
)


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
        default=1.0,
        help='dimensionless subsurface-to-subsolar temperature ratio',
    )

    parser.add_argument(
        '--num_solar_mu_grid',
        type=int,
        default=21,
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
        default=21,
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
        default=31,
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
        '--num_log_thermal_parameter_grid',
        type=int,
        default=21,
        help='number of grid points for log10 thermal parameter',
    )
    parser.add_argument(
        '--range_log_thermal_parameter_grid',
        type=float,
        nargs=2,
        default=(-2.0, 2.0),
        help='range of log10 thermal parameter grid (min max)',
    )

    args = parser.parse_args()

    solar_mu = np.linspace(
        *args.range_solar_mu_grid, num=args.num_solar_mu_grid
    )
    opening_angle = np.linspace(
        *args.range_opening_angle_grid, num=args.num_opening_angle_grid
    )
    lambda_T = np.logspace(
        *args.range_wavelength_grid, num=args.num_wavelength_grid
    )
    thermal_parameter = np.logspace(
        *args.range_log_thermal_parameter_grid,
        num=args.num_log_thermal_parameter_grid,
    )

    database = []
    albedo, emissivity = 0.1, 0.9
    subsurface_temperature_ratio = args.subsurface_temperature_ratio
    rng = np.random.default_rng(args.seed)

    for γ in tqdm(opening_angle, desc='γ', leave=False):
        db = []
        for Θ in tqdm(thermal_parameter, desc='Θ', leave=False):
            solar_db = []
            for μ0 in tqdm(solar_mu, desc='μ0'):
                φ = np.pi * rng.uniform(-1, 1, size=args.num_estimate_sample)
                μ = rng.uniform(0, 1, size=args.num_estimate_sample)

                crater = SphericalCrater(
                    μ0,
                    γ,
                    albedo,
                    emissivity,
                    Θ,
                    subsurface_temperature_ratio,
                )
                intensity = crater.intensity(
                    μ,
                    φ,
                    lambda_T,
                    n_sample=args.num_integration_sample,
                    seed=args.seed,
                )
                norm = 2.0 * np.mean(intensity, axis=0, keepdims=True)
                intensity = np.divide(
                    intensity,
                    norm,
                    out=np.full_like(intensity, 0.5),
                    where=norm > 0.0,
                )

                solar_db.append(
                    estimate_hemispherical_coefficients(
                        args.maximum_degree, intensity, μ, φ
                    )
                )

            db.append(solar_db)
        database.append(db)

    database = np.array(database)

    with h5py.File(args.output, 'w' if args.overwrite else 'x') as output:
        data = output.create_dataset(
            'database',
            data=database,
            compression='gzip',
            shuffle=True,
        )
        data.attrs['axes'] = (
            'opening_angle', 'log_thermal_parameter', 'solar_mu',
            'log_lambda_T', 'coefficients',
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
            'log_thermal_parameter',
            data=np.log10(thermal_parameter),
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
