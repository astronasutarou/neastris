"""Checks for saved crater variance coefficients and diagnostic output."""

from io import StringIO
import sys

import h5py
import numpy as np
import pytest
from numpy.polynomial.legendre import leggrid2d
from numpy.testing import assert_allclose, assert_array_equal

from scripts.build_irradiation_variance import _legendre_coefficients, main


def test_coefficients_and_dump_preserve_physical_values_and_axis_order(
    tmp_path,
    monkeypatch,
    capsys,
):
    destination = tmp_path / 'irradiation_variance.h5'
    monkeypatch.setattr(
        sys,
        'argv',
        [
            'build_irradiation_variance.py',
            str(destination),
            '--num_opening_angle_grid',
            '3',
            '--num_solar_mu_grid',
            '4',
            '--maximum_degree',
            '2',
            '--num_integration_sample',
            '20000',
            '--seed',
            '37',
        ],
    )

    main()

    assert capsys.readouterr().out == ''
    with h5py.File(destination, 'r') as output:
        coefficients = output['coefficients'][...]
        assert coefficients.shape == (3, 3)
        assert np.all(np.isfinite(coefficients))
        assert tuple(output['coefficients'].attrs['axes']) == (
            'opening_angle_degree',
            'solar_mu_degree',
        )
        assert output['coefficients'].attrs['basis'] == 'legendre'
        assert tuple(output['coefficients'].attrs['coordinate_mapping']) == (
            '4 * opening_angle / pi - 1',
            '2 * solar_mu - 1',
        )
        assert_allclose(
            output['opening_angle'][...], [0, np.pi / 4, np.pi / 2]
        )
        assert_allclose(output['solar_mu'][...], np.linspace(0, 1, 4))
        assert output.attrs['maximum_degree'] == 2
        assert output.attrs['num_integration_sample'] == 20000
        assert output.attrs['seed'] == 37

    original = destination.read_bytes()
    with pytest.raises(FileExistsError, match='Output file already exists'):
        main()
    assert destination.read_bytes() == original

    monkeypatch.setattr(sys, 'argv', [*sys.argv, '--dump', '--overwrite'])
    main()

    output = capsys.readouterr().out
    with h5py.File(destination, 'r') as saved:
        assert_array_equal(saved['coefficients'][...], coefficients)
    blocks = output.split('\n\n\n')
    assert len(blocks) == 2
    assert all(len(block.splitlines()) == 3 for block in blocks)
    assert all(
        len(line.split()) == 4
        for block in blocks
        for line in block.splitlines()
    )
    variance = np.loadtxt(StringIO(blocks[0]))
    approximation = np.loadtxt(StringIO(blocks[1]))
    assert approximation.shape == (3, 4)
    assert np.all(np.isfinite(approximation))
    assert_allclose(
        approximation,
        leggrid2d(
            np.linspace(-1.0, 1.0, 3),
            np.linspace(-1.0, 1.0, 4),
            coefficients,
        ),
        atol=1e-11,
        rtol=0.0,
    )
    assert np.any(np.abs(approximation - variance) > 1e-6)
    assert variance.shape == (3, 4)
    assert np.all(np.isfinite(variance))
    assert np.all((variance >= 0.0) & (variance <= 0.25))
    assert_array_equal(variance[0], np.zeros(4))
    assert_array_equal(variance[:, 0], np.zeros(3))

    # At solar zenith, m0 is uniform in [cos(opening_angle), 1].
    opening_angle = np.linspace(0.0, np.pi / 2, 3)
    expected = (1 - np.cos(opening_angle)) ** 2 / 12
    assert_allclose(variance[:, -1], expected, atol=2e-3, rtol=0.0)


def test_legendre_coefficients_keep_selected_degrees_and_axis_order():
    x, y = np.meshgrid(
        np.linspace(-1.0, 1.0, 7),
        np.linspace(-1.0, 1.0, 9),
        indexing='ij',
    )
    linear = 2.0 + 0.5 * x - 0.3 * y + 0.7 * x * y
    # This quadratic component is orthogonal to the linear grid basis.
    values = linear + 0.2 * (x**2 - np.mean(x**2))

    assert_allclose(
        _legendre_coefficients(values, 1),
        [[2.0, -0.3], [0.5, 0.7]],
        atol=1e-13,
    )
    quadratic = _legendre_coefficients(values, 2)
    assert_allclose(leggrid2d(x[:, 0], y[0], quadratic), values, atol=1e-13)
