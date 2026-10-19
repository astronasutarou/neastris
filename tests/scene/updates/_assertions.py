"""Observable comparisons for independent fresh and updated scenes."""

import numpy as np
from numpy.testing import assert_allclose

from neastris import Scene


def assert_matches_fresh(updated, fresh):
    """Compare geometry, heating, temperature, and observable radiation."""

    times, depths = [-10.0, 0.0, 13.0, 55.0], [0.0, 0.0005]
    assert type(updated) is type(fresh)
    assert (
        updated.distance,
        updated.subsurface_depth,
        updated.expansion_order,
    ) == (fresh.distance, fresh.subsurface_depth, fresh.expansion_order)
    if isinstance(updated, Scene):
        assert updated.n_sampling == fresh.n_sampling
    assert_allclose(updated.vertices(13.0), fresh.vertices(13.0))
    assert_allclose(updated.normals(13.0), fresh.normals(13.0))
    assert_allclose(
        updated.equilibrium_temperature,
        fresh.equilibrium_temperature,
    )
    assert_allclose(
        updated.temperature_profile(times, depths),
        fresh.temperature_profile(times, depths),
    )
    for name in (
        'solar_mu',
        'observer_mu',
        'thermal_input_factor',
        'projected_area',
        'reflected_intensity',
    ):
        assert_allclose(
            getattr(updated, name)(times), getattr(fresh, name)(times)
        )
    wavelengths = np.array([5e-6, 20e-6])
    assert_allclose(
        updated.thermal_intensity(times, wavelengths),
        fresh.thermal_intensity(times, wavelengths),
    )
