"""Scene integration checks for reflected intensity and crater shadowing."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris import (
    Body,
    ConvexScene,
    LambertMaterial,
    LommelSeeligerMaterial,
    LSLMaterial,
    Scene,
)
from neastris.body import create_single_facet_body


pytestmark = pytest.mark.usefixtures('crater_coefficients')


@pytest.mark.parametrize('scene_type', [ConvexScene, Scene])
@pytest.mark.parametrize(
    'material_class', [LommelSeeligerMaterial, LSLMaterial]
)
def test_reflection_avoids_unilluminated_or_hidden_facets(
    scene_type,
    material_class,
):
    body = create_single_facet_body(material=material_class)
    times = np.array([0.0, 25.0, 50.0])
    options = {'n_sampling': 64} if scene_type is Scene else {}
    scene = scene_type(body, 1.0, phase_angle=np.pi, **options)

    with np.errstate(all='raise'):
        intensity = scene.reflected_intensity(times)

    assert_array_equal(intensity, np.zeros((1, times.size)))


@pytest.mark.parametrize('scene_type', [ConvexScene, Scene])
def test_reflected_intensity_mixes_smooth_and_shadowed_crater_reflection(
    axis_facets,
    scene_type,
):
    albedo, emissivity, period, coverage = 0.18, 0.82, 100.0, 0.3
    material = LambertMaterial(
        100.0,
        albedo=albedo,
        emissivity=emissivity,
        opening_angle=np.pi / 2,
        covering_factor=coverage,
    )
    options = {'n_sampling': 32} if scene_type is Scene else {}
    scene = scene_type(
        Body(axis_facets[:1], material, rotation_period=period),
        1.0,
        phase_angle=np.pi / 2,
        pole=(0.0, np.pi / 2),
        expansion_order=4,
        **options,
    )
    flat = scene.with_updated_params(opening_angle=0.0, covering_factor=0.0)
    times = period * np.array([0.05, 0.125, 0.2])
    reference = flat.reflected_intensity(times)

    actual = scene.reflected_intensity(times)

    assert np.all(reference > 0.0)
    expected_ratio = 1.0 - coverage + coverage * albedo / (4.0 - 2.0 * albedo)
    assert_allclose(actual / reference, expected_ratio)
