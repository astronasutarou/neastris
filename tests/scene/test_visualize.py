"""Checks for scene polygon coloring and Matplotlib drawing options."""

from unittest.mock import Mock

import numpy as np
import pytest
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import AsinhNorm, Normalize, to_rgba
from matplotlib.figure import Figure
from numpy.testing import assert_allclose

from neastris import Body, ConvexScene, Facet, LambertMaterial
from neastris.scene.visualize import make_patches


@pytest.fixture
def patch_axes():
    """An independent 3D figure rendered without a GUI."""

    figure = Figure()
    FigureCanvasAgg(figure)
    return figure.add_subplot(projection='3d')


@pytest.mark.parametrize(
    ('mode', 'facet_count'),
    [
        ('normal', 3),
        ('temperature', 3),
        ('solar', 3),
        ('observer', 3),
        ('radiance', 3),
        ('thermal', 3),
        ('visible', 3),
        ('reflected', 3),
        ('thermal', 1),
    ],
)
def test_scene_patches_render_each_mode(
    axis_facets,
    patch_axes,
    mode,
    facet_count,
):
    scene = ConvexScene(
        Body(axis_facets[:facet_count], LambertMaterial(100.0), 4.0), 1.0
    )
    patches = make_patches(scene, 0.25, mode=mode)
    patch_axes.add_collection3d(patches)
    patch_axes.figure.canvas.draw()

    colors = np.asarray(patches.get_facecolor())
    assert colors.shape == (facet_count, 4)
    if mode == 'normal':
        assert patches.get_array() is None
    else:
        assert np.asarray(patches.get_array()).size == facet_count
    assert np.all(np.isfinite(colors))
    assert np.all((colors >= 0.0) & (colors <= 1.0))


def test_scene_patches_forwards_visualization_arguments(
    axis_facets,
    monkeypatch,
):
    scene = ConvexScene(Body(axis_facets, LambertMaterial(100.0), 4.0), 1.0)
    make_collection = Mock(return_value=object())
    monkeypatch.setattr('neastris.scene.base.make_patches', make_collection)
    norm = AsinhNorm(linear_width=20.0, vmin=200.0, vmax=400.0)
    options = {
        'edgecolors': 'blue',
        'linewidths': 2.0,
    }

    patches = scene.patches(
        0.25,
        mode='temperature',
        cmap='viridis',
        wavelength=8.0,
        percentile=(10.0, 90.0),
        norm=norm,
        **options,
    )

    assert patches is make_collection.return_value
    make_collection.assert_called_once_with(
        scene,
        t=0.25,
        mode='temperature',
        cmap='viridis',
        wavelength=8.0,
        percentile=(10.0, 90.0),
        norm=norm,
        **options,
    )


@pytest.mark.parametrize(
    ('face', 'edge', 'width'),
    [
        ('fc', 'ec', 'lw'),
        ('facecolor', 'edgecolor', 'linewidth'),
        ('facecolors', 'edgecolors', 'linewidths'),
    ],
)
def test_scene_patches_preserve_explicit_colors_and_drawing_options(
    axis_facets, patch_axes, face, edge, width
):
    scene = ConvexScene(Body(axis_facets, LambertMaterial(100.0), 4.0), 1.0)
    options = {
        face: 'red',
        edge: 'blue',
        width: 2.0,
        'alpha': 0.4,
        'zorder': 7,
    }
    patches = scene.patches(**options)
    assert patches.get_zorder() == 7
    patch_axes.add_collection3d(patches)
    patch_axes.figure.canvas.draw()

    assert_allclose(
        patches.get_facecolor(), [to_rgba('red', 0.4)] * len(axis_facets)
    )
    assert_allclose(
        np.asarray(patches.get_edgecolor())[:, :3], [to_rgba('blue')[:3]]
    )
    assert_allclose(patches.get_linewidth(), [2.0])
    assert patches.get_alpha() == 0.4


@pytest.mark.parametrize('options', [{'color': 'red'}, {'shade': True}])
def test_scene_patches_accept_collection_constructor_options(
    axis_facets, patch_axes, options
):
    scene = ConvexScene(Body(axis_facets, LambertMaterial(100.0), 4.0), 1.0)
    patches = scene.patches(**options)
    patch_axes.add_collection3d(patches)
    patch_axes.figure.canvas.draw()

    if 'color' in options:
        assert_allclose(
            patches.get_facecolor(), [to_rgba('red')] * len(axis_facets)
        )
        assert_allclose(patches.get_edgecolor(), [to_rgba('red')])


@pytest.mark.parametrize('mode', ['intensity', 'int', 'vis', 'reflect', ''])
def test_scene_patches_reject_unsupported_mode_names(axis_facets, mode):
    scene = ConvexScene(Body(axis_facets, LambertMaterial(100.0), 4.0), 1.0)

    with pytest.raises(ValueError, match='Unsupported mode'):
        scene.patches(mode=mode)


@pytest.mark.parametrize('mode', ['thermal', 'radiance'])
def test_thermal_map_uses_directional_radiance_for_visible_facets(
    axis_facets, crater_coefficients, mode,
):
    material = LambertMaterial(
        100.0, albedo=0.15, emissivity=0.85,
        opening_angle=0.8, covering_factor=0.6, beaming_strength=1.0,
    )
    facets = axis_facets[:2] + [Facet(axis_facets[0].vertices[::-1])]
    scene = ConvexScene(
        Body(facets, material, 4.0), 1.0, phase_angle=np.pi / 4,
        pole=(0.0, np.pi / 2),
    )
    time, wavelength = 0.25, 5.0
    area = scene.projected_area(time)[:, 0]
    radiance = scene.thermal_radiance(time, wavelength * 1e-6)[:, 0, 0]
    expected = np.where(area > 0.0, radiance, 0.0)
    isotropic = scene.isotropic_thermal_radiance(
        time, wavelength * 1e-6,
    )[:, 0, 0]
    upper = 1.1 * expected.max()

    patches = make_patches(
        scene, time, mode=mode, cmap='viridis', wavelength=wavelength,
        norm=Normalize(vmin=0.0, vmax=upper),
    )

    assert np.any(area == 0.0)
    assert not np.allclose(expected[area > 0.0], isotropic[area > 0.0])
    actual = np.asarray(patches.get_array()).ravel()
    assert_allclose(actual, expected)
    assert_allclose(actual[area == 0.0], 0.0)


@pytest.mark.parametrize(
    'mode', ['thermal', 'radiance', 'visible', 'reflected'],
)
def test_radiance_colors_are_independent_of_facet_area(mode):
    triangle = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, -1.0, 0.0]])
    facets = [Facet(triangle), Facet(2.0 * triangle + [3.0, 0.0, 0.0])]
    material = LambertMaterial(100.0, albedo=0.15, emissivity=0.85)
    scene = ConvexScene(
        Body(facets, material, 4.0), 1.0, phase_angle=np.pi / 2,
        pole=(0.0, np.pi / 2),
    )
    time, wavelength = 0.25, 5.0
    if mode in ('thermal', 'radiance'):
        radiance = scene.thermal_radiance(time, wavelength * 1e-6)[:, 0, 0]
    else:
        radiance = material.reflected_radiance(
            irradiance=scene.solar_flux * scene.thermal_input_factor(time),
            solar_mu=scene.solar_mu(time),
            observer_mu=scene.observer_mu(time),
            relative_azimuth=scene.relative_azimuth(time),
        )[:, 0]
    upper = 1.1 * radiance.max()

    patches = make_patches(
        scene, time, mode=mode, cmap='viridis', wavelength=wavelength,
        norm=Normalize(vmin=0.0, vmax=upper),
    )

    assert_allclose(scene.body.areas[1], 4.0 * scene.body.areas[0])
    assert np.all(radiance > 0.0)
    assert_allclose(radiance[0], radiance[1])
    actual = np.asarray(patches.get_array()).ravel()
    assert_allclose(actual, radiance)
    colors = patches.to_rgba(actual)
    assert_allclose(colors[0], colors[1])


@pytest.fixture
def scalar_scene(axis_facets):
    """A scene with nonuniform scalar values for color mapping."""

    return ConvexScene(
        Body(axis_facets, LambertMaterial(100.0), 4.0), 1.0,
    )


def test_scalar_mapping_spans_the_data_range(scalar_scene):
    expected = scalar_scene.surface_temperature(0.25).ravel()

    patches = make_patches(
        scalar_scene, 0.25, mode='temperature', percentile=(0.0, 100.0),
    )

    actual = np.asarray(patches.get_array()).ravel()
    assert_allclose(actual, expected)
    assert_allclose(patches.norm(expected.min()), 0.0)
    assert_allclose(patches.norm(expected.max()), 1.0)


def test_caller_norm_fills_missing_limit_from_selected_percentiles(
    scalar_scene,
):
    norm = Normalize(vmin=-20.0)
    expected_upper = np.percentile(
        scalar_scene.surface_temperature(0.25), 90.0,
    )

    patches = make_patches(
        scalar_scene, 0.25, mode='temperature', norm=norm,
        percentile=(10.0, 90.0),
    )

    assert patches.norm is norm
    assert norm.vmin == -20.0
    assert_allclose(norm.vmax, expected_upper)


def test_explicit_percentiles_set_scalar_color_limits(scalar_scene):
    expected = np.percentile(
        scalar_scene.surface_temperature(0.25), (20.0, 80.0),
    )

    patches = make_patches(
        scalar_scene, 0.25, mode='temperature', percentile=(20.0, 80.0),
    )

    assert_allclose(patches.get_clim(), expected)


def test_asinh_norm_controls_rendered_colors_and_colorbar(
    scalar_scene, patch_axes,
):
    norm = AsinhNorm(linear_width=20.0, vmin=0.0, vmax=400.0)
    values = scalar_scene.surface_temperature(0.25).ravel()
    patches = make_patches(
        scalar_scene, 0.25, mode='temperature', cmap='viridis', norm=norm,
    )
    patch_axes.add_collection3d(patches)
    colorbar = patch_axes.figure.colorbar(patches, ax=patch_axes)
    patch_axes.figure.canvas.draw()

    assert patches.norm is norm
    assert colorbar.mappable is patches
    assert colorbar.norm is norm
    assert_allclose(np.asarray(patches.get_array()).ravel(), values)
    actual = np.asarray(patches.get_facecolor())
    expected = colormaps['viridis'](norm(values))
    assert_allclose(sorted(actual.tolist()), sorted(expected.tolist()))


@pytest.mark.parametrize('options', [{'facecolor': 'red'}, {'color': 'red'}])
def test_scalar_mapping_preserves_explicit_colors(
    scalar_scene, patch_axes, options,
):
    patches = make_patches(
        scalar_scene, 0.25, mode='temperature',
        norm=AsinhNorm(linear_width=20.0), **options,
    )
    patch_axes.add_collection3d(patches)
    patch_axes.figure.canvas.draw()

    assert patches.get_array() is None
    assert_allclose(
        patches.get_facecolor(),
        [to_rgba('red')] * len(scalar_scene.body.facets),
    )
