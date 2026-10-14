"""Checks for scene polygon coloring and Matplotlib drawing options."""

from unittest.mock import Mock

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from numpy.testing import assert_allclose

from neastris import Body, ConvexScene, LambertMaterial
from neastris.scene.visualize import make_patches


@pytest.fixture
def patch_axes():
    """An independent 3D figure rendered without a GUI."""

    figure = Figure()
    FigureCanvasAgg(figure)
    return figure.add_subplot(projection='3d')


@pytest.mark.parametrize(
    'mode',
    [
        'normal',
        'temperature',
        'solar',
        'observer',
        'radiance',
        'intensity',
        'visible',
    ],
)
@pytest.mark.parametrize('facet_count', [1, 3])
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
    assert np.all(np.isfinite(colors))
    assert np.all((colors >= 0.0) & (colors <= 1.0))
    assert_allclose(patches.get_edgecolor(), [to_rgba('black')])
    assert_allclose(patches.get_linewidth(), [0.0])


def test_scene_patches_forwards_visualization_arguments(
    axis_facets,
    monkeypatch,
):
    scene = ConvexScene(Body(axis_facets, LambertMaterial(100.0), 4.0), 1.0)
    make_collection = Mock(return_value=object())
    monkeypatch.setattr('neastris.scene.base.make_patches', make_collection)
    options = {
        'edgecolors': 'blue',
        'linewidths': 2.0,
        'vmin': 200.0,
        'vmax': 400.0,
    }

    patches = scene.patches(
        0.25,
        mode='temperature',
        cmap='viridis',
        wavelength=8.0,
        percentile=(10.0, 90.0),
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


@pytest.mark.parametrize('mode', ['int', 'vis', ''])
def test_scene_patches_reject_incomplete_mode_names(axis_facets, mode):
    scene = ConvexScene(Body(axis_facets, LambertMaterial(100.0), 4.0), 1.0)

    with pytest.raises(ValueError, match='Unsupported mode'):
        scene.patches(mode=mode)
