# An elongated spheroid

Stretch a unit sphere by a factor of three along the model x axis. A
smooth spheroid with these semiaxes presents an area of π m² when seen
end-on and 3π m² when seen broadside. Use these two limits to check the
triangulation before computing the light curve.

[Tutorial 04 · Full notebook on GitHub](https://github.com/astronasutarou/neastris/blob/9026e1adb8fbc4638b3df98e02b1fd3735ebde92/notebook/tutorial_04_spheroidal_body.ipynb)

## Compare a mesh with a smooth surface

`nside=100` gives 201 points on a Fibonacci sphere. The transformation
stretches the point set before triangulation. The model rotates every
100 s with the observer in its equatorial plane.

```python
import numpy as np

from neastris import ConvexScene
from neastris.body import create_spherical_body

body = create_spherical_body(
    nside=100, thermal_inertia=100, transform_matrix=np.diag([3, 1, 1]),
)
scene = ConvexScene(body, distance=1.0, pole=(np.pi, np.pi / 2))
t = np.linspace(0, body.rotation_period, 500, endpoint=False)
area = scene.projected_area(t).sum(axis=0)
print(len(body.facets), area.min().round(2), area.max().round(2))
```

The 398 planar facets give about 3.09–9.29 m². Increasing `nside` brings
the area closer to the smooth limit. A half-turn presents essentially
the same silhouette, so expect two maxima per rotation.

## Locate the emitting regions

```python
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

intensity = scene.thermal_intensity(t, [5e-6, 20e-6]).sum(axis=0)
print(intensity.shape)  # (500, 2)

fig = plt.figure(figsize=(9, 5), layout='constrained')
panels = [
    ('lambert', Normalize(0, 1), 'Solar heating factor'),
    ('temperature', Normalize(120, 320), 'Surface temperature (K)'),
]
for i, (mode, norm, label) in enumerate(panels, start=1):
    ax = fig.add_subplot(1, 2, i, projection='3d', proj_type='ortho')
    patches = scene.patches(10.0, mode=mode, norm=norm)
    ax.add_collection3d(patches)
    ax.set(xlim=(-3, 3), ylim=(-3, 3), zlim=(-3, 3))
    ax.set_box_aspect((1, 1, 1), zoom=2.95)
    ax.view_init(elev=15, azim=45)
    ax.set_axis_off()
    fig.colorbar(patches, ax=ax, orientation='horizontal', label=label)
plt.show()
```

![The illuminated area and warm region on a rotating spheroid at 10 seconds have different boundaries.](../assets/figures/t04-5.png)

The left map shows the instantaneous heating factor. The right map shows
temperature. Heat stored during the day keeps some dark facets warm.
Each panel uses its own color limits. Changing the camera in Matplotlib
leaves the simulated observer at +y.

![Thermal and reflected light curves have two peaks per rotation with maxima displaced from the projected area maximum.](../assets/figures/t04-4.png)

The notebook normalizes each curve by its own maximum. Projected area
sets the range of visible surface, while temperature determines how
strongly each visible facet contributes at a given wavelength. To map
that contribution per unit projected area, use
[`scene.patches`](../references/scenes.md#facet-maps) with
`mode='thermal', wavelength=5` for 5 μm.
