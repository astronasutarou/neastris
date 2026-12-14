# A tilted tetrahedron

A hot facet can be invisible. Tilt the spin axis of a regular tetrahedron
so its base receives steady sunlight while the observer sees it edge-on.

[Tutorial 03 · Full notebook on GitHub](https://github.com/astronasutarou/neastris/blob/9026e1adb8fbc4638b3df98e02b1fd3735ebde92/notebook/tutorial_03_pyramid_body.ipynb)

## Orient the four facets

`create_pyramid_body` places one vertex on model +z. The opposite face
is facet 0. A pole longitude of π and latitude of π/3 tilt the spin axis
30° from scene +z toward −x. The observer remains along +y.

```python
import numpy as np

from neastris import ConvexScene
from neastris.body import create_pyramid_body

body = create_pyramid_body(thermal_inertia=100)
scene = ConvexScene(body, distance=1.0, pole=(np.pi, np.pi / 3))
t = np.linspace(0, body.rotation_period, 600, endpoint=False)
heating = scene.thermal_input_factor(t)
print(heating.mean(axis=1).round(3))            # [0.5   0.182 0.182 0.182]
print(scene.equilibrium_temperature.round(1))  # K
```

The base normal points opposite the spin axis. Its solar cosine stays at
0.5. The three sides alternate between day and night at intervals offset
by one third of the rotation period. Their common equilibrium temperature
is about 257 K, compared with 331 K for the base.

![The base temperature is constant while three identical side temperatures peak a third of a turn apart.](../assets/figures/t03-3.png)

## Check which facets contribute

```python
area = scene.projected_area(t)
np.testing.assert_allclose(area[0], 0, atol=1e-12)
intensity = scene.thermal_intensity(t, [5e-6, 20e-6]).sum(axis=0)
np.testing.assert_allclose(intensity, np.roll(intensity, 200, axis=0))
```

![Three thermal peaks per turn compared with six maxima in projected area.](../assets/figures/t03-4.png)

The three sides exchange roles every 33.3 s, so the summed intensity
repeats on that interval. Total projected area has another symmetry.
Viewing a convex body from opposite directions gives the same silhouette
area. Combined with the threefold symmetry this gives an area period
of 16.7 s. The heating histories break this extra symmetry in the light
curves.
