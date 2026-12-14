# Two sides of a triangle

Give the [single triangle](single-facet.md) a second face with the
opposite normal. The two sides have the same material and area. In
`ConvexScene` each has its own thermal solution, with no conduction
or radiative exchange between them.

[Tutorial 02 · Full notebook on GitHub](https://github.com/astronasutarou/neastris/blob/9026e1adb8fbc4638b3df98e02b1fd3735ebde92/notebook/tutorial_02_double_facet.ipynb)

## Check the half-period offset

The normals start along +x and −x. After 50 s the sides exchange
orientations. Use an even number of times so a half-period shift
corresponds to an integer number of samples.

```python
import numpy as np

from neastris import ConvexScene
from neastris.body import create_double_facet_body

body = create_double_facet_body(thermal_inertia=100)
scene = ConvexScene(body, distance=1.0)
t = np.linspace(0, body.rotation_period, 200, endpoint=False)
temperature = scene.surface_temperature(t)
np.testing.assert_allclose(temperature[1], np.roll(temperature[0], 100))
print(temperature.shape)  # (2, 200)
```

![Two temperature histories offset by half a rotation have the same mean and amplitude.](../assets/figures/t02-3.png)

## Add the two contributions

Sum the physical intensities before normalizing the curves. The visible
projected area is already included. Only one of the two facets can face
the observer at any instant.

```python
reflected = scene.reflected_intensity(t).sum(axis=0)
thermal = scene.thermal_intensity(t, [5e-6, 20e-6]).sum(axis=0)
area = scene.projected_area(t).sum(axis=0)
np.testing.assert_allclose(thermal[:100], thermal[100:], atol=1e-12)
expected_area = np.abs(np.sin(2 * np.pi * t / body.rotation_period))
np.testing.assert_allclose(area, expected_area, atol=1e-12)
```

![Two identical light-curve cycles in 100 s, with thermal emission continuing after reflected light vanishes.](../assets/figures/t02-4.png)

The intensity curves are each normalized to their peak. The projected
area ranges from 0 to 1 m². Between 25 and 50 s the observer sees a warm
face that has already turned away from the Sun. Its reflected light falls
to zero while its thermal emission persists. The full signal repeats
every 50 s even though each individual facet rotates in 100 s.
