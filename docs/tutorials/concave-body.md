# Shadowing and heating in a recess

Does shadowing always cool a cavity wall? Use the same eight triangles
twice, first treating the facets independently, then allowing them to
block sunlight and exchange thermal radiation.

[Tutorial 07 · Full notebook on GitHub](https://github.com/astronasutarou/neastris/blob/9026e1adb8fbc4638b3df98e02b1fd3735ebde92/notebook/tutorial_07_concave_body.ipynb)

## Build the comparison

The recessed square pyramid is 1 m tall with a 1 m wide opening. Facets
0–3 form the exterior. Facets 4–7 line the recess. `ConvexScene` supplies
a deliberately simplified control. Use `Scene` for the physical calculation.

```python
import numpy as np

from neastris import ConvexScene, Scene
from neastris.body import create_concave_body

body = create_concave_body(
    thermal_inertia=100, transform_matrix=0.5 * np.eye(3),
)
settings = dict(distance=1.0, pole=(np.pi, np.pi / 2))
independent = ConvexScene(body, **settings)
coupled = Scene(body, **settings)
```

![The outer faces and four walls of the recessed base at 45 and 65 seconds.](../assets/figures/t07-1.png)

Color represents the direction of each facet normal. The walls facing
into the recess have normals pointing out of the solid.

## Compare a wall with an exterior facet

`Scene` traces rays to estimate the sunlit fraction of each triangle.
For thermal exchange it checks the line of sight between each pair of
facet centroids. The contribution from a visible neighbor depends on
its emitting area, both incidence cosines and the inverse square of
the separation. This coupling enters the mean heat balance and the
response at each harmonic.

```python
t = np.linspace(0, body.rotation_period, 500, endpoint=False)
for model in (independent, coupled):
    illumination = model.thermal_input_factor(t)
    print(illumination[[3, 6]].mean(axis=1).round(3))
    print(model.equilibrium_temperature[[3, 6]].round(1))
```

![Facet 3 follows the independent solution, while facet 6 warms and facets 5 and 7 cool during parts of the rotation.](../assets/figures/t07-3.png)

The pale curves show independent facets. The dashed curves include
shadowing and radiative exchange. Exterior facet 3 barely changes.
Wall 6 receives less direct sunlight, yet its equilibrium temperature
rises from about 282.4 to 293.2 K. Radiation from neighboring walls
more than compensates for the lost sunlight.

## Check the disk-integrated effect

```python
def signal(model):
    return model.thermal_intensity([55, 65], [5e-6, 20e-6]).sum(axis=0)

print((signal(coupled) / signal(independent)).round(3))
```

Rows are times in seconds and columns are wavelengths in micrometers.
At 55 s, occultation reduces the intensity. At 65 s, warmer walls are
visible and both ratios exceed one. The shorter wavelength is more
sensitive to this temperature change. See [A sphere with a pit](../examples/sphere-with-pit.md)
for a curved cavity reconstructed from point samples.
