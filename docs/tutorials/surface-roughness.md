# Crater shadowing and thermal beaming

A convex asteroid can have craters smaller than a single mesh facet.
Use the [material model](../references/materials.md) to describe these
unresolved craters. Comparing smooth and rough surfaces on the same mesh
isolates how roughness changes reflection, temperature and thermal emission.

[Tutorial 12 · Full notebook on GitHub](https://github.com/astronasutarou/neastris/blob/9026e1adb8fbc4638b3df98e02b1fd3735ebde92/notebook/tutorial_12_surface_roughness.ipynb)

## Add hemispherical craters

Stretch a Fibonacci sphere along y to make a spheroid with semiaxes of
1, 2 and 1 m. Both scenes use the same 3,998 facets, 100 s rotation
period and thermal inertia of 100 J/(m²·K·√s). The Sun lies along
+x and the observer along +y. The outer mesh remains convex, so
`ConvexScene` applies to both surfaces.

```python
import numpy as np

from neastris import Body, ConvexScene, LambertMaterial
from neastris.geometry import fibonacci_sphere, tessellation

vertices = tessellation(fibonacci_sphere(1000, y_scale=2))
body = Body(vertices, LambertMaterial(thermal_inertia=100), 100.0)
smooth = ConvexScene(body, distance=1.0)
rough = smooth.with_updated_params(
    opening_angle=np.pi / 2,
    covering_factor=1.0,
    beaming_strength=1.0,
)
```

The opening **half-angle** of π/2 gives a hemisphere. A covering factor
of one means crater openings occupy the entire projected area of each
facet. Increasing `beaming_strength` weakens the coupling between crater
walls and the subsurface heat bath, allowing larger wall temperature
contrasts. The thermal inertia of the facet stays fixed.

## Compare reflected light and surface temperature

```python
times = np.linspace(-20, 180, 200)
for scene in (smooth, rough):
    reflected = scene.reflected_intensity(times).sum(axis=0)
    emissivity = scene.body.material.effective_emissivity
    hottest = scene.surface_temperature(10.0).max()
    print(f'{reflected.mean():.2f} W/sr, {emissivity:.4f}, {hottest:.2f} K')
```

| Surface | Sample mean reflected intensity (W/sr) | Effective emissivity | Maximum facet temperature at 10 s (K) |
| --- | ---: | ---: | ---: |
| Smooth | 62.96 | 0.8500 | 320.01 |
| Cratered | 11.68 | 0.9189 | 314.22 |

![At a phase angle of π/2 the cratered body reflects less light toward the observer throughout the rotation.](../assets/figures/t12-2.png)

Here the crater rims hide some of the illuminated walls from the observer.
The reflection correction includes multiple scattering within the craters,
so it can exceed one in other viewing geometries.

The intrinsic wall emissivity remains 0.85. Radiative exchange within the
cavity raises the effective emissivity per unit opening area, lowering the
equilibrium temperature for a given absorbed power. The scene returns one
representative temperature per facet. The [spherical crater example](../examples/spherical-crater-model.md)
shows how to inspect individual wall temperatures.

## Vary crater coverage

Thermal beaming is the directional redistribution of thermal emission
by walls with different temperatures and viewing angles. Changing the
coverage affects both the facet temperature and the angular distribution
of the emerging radiation. Compare the peak-to-peak range relative to
the mean at 3, 5 and 20 μm.

```python
wavelengths = np.array([3, 5, 20]) * 1e-6
curves = []
for coverage in np.linspace(0, 1, 5):
    scene = rough.with_updated_params(covering_factor=coverage)
    intensity = scene.thermal_intensity(times, wavelengths).sum(axis=0)
    curves.append(intensity / intensity.mean(axis=0))

ranges = np.ptp(np.stack(curves), axis=1)
print(ranges[[0, -1]].round(3))
```

![Mean-normalized thermal light curves as crater coverage increases from zero to one at 3, 5 and 20 μm.](../assets/figures/t12-7.png)

Successive curves are offset by 0.1 for display. At 3 μm the fractional
range falls from 1.095 to 0.897 as coverage increases from zero to one.
At 20 μm it rises slightly from 0.696 to 0.708. A single multiplier
applied to the smooth light curve would leave these ranges unchanged.
