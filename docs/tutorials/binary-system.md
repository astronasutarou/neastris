# Mutual shadowing in a binary system

An eclipse changes the sunlight reaching a surface. An occultation hides
part of that surface from the observer. At a phase angle of 90°, the two
events occur a quarter of a rotation apart. We can distinguish them by
comparing the light curves with the projected area.

[Tutorial 08 · Full notebook on GitHub](https://github.com/astronasutarou/neastris/blob/9026e1adb8fbc4638b3df98e02b1fd3735ebde92/notebook/tutorial_08_binary_system.ipynb)

## Set up two co-rotating components

The spheres have radii of 1 and 0.5 m, with centers at (−0.4, 0, 0) and
(1.6, 0, 0) m. Their surfaces are separated by 0.5 m. Each mesh is convex,
but the combined body requires `Scene` because the components block rays
from each other.

```python
import numpy as np

from neastris import Scene
from neastris.body import create_binary_body

body = create_binary_body(nside=251, thermal_inertia=10)
scene = Scene(body, distance=1.0)
print(len(body.facets), body.rotation_period)  # 2004 100.0
```

The two components share a single material and rotate rigidly about the
model z axis. This represents a synchronized configuration. There are no
independent spins or orbital integration. The notebook uses 1,002 facets
per sphere. Try `nside=20` for a faster first run, then restore the higher
resolution to study the shadow.

![Direct heating on the larger sphere changes as the smaller sphere moves out of the solar line of sight.](../assets/figures/t08-3.png)

At 0 s, the smaller sphere lies along +x, between the Sun and the larger
one. The dark patch in the left panel is the shadow. The map shows
`thermal_input_factor`, so it measures direct heating before absorption.

## Separate illumination from visibility

```python
t = np.linspace(-20, 180, 1000)
area = scene.projected_area(t).sum(axis=0)
reflected = scene.reflected_intensity(t).sum(axis=0)
thermal = scene.thermal_intensity(t, [5e-6, 20e-6]).sum(axis=0)
curves = np.column_stack((area, reflected, thermal))
normalized = curves / curves.max(axis=0)
```

![The reflected and thermal curves show an early double dip, followed by dimming near 50 and 75 seconds.](../assets/figures/t08-5.png)

Each curve is scaled to its own maximum. Follow the first 100 s of the plot.

| Time | Cause of the light loss | Diagnostic |
| --- | --- | --- |
| ≈ 8 s | The smaller sphere's shadow crosses the visible part of the larger sphere. | Reflected light falls before the projected area reaches its minimum. |
| ≈ 18 s | The smaller sphere passes in front of a bright part of the larger sphere. | The loss of light can peak before the centers align at 25 s. |
| ≈ 50 s | The larger sphere eclipses the smaller one. | The smaller sphere receives little direct sunlight but remains visible. |
| ≈ 75 s | The larger sphere occults the smaller one. | Projected area falls even if the hidden facets are warm. |

The thermal response depends on past illumination and radiative exchange.
To check whether a narrow dip is resolved, vary the mesh resolution and
the [scene sampling and Fourier order](../references/scenes.md#constructors)
separately.
