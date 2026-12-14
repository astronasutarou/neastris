# Quick start

Compute surface temperatures and two thermal light curves for a spherical
asteroid at 1 au. After [installation](installation.md), run the Python
blocks in order in one session.

## Sample one rotation

The unit sphere has a four-hour period. `nside=16` places 33 points on
the sphere and gives 62 triangular facets. The default material has
thermal inertia 100 J/(m²·K·√s), albedo 0.15 and emissivity 0.85.

```python
import numpy as np

from neastris import ConvexScene
from neastris.body import create_spherical_body

body = create_spherical_body(nside=16, rotation_period=4 * 3600.0)
scene = ConvexScene(body, distance=1.0)
times = np.linspace(0, body.rotation_period, 24, endpoint=False)
temperature = scene.surface_temperature(times)
print(temperature.shape)  # (62, 24)
```

`ConvexScene` prepares a periodic solution for uniform rotation about
model +z. Sunlight comes from +x and the default observer is on +y.
The sample times are in seconds. Excluding the endpoint avoids counting
the first orientation twice. Each row of `temperature` follows a facet,
and `temperature[:, 0]` gives the full surface in kelvin at time zero.

## Sum the light from visible facets

```python
wavelengths = np.array([5.0, 20.0]) * 1e-6  # meters
intensity = scene.thermal_intensity(times, wavelengths)
light_curves = intensity.sum(axis=0)
print(intensity.shape, light_curves.shape)  # (62, 24, 2) (24, 2)
print(light_curves[0].round(2))             # [8.19 7.16]
```

The last two numbers are the spectral radiant intensities toward the
observer at 5 and 20 μm at time zero. The units are W/(sr·μm) for
mesh coordinates in meters. Each facet's visible projected area is
already included. The sum removes only the facet axis, so
`light_curves[:, 0]` is the complete 5 μm light curve.

## Change one physical parameter

Bodies, materials and scenes are immutable. Make a second scene with
twice the thermal inertia. Compare the largest day-to-night temperature
range among the facets at the same 24 times.

```python
higher = scene.with_updated_params(thermal_inertia=200.0)
for model in (scene, higher):
    ranges = np.ptp(model.surface_temperature(times), axis=1)
    print(round(ranges.max(), 1))
```

The largest sampled range drops from 179.3 to 141.8 K. Increasing thermal
inertia reduces the temperature swing. To see the delay between solar
heating and emission, follow [a single facet](tutorials/single-facet.md).

For a mesh with shadows cast by other facets, use
[`Scene`](tutorials/concave-body.md). For repeated calculations, see
[saving and restoring a scene](tutorials/scene-export.md).
