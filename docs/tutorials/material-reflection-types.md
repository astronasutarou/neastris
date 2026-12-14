# Comparing reflection laws

How much can the time of maximum reflected light change if only the
reflection law changes? Keep the [tilted spheroid](thermal-inertia.md),
observer and albedo fixed. Compare the Lambert and Lommel–Seeliger laws
with an equal mixture of the two.

[Tutorial 11 · Full notebook on GitHub](https://github.com/astronasutarou/neastris/blob/9026e1adb8fbc4638b3df98e02b1fd3735ebde92/notebook/tutorial_11_material_reflection_types.ipynb)

## Replace the material

The bidirectional reflectance distribution function (BRDF) relates incoming
irradiance to reflected radiance in a given direction. A Lambert surface
has a constant BRDF. The Lommel–Seeliger (LS) law weights oblique
illumination and viewing more heavily through a factor proportional to
the reciprocal of the sum of the incidence and emergence cosines.

All three [materials](../references/materials.md) have the same mean
reflectance of 0.15 under isotropic illumination. The shape builder
supplies the Lambert material. Replace the material in two copies of the
scene and explicitly set the Lambert fraction of the mixture to 0.5.

```python
import numpy as np

from neastris import ConvexScene, LommelSeeligerMaterial, LSLMaterial
from neastris.body import create_spherical_body

body = create_spherical_body(
    nside=100, thermal_inertia=100, rotation_period=100,
    transform_matrix=np.diag([3.0, 1.0, 1.0]),
)
lambert = ConvexScene(body, distance=1.0, pole=(np.pi / 3, np.pi / 3))
ls = lambert.with_updated_params(
    material=LommelSeeligerMaterial(thermal_inertia=100),
)
mixed = lambert.with_updated_params(
    material=LSLMaterial(thermal_inertia=100, lambert_fraction=0.5),
)
```

## Check the mixed light curve

Sum the contributions of all illuminated and visible facets. The result
is radiant intensity integrated over wavelength, in W/sr. For a fixed
shape and geometry the intensity is linear in the BRDF, so the mixed
curve should lie halfway between the two pure curves at every time.

```python
def reflected(times):
    return np.stack([
        model.reflected_intensity(times).sum(axis=0)
        for model in (lambert, ls, mixed)
    ])

times = np.linspace(-20, 180, 2000)
curves = reflected(times)
np.testing.assert_allclose(curves[2], (curves[0] + curves[1]) / 2)
```

![Reflected light curves over two rotations. The LS curve has stronger shoulders, with the mixture halfway between LS and Lambert.](../assets/figures/t11-1.png)

## Measure the first peak

Select the same 45 s window for all three curves. Estimate the peak time
by weighting each sample by intensity raised to the 16th power, which
concentrates the weight near the maximum. For the width, use intensity
itself as the weight so the shoulders contribute.

```python
window = np.linspace(0, 45, 2000)
for curve in reflected(window):
    peak = np.average(window, weights=curve**16)
    width = np.sqrt(np.average((window - peak)**2, weights=curve))
    print(f'{peak:.2f} s, {width:.2f} s')
```

| Reflection law | Estimated peak time (s) | RMS width (s) |
| --- | ---: | ---: |
| Lambert | 20.55 | 9.79 |
| Lommel–Seeliger | 20.86 | 10.21 |
| Equal mixture | 20.70 | 10.02 |

The width measures the root mean square time from the estimated peak
within this window. It includes the nonzero intensity at minimum light.
In this geometry LS gives a peak about 0.31 s later than Lambert.
Reflection responds instantly to illumination. The change in timing
comes from the different weights assigned to oblique facets as the
body rotates.
