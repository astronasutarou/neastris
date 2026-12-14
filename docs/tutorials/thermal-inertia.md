# Thermal inertia and infrared colors

How much of a thermal light curve survives when the surface temperature
barely changes over a rotation? Fix the [observing geometry](geometric-configuration.md)
and vary the thermal inertia Γ, which measures the resistance of the
surface temperature to changes in heating.

[Tutorial 10 · Full notebook on GitHub](https://github.com/astronasutarou/neastris/blob/9026e1adb8fbc4638b3df98e02b1fd3735ebde92/notebook/tutorial_10_thermal_inertia.ipynb)

## Sweep the thermal inertia

Use a 100 s rotation period and a pole at longitude and latitude π/3.
The observer lies along +y. The scan covers 11 values from 1 to 10,000
J/(m²·K·√s). The albedo and emissivity stay fixed, so each facet has
the same mean absorbed solar flux and zeroth-order equilibrium
temperature throughout the scan.

```python
import numpy as np

from neastris import ConvexScene
from neastris.body import create_spherical_body

body = create_spherical_body(
    nside=100, thermal_inertia=100, rotation_period=100,
    transform_matrix=np.diag([3.0, 1.0, 1.0]),
)
reference = ConvexScene(body, distance=1.0, pole=(np.pi / 3, np.pi / 3))
times = np.linspace(-20, 180, 500)
wavelengths = np.array([2, 5, 20]) * 1e-6
inertias = np.logspace(0, 4, 11)

curves = []
for gamma in inertias:
    scene = reference.with_updated_params(thermal_inertia=gamma)
    curves.append(scene.thermal_intensity(times, wavelengths).sum(axis=0))
intensity = np.stack(curves)
print(intensity.shape)  # (11, 500, 3)
```

Increasing Γ damps the temperature oscillations of a
[single facet](single-facet.md) and delays its response to heating.
The body also presents a changing projected area to the observer. To
quantify how the two effects combine, measure the peak-to-peak range
over time at each wavelength.

```python
amplitude = np.ptp(intensity, axis=1)
print((amplitude[-1] / amplitude[0]).round(3))  # [0.007 0.182 0.852]
```

![The short-wavelength peaks weaken with increasing thermal inertia while 20 μm modulation persists.](../assets/figures/t10-2.png)

Color encodes log₁₀ Γ in the units above. Each panel uses a common
amplitude scale after subtracting each curve's mean. Successive curves
are offset by 0.25. At 2 μm, the hottest facets dominate and the range
falls to less than 1% of its initial value. At 20 μm, it retains about
85%. Cooler facets contribute more at this wavelength, and rotation
changes the projected areas of facets with different baseline temperatures.

## Follow the color over a rotation

Use the original intensities to form two monochromatic magnitude
differences. Subtract each time average to isolate rotational variation.
These colors use the spectral intensity at individual wavelengths and
do not include any filter response.

```python
color = -2.5 * np.log10(intensity[:, :, 1:] / intensity[:, :, :-1])
color -= color.mean(axis=1, keepdims=True)
x = color[:, :, 0]  # 5 μm relative to 2 μm
y = color[:, :, 1]  # 20 μm relative to 5 μm
print(np.ptp(y[[0, -1]], axis=1).round(3))  # [1.754 0.009] mag
```

![Centered 20-to-5 μm color versus 5-to-2 μm color. The loops shrink as thermal inertia increases.](../assets/figures/t10-3.png)

Plotting `y` against `x` in time order gives a loop when the two colors
vary out of step. At the largest Γ the 20-to-5 μm color varies by only
0.009 mag, even though the 20 μm intensity still varies appreciably.
