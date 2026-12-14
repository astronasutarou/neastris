# Thermal response of a single facet

Start with a triangle that faces the Sun once per rotation. Follow the
energy from absorption through conduction to the light seen by an observer.
Compare the times of peak heating, peak temperature and peak
observed intensity.

[Tutorial 01 · Full notebook on GitHub](https://github.com/astronasutarou/neastris/blob/9026e1adb8fbc4638b3df98e02b1fd3735ebde92/notebook/tutorial_01_single_facet.ipynb)

## Follow the sunlight

The equilateral triangle has area 1 m². Its normal starts along +x, toward
the Sun. It rotates about +z with a period P of 100 s. At 1 au, the
absorbed flux is the solar irradiance times the absorbed fraction and the
positive part of the solar incidence cosine.

```python
import numpy as np

from neastris import ConvexScene
from neastris.body import create_single_facet_body

body = create_single_facet_body(thermal_inertia=100)
scene = ConvexScene(body, distance=1.0)
period = body.rotation_period
t = np.linspace(0, period, 1000, endpoint=False)
heating = scene.thermal_input_factor(t)[0]
absorbed = scene.thermal_input * heating  # W/m²
expected = np.maximum(np.cos(2 * np.pi * t / period), 0)
np.testing.assert_allclose(heating, expected, atol=1e-12)
```

Direct heating vanishes for half the period. The mean of this clipped
cosine is 1/π. At t = 0 the facet is already in a periodic thermal state.

## Compare the surface with the subsurface

The zeroth-order equilibrium temperature balances the **mean absorbed
flux** against thermal emission. Because emission varies as the fourth
power of temperature, the cycle-mean temperature also depends on the
amplitudes of the temperature oscillations. The model stores the
second-order correction in `temperature_shift`.

```python
surface = scene.surface_temperature(t)[0]
print(scene.equilibrium_temperature[0].round(2), surface.mean().round(2))
print(t[heating.argmax()], t[surface.argmax()])  # seconds

depth = np.array([0.0, 0.4, 2.0]) * 1e-3
profile = scene.temperature_profile(t, depth)[0]
np.testing.assert_allclose(profile[:, 0], surface)
print(np.ptp(profile, axis=0))  # peak-to-peak variation at each depth in K
```

The equilibrium value is about 295.66 K and the mean is about 294.53 K.
Heat storage delays the maximum until 8.8 s after local noon. The
skin depth is the distance over which the fundamental amplitude falls
by a factor of e. It equals √(αP/π), where α is the thermal diffusivity.
Here the skin depth is about 0.40 mm. At 2 mm the peak-to-peak variation
has fallen from 43.9 K at the surface to 0.28 K.

![Temperature profiles at ten rotation phases converge just below the dashed equilibrium line.](../assets/figures/t01-4.png)

## Compare the visible signals

The observer lies along +y. The facet faces the observer a quarter turn
after local noon. Measure where each signal peaks during that turn.

```python
reflected = scene.reflected_intensity(t)[0]
thermal = scene.thermal_intensity(t, [5e-6, 20e-6])[0]
peaks = np.column_stack((reflected, thermal)).argmax(axis=0)
print(t[peaks])  # reflected, 5 μm, 20 μm
```

![Normalized reflected and thermal signals compared with projected area over two rotations.](../assets/figures/t01-5.png)

Each intensity is divided by its own maximum in the figure. Reflected
light peaks at 12.5 s. The 5 μm signal peaks at 16.8 s, weighted toward
the hottest part of the cycle. The 20 μm signal peaks at 21.2 s, closer
to the maximum projected area at 25 s. Both thermal curves use the same
facet temperature.
