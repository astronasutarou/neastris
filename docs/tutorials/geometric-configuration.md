# Observing geometry and spin axis

A change in thermal brightness can come from a change in the visible area
alone. Use the [elongated spheroid](spheroidal-body.md) to separate the
effects of moving the observer and tilting the spin axis.

[Tutorial 09 · Full notebook on GitHub](https://github.com/astronasutarou/neastris/blob/9026e1adb8fbc4638b3df98e02b1fd3735ebde92/notebook/tutorial_09_geometric_configuration.ipynb)

## Set the reference geometry

Stretch a unit sphere along the model x axis to give semiaxes of 3, 1 and
1 m. The 398 facets rotate about +z once every 100 s. In the
[scene frame](../references/conventions.md) the Sun lies along +x. The
reference observer looks from +y, at a signed phase angle of π/2.

```python
import numpy as np

from neastris import ConvexScene
from neastris.body import create_spherical_body

body = create_spherical_body(
    nside=100, thermal_inertia=100, rotation_period=100,
    transform_matrix=np.diag([3.0, 1.0, 1.0]),
)
reference = ConvexScene(body, distance=1.0, pole=(0.0, np.pi / 2))
times = np.linspace(-20, 180, 200)
wavelengths = np.array([2, 5, 20]) * 1e-6

def light_curve(**geometry):
    scene = reference.with_updated_params(**geometry)
    return scene.thermal_intensity(times, wavelengths).sum(axis=0)
```

Each call builds a scene with the requested geometry and leaves the
reference unchanged. Summing over facets gives an array of shape
`(200, 3)` in W/(sr·μm), with one column per wavelength.

## Move the observer

Vary the phase angle from −π/2 through zero to +π/2. These three
directions correspond to −y, +x and +y. The surface temperatures are
identical in all 51 scenes. The observer sees different facets and
different projected areas.

```python
angles = np.linspace(-np.pi / 2, np.pi / 2, 51)
by_phase = np.stack([light_curve(phase_angle=a) for a in angles])
print(by_phase.shape)  # (51, 200, 3)
print(np.ptp(by_phase[[0, -1], :, 1], axis=1).round(2))  # [ 4.69 13.02]
```

At 5 μm, the peak-to-peak variation is nearly three times as large from
+y as from −y. Thermal inertia shifts the warmest regions away from local
noon. The two views weight the morning and afternoon sides differently.

![Thermal light curves at 2, 5 and 20 μm as the observer moves from −y to +y.](../assets/figures/t09-2.png)

The horizontal axis counts rotations, with approximately two maxima per
turn. For each wavelength, the plot subtracts each curve's mean, divides
by the largest peak-to-peak range in that panel and offsets successive
curves by 0.05. Compare modulation amplitudes within a panel. Use the
original intensities to compare brightness across wavelengths.

## Tilt the spin axis

Keep the observer along +y. The two entries of `pole` are longitude and
latitude in radians. Scan latitude twice, first at longitude zero and then
at π/4.

```python
def scan_latitude(longitude):
    return np.stack([light_curve(pole=(longitude, b)) for b in angles])

along_xz = scan_latitude(0.0)
oblique = scan_latitude(np.pi / 4)

sunward = reference.with_updated_params(pole=(0.0, 0.0))
print(np.ptp(sunward.surface_temperature(times), axis=1).max())  # 0.0 K
print(np.ptp(along_xz[25, :, 1]).round(2))  # 17.82 W/(sr·μm)
```

![Latitude scan at longitude zero. The middle curve represents a pole pointing toward the Sun.](../assets/figures/t09-3.png)

At longitude zero the observer always sees the equator edge-on. At the
middle latitude, the pole points directly at the Sun. Each facet then
has steady illumination and temperature, yet its projected area varies
as the body rotates. This produces the 5 μm modulation measured above.

At longitude π/4 and latitude zero the spin axis is 45° from both the
Sun and observer. The latitude scan now changes both the solar heating
and the observer's angle to the spin axis.
