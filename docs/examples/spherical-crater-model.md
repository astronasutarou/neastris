# A spherical crater with a subsurface heat bath

How does heat exchange with the subsurface change the temperatures of
crater walls? Model a single hemispherical crater, then compare its
directional emission with the approximation used for
[unresolved surface roughness](../tutorials/surface-roughness.md).

[Example 02 · Full notebook on GitHub](https://github.com/astronasutarou/neastris/blob/9026e1adb8fbc4638b3df98e02b1fd3735ebde92/notebook/example_02_spherical_crater_model.ipynb)

## Sample the crater wall

The Sun has a zenith-angle cosine of 0.75 relative to the aperture normal.
Set the subsolar reference temperature to 300 K and the subsurface
temperature to 300 K divided by the fourth root of π, about 225.3 K.
The bath stays at that temperature throughout the calculation.

```python
import numpy as np

from neastris import LambertMaterial
from neastris.material.crater import SphericalCrater

T_ss = 300.0
crater = SphericalCrater(
    solar_mu=0.75,
    opening_angle=np.pi / 2,
    albedo=0.15,
    emissivity=0.85,
    coupling_coefficient=1.0,
    subsurface_temperature_ratio=np.pi ** (-0.25),
)

rng = np.random.default_rng(42)
phi = np.pi * rng.uniform(-1, 1, size=10_000)
mu = rng.uniform(0, 1, size=10_000)
theta = np.arccos(mu)
```

Uniform sampling in azimuth `phi` and cosine `mu` gives equal weight per
unit wall area for a hemisphere. The angle `theta` runs from zero at the
bottom to π/2 at the rim. The Sun lies toward +x, so the inward-facing
wall on the −x side receives the strongest direct illumination.

## Compare two temperature models

The dimensionless incidence factor `m0` vanishes in shadow. Even there,
scattered sunlight and thermal radiation from other walls contribute to
the instantaneous radiative equilibrium of
[Lagerros (1998), Eq. (18)](https://adsabs.harvard.edu/pdf/1998A%26A...332.1123L).
The method `u4` returns the fourth power of the temperature ratio
T/Tₛₛ for this solution. The heat-bath approximation `t1` returns the
ratio itself, expanded through second order about T/Tₛₛ = 1.

```python
direct_sun = crater.m0(theta, phi)
equilibrium = T_ss * crater.u4(theta, phi) ** 0.25
coupled = T_ss * crater.t1(theta, phi)
for field in (equilibrium, coupled):
    print(f'{field.min():.1f} to {field.max():.1f} K')
```

![Wall temperatures in radiative equilibrium and with a heat bath, shown on a shared temperature scale.](../assets/figures/e02-3.png)

The sampled range narrows from 234.8–324.9 K to 228.2–302.1 K. Here the
bath is cooler than even the coolest sampled wall, so heat flows into
the bath and the largest temperature change occurs on the sunlit side.
A wall cooler than the bath would instead gain heat. This prescription
uses a fixed reservoir and requires no time integration.

## Look toward and away from the Sun

Now specify **observer directions** with a zenith-angle cosine and an
azimuth relative to the Sun. At the same viewing inclination, compare
observers in the solar and opposite azimuths.

```python
reflection = crater.shadowing(0.75, np.array([0.0, np.pi]))
print(reflection)  # approximately [1.086, 0.146]
```

The first observer sees more illuminated wall. The ratio compares the
reflected intensity to that of a flat Lambert surface with the same
albedo and aperture area. It can exceed one.

## Compare direct integration and the fitted beaming pattern

Reuse the 10,000 pairs as directions uniform in solid angle. The direct
calculation takes **wavelength times reference temperature** in m·K.
It averages emission from visible wall elements and preserves a trailing
wavelength axis. Evaluate directions in batches to limit memory use.

```python
wavelengths = np.array([2, 5, 10, 20, 50]) * 1e-6
intensity = np.concatenate([
    crater.intensity(mu[i:i + 500], phi[i:i + 500], wavelengths * T_ss)
    for i in range(0, mu.size, 500)
])
projected = intensity / (2 * intensity.mean(axis=0))
```

The normalization makes the integral of each column over the hemisphere
approximately π. This **projected beaming factor** already includes the
emergence cosine. Multiplying by that cosine again would underestimate
the emission at oblique angles.

To evaluate the fitted pattern, use a fully cratered
[Lambert material](../references/materials.md). Setting `beaming_strength`
to one passes the bath coupling through unchanged. Here we supply the
coupling directly, so the material's thermal inertia does not set it.
This interface takes wavelengths in meters and temperature in kelvin
separately.

```python
surface = LambertMaterial(
    thermal_inertia=100.0,
    opening_angle=crater.opening_angle,
    covering_factor=1.0,
    beaming_strength=1.0,
)
fitted = surface.projected_beaming_factor(
    crater.solar_mu, mu, phi, crater.coupling_coefficient,
    crater.subsurface_temperature_ratio, wavelengths, T_ss,
)
print(projected.shape, fitted.shape)  # both (10000, 5)
```

![Direct and fitted 2 μm projected beaming factors both peak for views toward the solar azimuth.](../assets/figures/e02-5.png)

Each point now denotes a viewing direction, with a face-on view at the
center and grazing views near the rim. At 2 μm both models favor views
from the +x side that expose the hot wall at −x. At longer wavelengths
cooler walls contribute more, broadening the angular pattern. The
separate normalization at each wavelength removes absolute spectral
brightness from the comparison.
