# Scenes

A scene fixes the heliocentric distance and observing geometry for one
periodic thermal solution. Both classes in `neastris.scene` implement the
`BaseScene` interface. They are also available as `neastris.ConvexScene`
and `neastris.Scene`.

## Constructors

```text
ConvexScene(body, distance, phase_angle=π/2, pole=(0, π/2), *,
            subsurface_depth=1.0, expansion_order=16)
Scene(body, distance, phase_angle=π/2, pole=(0, π/2), *,
      subsurface_depth=1.0, expansion_order=16, n_sampling=360)
```

- **`ConvexScene`** assumes uniform rotation about model +z and no mutual
  occultation. It computes illumination harmonics analytically and solves
  the thermal response of each facet independently.
- **`Scene`** handles concavities, mutual shadows and tumbling. It traces
  rays toward the Sun and observer, then computes Fourier coefficients
  of the projection factors. Radiative exchange affects the equilibrium
  temperature and each harmonic. The exchange calculation uses binary
  visibility between facet centroids and neglects reflected thermal radiation.

| Parameter | Meaning |
| --- | --- |
| `body` | A `Body` with a mesh, material and rotation period. For a `TumblingBody`, use `Scene` even for a convex mesh. Its period represents the common cycle of rotation and precession, subject to the body's phase tolerance. |
| `distance` | Heliocentric distance in au. |
| `phase_angle` | Signed angle in [−π, π] radians from the Sun (+x) toward +y in the scene xy plane. |
| `pole` | Scene longitude and latitude in radians of the spin axis or, for tumbling, angular momentum. Latitude must lie in [−π/2, π/2]. Longitude sets the initial orientation even at the pole. |
| `subsurface_depth` | Bottom of the thermal profile in meters below each facet. |
| `expansion_order` | Highest Fourier harmonic retained, a nonnegative integer. Zero gives a time-independent temperature. |
| `n_sampling` | `Scene` only. Number of evenly spaced samples per period, excluding the repeated endpoint. Must be an integer ≥ `2 * expansion_order + 1`. |

Construction prepares the solution. For a mesh with N facets, `Scene`
stores an N × N coupling matrix and solves a dense system for each retained
harmonic. To check convergence around short eclipses, increase both
`n_sampling` and `expansion_order`. Evaluating the same scene at more
output times only samples the existing solution more finely.

```python
import numpy as np

from neastris.body import create_concave_body
from neastris.scene import Scene, load_scene

body = create_concave_body(thermal_inertia=300.0, rotation_period=14400.0)
scene = Scene(
    body, distance=1.2, phase_angle=-np.pi / 4,
    expansion_order=12, n_sampling=96,
)
times = np.linspace(0, body.rotation_period, 48, endpoint=False)
```

## Geometry and illumination

Time `t` is measured in seconds relative to the initial orientation.
For time series, pass a scalar or a one-dimensional array of T times.
A scalar retains the time axis with T = 1. Facets follow `body.facets` order.

| Property or method | Shape | Quantity |
| --- | --- | --- |
| `pole_vector`, `sun_direction`, `observer_direction` | `(3,)` | Unit vectors in the scene frame, pointing along the pole, toward the Sun and toward the observer. |
| `vertices(t=0.0)` | `(N, 3, 3)` | Three scene-frame vertices per triangle at one scalar time. |
| `normals(t)` | `(N, 3)` | Outward unit normals at one scalar time. |
| `solar_mu(t)`, `observer_mu(t)` | `(N, T)` | Signed direction cosines with the outward normal, independent of occultation. |
| `relative_azimuth(t)` | `(N, T)` | Signed angle from Sun to observer in the facet tangent plane, in radians about the outward normal. Zero if either projection vanishes. |
| `thermal_input_factor(t)` | `(N, T)` | Positive part of the solar cosine weighted by the sunlit fraction. |
| `observer_visibility(t)` | `(N, T)` | Positive part of the observer cosine weighted by the visible fraction. |
| `projected_area(t)` | `(N, T)` | Facet area times `observer_visibility(t)`, in m² for vertices in meters. |
| `q0` | `(N,)` | Zeroth Fourier coefficient of solar heating. The mean factor in the expansion is `q0 / 2`. |

`ConvexScene` evaluates both projection factors directly. `Scene`
reconstructs them from the truncated series and clips the results to [0, 1].
A sharp shadow boundary can therefore appear smoothed.

## Temperatures

`solar_flux` is the incident solar irradiance in W/m².
`thermal_input` is `solar_flux * (1 - body.material.albedo)` before the
incidence weighting. The flat-wall reference `subsolar_temperature` uses
intrinsic emissivity. The facet heat balance uses effective emissivity.

| Property or method | Shape | Temperature in kelvin |
| --- | --- | --- |
| `equilibrium_temperature` | `(N,)` | Baseline from the time-averaged energy balance. |
| `temperature_shift` | `(N,)` | Nonpositive second-order correction to the mean from the first-order harmonic amplitudes. |
| `surface_temperature(t)` | `(N, T)` | Instantaneous temperature at zero depth. |
| `temperature_profile(t, z)` | `(N, T, Z)` | Temperature at Z depths in meters measured inward from each facet. Pass a scalar or a one-dimensional array in `[0, subsurface_depth]`. |

For evenly spaced samples over a full cycle, the nonzero harmonics average
to zero when the number of samples exceeds the highest retained order.

```python
profile = scene.temperature_profile(times, [0.0, 0.001, 0.01])
surface = scene.surface_temperature(times)
np.testing.assert_allclose(profile[:, :, 0], surface)
np.testing.assert_allclose(
    surface.mean(axis=1),
    scene.equilibrium_temperature + scene.temperature_shift,
)
```

## Radiance and intensity

Pass `wavelength` in **meters** as a scalar or a one-dimensional array of L
wavelengths. Spectral densities are **per micrometer**. The units below
assume mesh coordinates in meters.

| Method | Shape | Quantity |
| --- | --- | --- |
| `isotropic_thermal_radiance(t, wavelength)` | `(N, T, L)` | Effective emissivity times Planck radiance, in W/(m²·sr·μm). |
| `thermal_radiance(t, wavelength)` | `(N, T, L)` | Directional radiance including surface beaming, in W/(m²·sr·μm). Back-facing facets return zero. |
| `thermal_intensity(t, wavelength)` | `(N, T, L)` | Directional radiance times visible projected area, in W/(sr·μm). |
| `reflected_intensity(t)` | `(N, T)` | Reflected sunlight integrated over wavelength, in W/sr. Solar and observer visibility are averaged independently over each facet. |

Sum the intensities over facets once. Both methods already account for
the visible projected area.

```python
thermal = scene.thermal_intensity(times, [5e-6, 10e-6]).sum(axis=0)
reflected = scene.reflected_intensity(times).sum(axis=0)
assert thermal.shape == (48, 2)
assert reflected.shape == (48,)
```

## Parameter updates

`scene.with_updated_params(*, phase_angle=None, pole=None, body=None, material=None, **options)`
returns a new scene of the same class, reusing unaffected calculations.
All arguments are keyword-only. For example, changing the observer's
position alone preserves the temperature solution.

```python
other_view = scene.with_updated_params(phase_angle=np.pi / 4)
np.testing.assert_allclose(other_view.surface_temperature(times), surface)
higher_inertia = scene.with_updated_params(thermal_inertia=500.0)
```

- `rotation_period` sets the period in seconds. Passing this keyword
  with a replacement `body` raises `ValueError`, even for `rotation_period=None`.
- Supply a `material` instance or individual constructor options for the
  selected body's material. Passing both a material and a non-`None`
  material option raises `ValueError`.
- Unknown options raise `TypeError`. Construct a fresh scene to change
  `distance`, `subsurface_depth`, `expansion_order` or `n_sampling`.

## Facet maps

`scene.patches(t=0.0, mode='normal', cmap='inferno', wavelength=5.0, percentile=(0.0, 98.0), norm=None, **options)`
returns a Matplotlib `Poly3DCollection` at one time. The equivalent function
is `neastris.scene.visualize.make_patches(scene, ...)`. For maps only,
`wavelength` is in **micrometers**.

| Mode and aliases | Face colors |
| --- | --- |
| `normal` | RGB derived from the scene-frame unit normal. |
| `temperature`, `temp` | Surface temperature in K. |
| `solar`, `irradiation`, `lambert` | Solar heating factor. |
| `observer`, `visibility` | Observer projection factor. |
| `thermal`, `radiance` | Directional thermal spectral radiance in W/(m²·sr·μm). |
| `reflected`, `visible` | Bolometric reflected radiance in W/(m²·sr). |

Both radiance maps assign zero to facets with zero visible projected area.
For scalar modes, `percentile` supplies any color limits left unset by
`norm`. Use a fixed normalization to compare epochs. Extra options pass to
the polygon collection. An explicit face color overrides scalar mapping.

```python
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

fig, ax = plt.subplots(subplot_kw={'projection': '3d'})
patches = scene.patches(mode='temperature', norm=Normalize(0, 400))
ax.add_collection3d(patches)
ax.set_aspect('equal')
fig.colorbar(patches, ax=ax, label='Surface temperature (K)')
plt.show()
```

## Saving and loading

`scene.save(filename, *, overwrite=False)` writes the settings, body,
material and prepared solution to a versioned pickle file. A pre-existing
path raises `FileExistsError` unless `overwrite=True`. Snapshots support
the built-in scene, body, facet and material classes.

**Only load trusted pickle files.** Use `neastris.scene.load_scene(filename)`
to infer the scene type. `Scene.load(filename)` and
`ConvexScene.load(filename)` raise `TypeError` if the saved class differs.
An unsupported snapshot format or a mismatch in the required crater
coefficient tables raises `ValueError`.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as directory:
    path = Path(directory) / 'scene.pkl'
    scene.save(path)
    restored = load_scene(path)

np.testing.assert_array_equal(restored.surface_temperature(times), surface)
```
