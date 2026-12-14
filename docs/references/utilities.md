# Coordinates, geometry and radiation

## Coordinates

`neastris.coordinate.ecliptic_to_scene_angles(observer_location, object_location, spin_ecliptic)`
takes two heliocentric ecliptic Cartesian positions in au, each of shape
`(3,)`, and the ecliptic pole longitude and latitude in radians. It returns
`(phase_angle, pole)` in the [scene frame](conventions.md#coordinate-frames).
The body must be distinct from both the observer and the Sun.

Scene +z is the observing-plane normal oriented toward ecliptic north
when possible. For a plane containing the ecliptic pole, the sign is
chosen toward ecliptic +x, then +y. For collinear directions, the function
projects ecliptic north perpendicular to the Sun direction, falling back
to ecliptic +x if necessary. The resulting phase angle is 0 or π.

```python
import numpy as np

from neastris.coordinate import (
    ecliptic_to_scene_angles, observer_direction, sun_direction,
)

observer = np.array([1.0, 1.0, 0.0])
target = np.array([1.0, 0.0, 0.0])
angle, pole = ecliptic_to_scene_angles(observer, target, (0.0, np.pi / 3))
print(np.rad2deg(angle))  # -90.0

phase = np.array([0.0, np.pi / 2, np.pi])
sun = sun_direction(phase, pole)
view = observer_direction(phase, pole, angle)
print(sun.shape, view.shape)  # (3, 3) (3, 3)
```

`sun_direction(phase, pole)` and
`observer_direction(phase, pole, phase_angle)` return unit vectors
in the **initial model frame** for uniform spin. Pass a one-dimensional
array of P rotation phases in radians. The output has shape `(P, 3)`.
For a time grid in seconds, use
`phase = 2 * np.pi * times / body.rotation_period`. The observer phase
angle stays fixed throughout the rotation.

## Mesh geometry

The functions in `neastris.geometry` return coordinates. To assign a
material and period at construction, use the [body factories](bodies.md#shape-factories).

| Function | Result |
| --- | --- |
| `fibonacci_sphere(n_side, x_scale=1.0, y_scale=1.0, z_scale=1.0)` | A scaled unit sphere sampled at `2 * n_side + 1` points, one per row of a three-column array. Use integer `n_side >= 2` and nonzero scales for a closed mesh. |
| `tessellation(points)` | Outward-facing convex hull triangles, shape `(N, 3, 3)`. Input must have at least four finite 3D points spanning a volume. The hull fills concavities. |
| `random_convex_shape(n_samples=200, random_seed=42, sigma=0.05)` | Centered hull triangles of shape `(N, 3, 3)`. Radii have mean 1 and standard deviation `sigma` before taking the hull. |

## Raycaster

`neastris.geometry.Raycaster(vertices)` takes triangle coordinates in
the initial model frame with shape `(N, 3, 3)`. Directional visibility
uses 64 equal-area samples per facet. Mutual visibility uses one line
segment per pair of centroids.

```python
from neastris.geometry import Raycaster, fibonacci_sphere, tessellation

points = fibonacci_sphere(n_side=16, x_scale=2.0)
mesh = tessellation(points)
caster = Raycaster(mesh)
visible = caster.evaluate(pole=(0.0, np.pi / 2), n_sampling=24)
paths = caster.facet_visibility()
print(visible.shape, paths.shape)  # (62, 24) (62, 62)
assert np.array_equal(paths, paths.T)
```

- `evaluate(pole, n_sampling=360, offset=1e-3)` returns the fraction of
  unblocked rays toward the Sun for each facet and uniformly spaced phase
  over one rotation. The offset excludes intersections near the origin of
  each ray in mesh units. The result excludes incidence cosine weighting.
- `facet_visibility(margin=1e-6, *, batch_size=65536)` returns a symmetric
  boolean visibility matrix. The diagonal and pairs with coincident
  centroids are false. The margin omits a fraction of the segment at
  each end and must be between 0 and 0.5, exclusive. Batching limits
  temporary storage. The result still has N² entries.

## Blackbody

`neastris.emission.Blackbody(temperature)` takes kelvin. Call its
`radiance(wavelength)` method or call the instance directly with positive
wavelengths in meters. Both return W/(m²·sr·μm). Temperatures at or below
zero give zero radiance. A scalar temperature and L wavelengths give
shape `(1, L)`. Add a trailing singleton axis to evaluate a temperature
array against every wavelength.

```python
from neastris.emission import Blackbody

temperature = np.array([200.0, 300.0, 400.0])
spectrum = Blackbody(temperature[:, None])
radiance = spectrum([5e-6, 20e-6])
print(radiance.shape)  # (3, 2)
```

This is Planck radiance alone. The [scene methods](scenes.md#radiance-and-intensity)
also apply the material emissivity and, for directional emission, its
angular distribution.

## Constants

`neastris.constants` exposes read-only scalar NumPy arrays.

| Name | Quantity | Value |
| --- | --- | --- |
| `PLANCK_CONSTANT` | Planck constant | 6.62607015 × 10⁻³⁴ J·s |
| `SPEED_OF_LIGHT` | Speed of light | 299792458 m/s |
| `BOLTZMANN_CONSTANT` | Boltzmann constant | 1.380649 × 10⁻²³ J/K |
| `SIGMA_SB` | Stefan–Boltzmann constant | 5.670374419 × 10⁻⁸ W/(m²·K⁴) |
| `SOLAR_CONSTANT` | Solar irradiance at 1 au | 1361.1664 W/m² |
