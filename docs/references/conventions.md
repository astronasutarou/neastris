# Units and conventions

## Coordinate frames

**Model frame.** The mesh gives the initial vertex positions. A `Body`
rotates around +z, taking +x toward +y. For a `TumblingBody`, +z is the
angular momentum direction and the instantaneous rotation axis can change.

**Scene frame.** The origin is at the body, +x points toward the Sun and
the observer is in the xy plane. The signed phase angle α is measured
from +x toward +y. Thus the observer direction is (cos α, sin α, 0).
At α = 0 the observer and Sun are on the same side of the body.

`pole=(longitude, latitude)` places model +z in the scene frame.
Longitude is measured from +x toward +y. Latitude is measured from the xy
plane toward +z. The default (0, π/2) aligns the initial frames. Longitude
also sets the initial orientation about the pole. Use the
[coordinate functions](utilities.md#coordinates) to convert a heliocentric
ecliptic configuration to these angles.

## Input units

| Input | Unit or convention |
| --- | --- |
| Vertex coordinates | Meters for dimensional area and intensity. Imported meshes keep their source scale. |
| Scene `distance` | Heliocentric distance in au. Solar rays are parallel. |
| `rotation_period`, `t` | Seconds. For tumbling, the period is the common cycle of spin and precession. |
| Depth `z`, `subsurface_depth` | Meters inward from the local facet surface. Depth is independent of the model z axis. |
| Angles and spin phase | Radians. The signed observer phase angle is in [−π, π]. Pole latitude is in [−π/2, π/2]. |
| Thermal inertia | J/(m²·K·√s). |
| Wavelength | Meters in radiance and intensity calls. **Micrometers** in `scene.patches`. |
| Crater `wavelength_temperature` | Wavelength in meters times the subsolar reference temperature in kelvin. |

## Array axes and observables

Let N be the number of facets, T the number of times, Z the number of
depths and L the number of wavelengths. Scalar inputs to these time-series
methods retain the corresponding axis of length one. The geometry methods
`normals(t)`, `vertices(t)` and `patches(t)` instead take one time.

| Scene result | Shape | Unit |
| --- | --- | --- |
| `thermal_input_factor(t)`, `observer_visibility(t)` | `(N, T)` | Dimensionless |
| `projected_area(t)` | `(N, T)` | m² |
| `equilibrium_temperature`, `temperature_shift` | `(N,)` | K |
| `surface_temperature(t)` | `(N, T)` | K |
| `temperature_profile(t, z)` | `(N, T, Z)` | K |
| `reflected_intensity(t)` | `(N, T)` | W/sr, integrated over wavelength |
| `thermal_radiance(t, wavelength)` | `(N, T, L)` | W/(m²·sr·μm) |
| `thermal_intensity(t, wavelength)` | `(N, T, L)` | W/(sr·μm) |

Radiance describes emission per unit projected area. The scene multiplies
directional radiance by visible projected area to give each facet's
radiant intensity. Sum intensities along axis 0 for the unresolved body.
For spectral irradiance at a distant observer, divide the summed spectral
intensity by the squared **observer–body distance in meters**. That distance
is separate from the scene's heliocentric distance.

## Time dependence

Time zero selects the initial orientation of a periodic solution.
The orbit and observer are held fixed while spin changes the illumination.
A dense output time grid samples the solution at more phases. To resolve
faster variations in a shadow, check the convergence of
[`expansion_order` and `n_sampling`](scenes.md#constructors).
