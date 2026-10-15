# API reference

> Reference outline. Detailed signatures, arguments, return values, and
> exceptions will be added for each public interface.

## Bodies and facets

| Module | Interfaces to document |
| --- | --- |
| `neastris.facet` | `Facet`: triangular geometry, area, and normal. |
| `neastris.body` | `Body`, shape factories such as `create_spherical_body`, and `Body.from_DAMIT`. |

## Materials

Document `neastris.material`: `BaseMaterial`, `LambertMaterial`,
`LommelSeeligerMaterial`, `LSLMaterial`, reflection models, and smooth and
cratered surface models.

## Scenes and thermal calculations

Document `neastris.scene`: `BaseScene`, `ConvexScene`, and `Scene`, including
geometry, illumination, visibility, immutable parameter updates, temperatures,
and emission methods.

## Supporting modules

| Module | Interfaces to document |
| --- | --- |
| `neastris.coordinate` | `ecliptic_to_scene_angles`, `sun_direction`, and `observer_direction`. |
| `neastris.geometry` | `fibonacci_sphere`, `tessellation`, `random_convex_shape`, and `Raycaster`. |
| `neastris.emission` | `Blackbody` and spectral radiance. |
| `neastris.constants` | Physical constants and their units. |

For each numerical interface, include input units, output units, array shapes,
and a short usage example. See [Units and conventions](conventions.md).
