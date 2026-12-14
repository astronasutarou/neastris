# API reference

The interface described here is for **neastris 0.7.5**. Import the
common classes from `neastris`. Shape factories, the general scene
loader and numerical tools live in their respective submodules.

## Model construction

| Import from | Names and purpose |
| --- | --- |
| `neastris` | [`Facet`, `Body`, `TumblingBody`](bodies.md) define the surface and its motion. |
| `neastris.facet` | [`subdivide_facets`](bodies.md#facet-geometry) refines triangles at fixed area and orientation. |
| `neastris.body` | [Shape factories](bodies.md#shape-factories) and [`approximate_period_ratio`](bodies.md#tumblingbody) for closing a tumbling cycle. |
| `neastris` | [`LambertMaterial`, `LommelSeeligerMaterial`, `LSLMaterial`](materials.md) combine thermal properties with a reflection law and optional craters. |
| `neastris.material` | [`BaseMaterial` and mixins](materials.md#custom-materials) define the material interface. |
| `neastris.material.crater` | [`SphericalCrater`](materials.md#spherical-craters) and [hemispherical expansions](materials.md#hemispherical-expansions) evaluate or approximate directional emission. |

## Simulation and output

| Import from | Names and purpose |
| --- | --- |
| `neastris` | [`ConvexScene` and `Scene`](scenes.md) implement geometry, illumination, thermal response and observables. |
| `neastris.scene` | `BaseScene` defines the shared interface. [`load_scene`](scenes.md#saving-and-loading) restores either type. |
| `neastris.scene.visualize` | [`make_patches`](scenes.md#facet-maps) returns a Matplotlib collection with per-facet color mapping. |
| `neastris.coordinate` | [`ecliptic_to_scene_angles`, `sun_direction`, `observer_direction`](utilities.md#coordinates) convert positions and directions between frames. |
| `neastris.geometry` | [`fibonacci_sphere`, `tessellation`, `random_convex_shape`](utilities.md#mesh-geometry) and [`Raycaster`](utilities.md#raycaster) construct and inspect meshes. |
| `neastris.emission` | [`Blackbody`](utilities.md#blackbody) evaluates the Planck function per micrometer. |
| `neastris.constants` | [Physical constants](utilities.md#constants) used in the solar and thermal calculations. |

## Which result should I save?

- To reuse just the initial mesh, call [`body.export`](bodies.md#mesh-import-and-export).
  Import it with `Body.from_DAMIT` and supply the scale, period and thermal
  parameters for the next calculation.
- To retain the material, observing geometry and prepared thermal response,
  use [`scene.save`](scenes.md#saving-and-loading). Only open trusted snapshots.
- To change one parameter during an experiment, use
  [`scene.with_updated_params`](scenes.md#parameter-updates) and compare
  the two immutable scenes in memory.
