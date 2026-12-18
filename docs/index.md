# ![](assets/icons/logo.png) neastris

**Near-Earth Asteroid Thermal Response and Irradiance Simulator** models
the periodic heating of a rotating asteroid. It calculates temperatures
at and below the surface, reflected sunlight and wavelength-dependent
thermal emission. The heliocentric distance and viewing geometry stay
fixed during a calculation.

Start with [Installation](installation.md) and the [Quick start](quickstart.md)
to calculate the 5 and 20 μm light curves of a spherical body.

![Illumination and surface temperature of a rotating spheroid at the same instant.](assets/figures/t04-5.png)

The [elongated spheroid](tutorials/spheroidal-body.md) illustrates why
the brightest part of an asteroid in the thermal infrared can be displaced
from the most strongly illuminated region.

## Choose a scene

A `Body` combines a triangular mesh, a material and a rotation period.
A scene places it relative to the Sun and observer and prepares the
Fourier representation of its thermal response.

| Model | Use | Start with |
| --- | --- | --- |
| Convex mesh rotating uniformly about model +z | `ConvexScene` computes the illumination analytically for independent facets. | [A single facet](tutorials/single-facet.md) or [a DAMIT shape](tutorials/physical-model.md) |
| Concave mesh or co-rotating components | `Scene` traces rays and includes thermal exchange between visible facets. | [A recess](tutorials/concave-body.md) or [a binary system](tutorials/binary-system.md) |
| Torque-free tumbling | `Scene` follows the attitude of a `TumblingBody` over a common cycle. | [A tumbling spheroid](examples/tumbling-body.md) |

Either scene can include unresolved craters through the
[material's roughness parameters](tutorials/surface-roughness.md).

## Explore the model

- [Tutorials](tutorials/index.md) build from facet heating to parameter
  scans and reuse of a computed scene.
- [Examples](examples/index.md) investigate a resolved pit, a crater in
  thermal contact with the subsurface and a tumbling body.
- [API reference](references/api.md) lists constructors, methods,
  array dimensions and [units](references/conventions.md).

The [source code](https://github.com/astronasutarou/neastris) is distributed
under the [MIT License](https://github.com/astronasutarou/neastris/blob/master/LICENSE).
