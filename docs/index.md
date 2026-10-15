# neastris

`neastris` (Near-Earth Asteroid Thermal Response and Irradiance Simulator)
is a Python package for modeling the thermal response of rotating asteroids.
It represents surfaces with triangular facets and calculates illumination,
surface and subsurface temperatures, and thermal emission.

> This documentation is an initial scaffold. Installation and the quick start
> provide starting points; the remaining pages outline content to be added.

## Start here

Follow [Installation](installation.md), then run the
[Quick start](quickstart.md) to calculate temperatures over one rotation.

## Documentation guide

| Section | Purpose |
| --- | --- |
| [Installation](installation.md) | Requirements, installation, and development setup. |
| [Quick start](quickstart.md) | A minimal temperature calculation and its output. |
| [Tutorials](tutorials/index.md) | Guided lessons on bodies, materials, scenes, temperatures, and emission. |
| [Examples](examples/index.md) | Planned worked applications and parameter studies. |
| [References](references/index.md) | API organization, units, conventions, and bibliography. |

## Model components

A `Body` combines surface facets, a material, and a rotation period. A scene
places the body relative to the Sun and observer. Use `ConvexScene` for a
convex body, or `Scene` for a general mesh with mutual facet occultation and
radiative coupling in equilibrium temperatures.

The [source repository](https://github.com/astronasutarou/neastris) contains
the implementation and tests.

## License

`neastris` is distributed under the
[MIT License](https://github.com/astronasutarou/neastris/blob/master/LICENSE).
You may use, copy, modify, and redistribute the software, including for
commercial purposes, provided the copyright and permission notices are
included in all copies or substantial portions of the software. The software
is provided "as is", without warranty.
