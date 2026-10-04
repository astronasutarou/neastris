# Asteroid Thermal Response & Irradiation Simulator

The surface is a list of triangular `Facet` objects with a common
`Material`. Each facet copies its three initial vertices and stores its
area and unit normal directly in `facet.area` and `facet.normal`.
The normal follows the
right-hand rule for the vertex order; supply outward-facing triangles
when describing a closed surface. Vertex and normal arrays are read-only.
Collinear or repeated vertices are rejected.

```python
import numpy as np

from astris import Body, Facet, Material

facet = Facet(vertices=[(0, 0, 0), (1, 0, 0), (0, 1, 0)])
body = Body(
    faces=[facet],
    material=Material(thermal_inertia=200.0),
    pole=(0.0, np.pi / 2),
    rotation_period=4.0 * 3600.0,  # 4 hours, specified in seconds
)

print(facet.area)              # 0.5 (m² if vertices are in metres)
print(facet.normal)            # [0. 0. 1.]
print(body.pole_vector)        # Approximately [0. 0. 1.]
print(body.sun_direction)      # [1. 0. 0.]
print(body.observer_direction(np.pi / 2))  # Approximately [0. 1. 0.]
print(body.rotation_frequency)  # 6.9444...e-5 Hz
print(body.angular_frequency)   # 4.3633...e-4 rad/s
print(body.solar_cosmu(np.array([0.0, 3600.0])).shape)  # (1, 2)
print(body.normals(3600.0).shape)  # (1, 3)
print(body.observer_cosmu(np.array([0.0, 3600.0]), np.pi / 2).shape)  # (1, 2)
```

`rotation_period` is a required, finite, positive float in seconds.
The frequency properties return `1 / rotation_period` and
`2π / rotation_period`, respectively.

`body.solar_cosmu(t)` evaluates the solar-incidence Fourier series at a
one-dimensional array of times in seconds. The result has shape
`(N, T)` for `N` facets and `T` times, including a single facet or time.
`body.expansion_terms` sets the maximum harmonic order.

`body.normals(t)` returns the unit normal vectors at a single time in
seconds, with shape `(N, 3)`. The initial normals rotate about the spin
axis following the right-hand rule, preserving their initial facet order.

`body.observer_cosmu(t, phase_angle)` accepts a one-dimensional array of
finite sampling times in seconds and returns signed incidence cosines
with shape `(N, t.size)`. Each column contains the dot products of the
normals at that time and the observer direction. Negative values are
preserved.

All angles are in radians. The initial Cartesian frame has +x toward
the Sun and +z toward the solar-system north pole. Pole longitude runs
from +x toward +y, and latitude runs from the xy plane toward +z.
Vertices are supplied in this frame; `Body` stores the spin axis without
rotating the initial geometry. Observer directions are chosen in the
xy plane: phase angles 0, π/2, and π correspond to +x, +y, and -x.
Sunlight is parallel across all facets; incoming rays travel along -x.
