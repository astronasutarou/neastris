# Asteroid Thermal Response & Irradiation Simulator

A `Body` contains triangular `Facet` objects, a shared `Material`, and a
spin period. Coordinates are supplied in the model frame, whose +z axis
is the spin axis. Each facet stores its area and unit normal directly in
`facet.area` and `facet.normal`. The normal follows the right-hand rule
for the vertex order; supply outward-facing triangles for a closed mesh.
Collinear or repeated vertices are rejected.

Body geometry and spin are immutable. Facets are stored as a tuple, and
vertices, normals, and cached areas are read-only. The referenced Material
remains mutable: for example, `body.material.thermal_inertia = 100.0` is
allowed. Construct a new Body, or use `dataclasses.replace`, to change its
spin period or facet collection.

`Scene` supplies the external pole direction, illumination, and observation.
In the external frame, +x points toward the Sun and +z is the solar-system
north pole. Pole longitude is measured from external +x toward +y;
latitude is measured from the external xy plane toward +z. All angles
are in radians.

```python
import numpy as np

from astris import Body, Facet, Material, Scene

facet = Facet(vertices=[(0, 0, 0), (0, 1, 0), (0, 0, 1)])
body = Body(
    faces=[facet],
    material=Material(thermal_inertia=200.0),
    rotation_period=4.0 * 3600.0,
)
scene = Scene(
    body,
    distance=1.0,
    phase_angle=np.pi / 2,
    pole=(0.0, np.pi / 2),
    expansion_order=16,
)
times = np.array([0.0, 3600.0])

print(facet.area)                     # 0.5 m² for coordinates in metres
print(facet.normal)                   # [1. 0. 0.] in the model frame
print(body.normals(3600.0).shape)      # (1, 3), model frame
print(scene.normals(3600.0).shape)     # (1, 3), external frame
print(scene.pole_vector)              # Approximately [0. 0. 1.]
print(scene.sun_direction)            # [1. 0. 0.]
print(scene.observer_direction)       # Approximately [0. 1. 0.]
print(scene.solar_cosmu(times).shape)  # (1, 2)
print(scene.observer_cosmu(times).shape)  # (1, 2), signed cosines

body.material.thermal_inertia = 100.0
```

`rotation_period` is finite and positive, in seconds. Body's frequency
properties return `1 / rotation_period` and `2π / rotation_period`.
Positive spin rotates model +x toward +y.

Initial placement follows the fixed active rotation
`Q = Rz(longitude) @ Ry(pi / 2 - latitude)`. At time t, the complete
column-vector transformation is `Q @ Rz(angular_frequency * t)`: spin
about model +z first, tilt about y, then rotate about external z. Thus
`scene.normals(t) = body.normals(t) @ Q.T` for row-vector arrays.
At latitude +π/2, longitude still sets the initial x/y orientation.
Both normals methods accept a scalar time and return shape `(N, 3)`.
A Scene's pole can change without modifying its shared Body.

`scene.solar_cosmu(t)` evaluates a truncated Fourier series approximating
the positive solar-incidence cosine. Times form a one-dimensional array;
the result has shape `(N, t.size)`, including singleton and empty time
axes. `scene.expansion_order` sets the maximum harmonic order, and
`scene.q0 / 2` is the mean solar-incidence contribution.

`scene.observer_cosmu(t)` uses `scene.phase_angle` and returns signed
incidence cosines with shape `(N, t.size)`. Observers lie in the external
xy plane: phase angles 0, π/2, and π point toward +x, +y, and -x.
`scene.projected_area(t)` clips contributions facing away to zero.

Sunlight is parallel across all facets; incoming rays travel along
external -x. Thermal-profile depth is measured into each facet and is
independent of the model's z coordinate.
