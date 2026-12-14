# Bodies and facets

Import `Facet`, `Body` and `TumblingBody` from `neastris`. They store immutable
geometry in the initial model frame. Use meters for vertex coordinates to
obtain areas in m² and physically scaled radiant intensities.

## Facet geometry

`Facet(vertices)` takes a finite `(3, 3)` array of Cartesian coordinates,
one vertex per row. The right-hand rule sets the unit normal. For a closed
surface, order each triangle counterclockwise as viewed from outside.
Degenerate triangles raise `ValueError`. The attributes `vertices` and
`normal` are read-only arrays of shape `(3, 3)` and `(3,)`. The scalar
`area` is half the magnitude of the cross product of two edges.

`neastris.facet.subdivide_facets(facets, n)` accepts a single facet or a
sequence and a positive integer `n`. It splits each edge into `n` equal
intervals, yielding `n**2` coplanar triangles of equal area per parent.
The returned list groups children in parent order and preserves the
normals and total area.

```python
import numpy as np

from neastris import Body, Facet, LambertMaterial
from neastris.facet import subdivide_facets

triangle = Facet([(0, 0, 0), (0, 3, 0), (0, 0, 4)])
parts = subdivide_facets(triangle, n=2)
body = Body(parts, LambertMaterial(thermal_inertia=200.0), 14400.0)
np.testing.assert_allclose(body.areas, [1.5, 1.5, 1.5, 1.5])
np.testing.assert_allclose(body.normals(3600.0)[0], [0, 1, 0], atol=1e-14)
```

## Body

`Body(facets, material, rotation_period)` rotates uniformly about model +z,
from +x toward +y. In the example above, the initial +x normal points along
+y after a quarter turn.

| Argument | Accepted value |
| --- | --- |
| `facets` | Nonempty sequence of `Facet` objects or NumPy array of shape `(N, 3, 3)` for N triangles. Stored as a tuple of facets. |
| `material` | One [material](materials.md) instance shared by all facets. A floating-point scalar such as `200.0` selects a `LambertMaterial` with that thermal inertia in J/(m²·K·√s). |
| `rotation_period` | Finite positive period P in seconds. |

Each time argument `t` is a single finite time in seconds from the initial
orientation. Negative times are allowed. For coordinates in the external
frame, use the corresponding [scene methods](scenes.md).

| Member | Result |
| --- | --- |
| `areas` | Read-only array of shape `(N,)` in facet order. |
| `normals(t=0.0)` | Model-frame unit normals, shape `(N, 3)`. |
| `vertices(t=0.0)` | Model-frame vertices, shape `(N, 3, 3)`. |
| `rotation_frequency`, `angular_frequency` | Fundamental frequencies 1/P in Hz and 2π/P in rad/s. |
| `patches(t=0.0, **options)` | Matplotlib `Poly3DCollection` for `ax.add_collection3d`. Default colors encode the components of each normal. Pass `facecolor`, `edgecolor` or `linewidth` to customize it. |

## Shape factories

The factories in `neastris.body` accept `thermal_inertia=100.0` and
`rotation_period=100.0` after any required `nside` argument. They take a
material **class** as the keyword `material=LambertMaterial` and instantiate
it with the given thermal inertia. To supply an existing material, use
`Body(mesh.facets, material, mesh.rotation_period)` for uniform rotation.

The keyword `transform_matrix` defaults to the identity. It maps each
reference vertex v to `M @ v` before rotation. Use a finite, nonsingular
`(3, 3)` matrix for a closed shape. For example, `np.diag([500, 400, 300])`
maps the unit sphere to an ellipsoid with those semiaxes.

| Factory | Reference geometry |
| --- | --- |
| `create_single_facet_body()` | Unit-area equilateral triangle centered at the origin with normal +x. |
| `create_double_facet_body()` | Two coincident copies of the triangle with normals +x and −x. |
| `create_pyramid_body()` | Regular tetrahedron with circumradius 1 and a vertex on +z. |
| `create_concave_body()` | Square pyramid with four outer facets followed by four facets lining the indentation in its base. |
| `create_spherical_body(nside)` | Triangulated unit sphere with `2 * nside + 1` Fibonacci lattice points and `4 * nside - 2` facets. |
| `create_binary_body(nside)` | Two spheres rotating together, radii 1 and 0.5, centered at x = −0.4 and 1.6. The larger component comes first. |
| `create_random_convex_body()` | Convex hull of random points, translated so the unweighted mean of the facet centroids lies at the origin. |
| `create_tumbling_body(nside)` | Transformed Fibonacci sphere with [torque-free rotation](#tumblingbody). Returns a `TumblingBody`. |

Use an integer `nside >= 2` for each sphere. For a random hull, the
keyword arguments `random_seed=42`, `n_samples=200` and `sigma=0.05`
set the seed, number of points (at least four) and standard deviation
of the normally distributed radii about 1. To refine the same surface,
increase `n_divide` from 1 to subdivide each facet into `n_divide**2` parts.

## Mesh import and export

```text
Body.from_DAMIT(source, thermal_inertia=100.0, rotation_period=100.0,
                transform_matrix=I, *, format=None)
body.export(filename, format='obj', *, overwrite=False)
```

`Body.from_DAMIT` reads a local path, an HTTP(S) URL, or an open text
or binary stream. The stream stays open. The returned
`Body` uses a `LambertMaterial`. The default identity matrix I preserves
the file scale. For coordinates in kilometers, supply
`transform_matrix=1000 * np.eye(3)`. A reflection reverses the vertex
order to preserve outward normals.

| Format | Input records |
| --- | --- |
| `'txt'` | DAMIT counts `V N`, then V lines of `x y z` and N triangles with one-based vertex indices. |
| `'obj'` | Wavefront `v x y z` and triangular `f i j k`. Negative indices count back from the latest vertex. Texture and normal indices are ignored. Triangulate polygons before loading. |

With `format=None`, the first data token selects OBJ if it is `v` or `f`.
Otherwise the reader expects counted text. Pass `format='obj'` explicitly
when the file starts with metadata such as an object name.

`body.export` writes the initial geometry to a local file.
The `format` argument selects the output
regardless of the filename extension. An existing file raises
`FileExistsError` unless `overwrite=True`. Both formats preserve facet
order and winding. Supply material and rotation parameters again on import,
or [save a scene](scenes.md#saving-and-loading) to retain the physical model.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from neastris import Body
from neastris.body import create_spherical_body

mesh = create_spherical_body(16, transform_matrix=500 * np.eye(3))
with TemporaryDirectory() as directory:
    path = Path(directory) / 'shape.txt'
    mesh.export(path, format='txt')
    restored = Body.from_DAMIT(path, rotation_period=14400.0)
    np.testing.assert_array_equal(restored.vertices(), mesh.vertices())
```

## TumblingBody

```text
TumblingBody(facets, material, rotation_period, *, inertia_tensor,
             max_denominator=5, phase_tolerance=1e-2)
approximate_period_ratio(period_ratio, max_denominator=100, phase_tolerance=1e-6)
```

`TumblingBody` describes torque-free motion
with angular momentum along model +z. Use `Scene` for these bodies.
The scene pole specifies the angular momentum direction.

Supply a finite, symmetric, positive-definite `(3, 3)` tensor about the
center of mass in the initial model frame. Its largest principal moment
must be at most the sum of the other two. Overall scaling leaves the
motion unchanged. The factory `create_tumbling_body` accepts the same
keyword options, with an identity tensor by default. It deforms the
**reference** tensor with the same matrix as the shape at fixed mass.

The input `rotation_period` is the **common cycle** in seconds. For
component period Pψ and mean precession period Pφ, `period_ratio` is
Pψ/Pφ. The accepted `period_ratio_fraction` is a pair `(m, n)` such
that the common cycle nPψ is approximately mPφ. The orientation evolves
continuously across cycles. The residual mismatch per cycle is
`closure_phase_error` in radians. If +z is a principal axis, rotation is
uniform, both ratio properties are `None` and the error is zero.

`neastris.body.approximate_period_ratio` performs the search independently.
Its defaults allow larger denominators and require a smaller error than
the body constructors. It returns the
pair with the smallest positive n up to `max_denominator` satisfying
`2 * np.pi * abs(n * period_ratio - m) <= phase_tolerance`. If no pair
qualifies, both the search and body construction raise `ValueError`.

```python
import numpy as np

from neastris.body import create_tumbling_body

tilt = np.array([[0.8, 0, 0.6], [0, 1, 0], [-0.6, 0, 0.8]])
tumbler = create_tumbling_body(
    nside=16,
    rotation_period=14400.0,
    transform_matrix=tilt @ np.diag([1.0, 1.0, np.sqrt(0.5)]),
)
assert tumbler.period_ratio_fraction == (5, 1)
assert tumbler.closure_phase_error <= tumbler.phase_tolerance
```
