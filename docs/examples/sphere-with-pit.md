# A sphere with a pit

How much can a single depression change an asteroid's light curve if the
silhouette stays nearly circular? We cut a pit into a sphere and compare
its projected area, reflected light and thermal emission over two rotations.

[Example 01 · Full notebook on GitHub](https://github.com/astronasutarou/neastris/blob/9026e1adb8fbc4638b3df98e02b1fd3735ebde92/notebook/example_01_sphere_with_pit.ipynb)

## Reconstruct the cavity

Start with a sphere of radius 1 m. Remove the part that overlaps a smaller
sphere of radius 0.3 m centered at (1, 0, 0) m. Retain the part of the smaller
sphere inside the larger one to form the pit wall.

```python
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

from neastris import Body, Scene
from neastris.geometry import fibonacci_sphere

center = np.array([1.0, 0.0, 0.0])
outer = fibonacci_sphere(200)
inner = 0.3 * outer + center
points = np.concatenate([
    outer[np.linalg.norm(outer - center, axis=1) >= 0.3],
    inner[np.linalg.norm(inner, axis=1) < 1.0],
])
```

A convex hull would cover the opening. Instead, use Open3D's ball pivoting
algorithm to connect nearby samples, starting with a ball radius equal to the
mean nearest-neighbor distance. Consistent triangle orientation matters
because the normals on the wall must point into the cavity.

```python
cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
search = o3d.geometry.KDTreeSearchParamHybrid(radius=0.3, max_nn=30)
cloud.estimate_normals(search_param=search)
cloud.orient_normals_consistent_tangent_plane(k=15)
spacing = np.mean(cloud.compute_nearest_neighbor_distance())
radii = o3d.utility.DoubleVector(spacing * np.arange(1, 5))
mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
    cloud, radii
)
triangles = np.asarray(mesh.vertices)[np.asarray(mesh.triangles)]
print(triangles.shape)  # (1124, 3, 3) in the notebook
```

## Follow the pit across the visible disk

As in the [concave body tutorial](../tutorials/concave-body.md), use
`Scene` to include shadowing, occultation and radiative exchange between
facets. The floating-point material argument selects a Lambert surface
with thermal inertia 10 J/(m²·K·√s). The rotation period is 100 s.

```python
body = Body(triangles, material=10.0, rotation_period=100.0)
scene = Scene(
    body, distance=1.0, phase_angle=np.pi / 6, pole=(-np.pi / 3, np.pi / 3)
)
temperature = scene.surface_temperature([0.0, 25.0])
print(temperature.max(axis=0))  # peak facet temperatures in K
```

![Temperature maps at 0 and 25 s show the pit rotating from the limb toward the center of the disk.](../assets/figures/e01-2.png)

At 25 s the pit faces the observer. Sunlit slopes and heat exchanged
between walls can leave part of the cavity warm even when the rim blocks
direct sunlight elsewhere. Both maps use the same temperature scale.

## Compare the light curves

Sum over facets, then divide each series by its value at sample 100
(about 80.5 s), when the pit is largely hidden. This puts the fractional
variations of all four quantities on one scale.

```python
times = np.linspace(-20, 180, 200)
thermal = scene.thermal_intensity(times, [5e-6, 10e-6]).sum(axis=0)
reflected = scene.reflected_intensity(times).sum(axis=0)
area = scene.projected_area(times).sum(axis=0)
curves = np.column_stack([thermal, reflected, area])

fig, ax = plt.subplots()
ax.plot(times, curves / curves[100])
ax.legend(['5 μm', '10 μm', 'Reflection', 'Projected area'])
ax.set(xlabel='Time (s)', ylabel='Ratio to sample 100')
plt.show()
```

![The 5 and 10 μm curves have two unequal peaks around a dip in reflected light while the projected area stays near unity.](../assets/figures/e01-4.png)

Reflected light drops by about 4% near 21 s even though the projected
area barely changes. The inner walls fill the opening in projection, but
only some of the visible slopes receive direct sunlight. The 5 μm curve
peaks near 8 and 35 s as different warm walls come into view. Its variation
is larger than at 10 μm because the shorter wavelength gives the hottest
facets greater relative weight.

For roughness on scales smaller than a facet, see the
[spherical crater model](spherical-crater-model.md).
