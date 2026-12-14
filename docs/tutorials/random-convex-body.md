# An irregular convex body

Does an apparent half-period in projected area imply a symmetric shape?
Generate an irregular body and compare opposite sides under the same
observing geometry.

[Tutorial 05 · Full notebook on GitHub](https://github.com/astronasutarou/neastris/blob/9026e1adb8fbc4638b3df98e02b1fd3735ebde92/notebook/tutorial_05_random_convex_body.ipynb)

## Reproduce a random hull

The builder draws 200 directions uniformly on a sphere and perturbs
their radii with a Gaussian distribution of mean 1 and standard deviation
0.05. It keeps the convex hull and centers the unweighted mean of the
facet centroids at the origin. Compress the x axis and tilt the pole
toward −x.

```python
import numpy as np

from neastris import ConvexScene
from neastris.body import create_random_convex_body

body = create_random_convex_body(
    n_samples=200, random_seed=0, sigma=0.05,
    transform_matrix=np.diag([0.3, 1.0, 1.0]),
)
scene = ConvexScene(body, distance=1.0, pole=(np.pi, np.pi / 3))
print(len(body.facets))
```

The hull determines the number of facets. Change `random_seed` to
generate a new shape. To subdivide the same triangles while preserving
the surface, change `n_divide` instead.

## Compare the two halves of the rotation

```python
t = np.linspace(0, body.rotation_period, 400, endpoint=False)
area = scene.projected_area(t).sum(axis=0)
thermal = scene.thermal_intensity(t, [5e-6, 20e-6]).sum(axis=0)
reflected = scene.reflected_intensity(t).sum(axis=0)
signals = np.column_stack((area, reflected, thermal))
signals /= signals.max(axis=0)
print(np.abs(signals[:200] - signals[200:]).max(axis=0).round(3))
```

![The area repeats after half a turn, while successive intensity maxima have different heights.](../assets/figures/t05-4.png)

The first difference vanishes to numerical precision. The observer on
+y is perpendicular to the spin axis, so a half-turn exchanges opposite
views of the same silhouette. Opposite faces of this hull have different
slopes and heating histories. Their reflected and thermal signals
repeat only after the full 100 s.

Try changing just the observer with
`scene.with_updated_params(phase_angle=0.0)`. The new view is inclined
to the equator. The opposite-view argument no longer applies.
