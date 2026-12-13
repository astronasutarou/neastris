# A tumbling spheroid

Can two bodies with the same shape, material and 100 s cycle produce
different numbers of thermal peaks? Compare a prescribed uniform rotation
with torque-free rotation about a changing axis.

[Example 03 · Full notebook on GitHub](https://github.com/astronasutarou/neastris/blob/9026e1adb8fbc4638b3df98e02b1fd3735ebde92/notebook/example_03_tumbling_body.ipynb)

## Fix the shape and material

Apply the [spheroid construction](../tutorials/spheroidal-body.md) to a
unit sphere. The transformation compresses it along an axis tilted 30°
from model +z toward −x. The resulting semiaxes are 1, 1 and 0.47980 m.
Both bodies have thermal inertia 10 J/(m²·K·√s).

```python
import matplotlib.pyplot as plt
import numpy as np

from neastris import ConvexScene, Scene
from neastris.body import create_spherical_body, create_tumbling_body

angle = np.pi / 6
c, s = np.cos(angle), np.sin(angle)
U = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
shape = U @ np.diag([1.0, 1.0, 0.47980]) @ U.T
settings = dict(
    nside=100, thermal_inertia=10.0, rotation_period=100.0,
    transform_matrix=shape,
)
primary = create_spherical_body(**settings)
tumbling = create_tumbling_body(
    **settings, max_denominator=5, phase_tolerance=1e-2
)
```

The reference body, labeled *primary*, makes one prescribed turn about
model +z every 100 s. That axis is tilted relative to the short principal
axis. For the [tumbling body](../references/bodies.md), the builder also
transforms the reference inertia tensor. The angular momentum stays along
+z while the short axis precesses around it.

## Check the common cycle

For a tumbling body, `rotation_period` specifies a cycle over which both
the spin and precession phases must return to their initial values within
the chosen tolerance. Inspect the ratio of the spin component period to the
mean precession period and its accepted rational approximation.

```python
m, n = tumbling.period_ratio_fraction
print(tumbling.period_ratio)         # about 3.00003273
print(m, n)                          # 3 1
print(tumbling.closure_phase_error)  # about 0.00021 rad
```

Here one spin cycle lasts 100 s and contains nearly three precession turns
of about 33.33 s each. The mismatch is below the 0.01 rad tolerance. The
thermal calculation treats the forcing as periodic over 100 s.

## Compare the 10 μm light curves

Both scenes use a distance of 1 au, the Sun along +x and the observer
along +y. Although both meshes are convex, the tumbling body needs
`Scene` to follow its changing orientation. Retain 32 harmonics of the
common frequency to resolve the faster illumination changes.

```python
uniform = ConvexScene(primary, distance=1.0)
precessing = Scene(tumbling, distance=1.0, expansion_order=32)
times = np.linspace(-20, 180, 1000)

fig, ax = plt.subplots()
for label, scene in [('primary', uniform), ('tumbling', precessing)]:
    curve = scene.thermal_intensity(times, [10e-6]).sum(axis=0)[:, 0]
    ax.plot(times, (curve - curve.min()) / np.ptp(curve), label=label)
ax.set(xlabel='Time (s)', ylabel='Normalized intensity at 10 μm')
ax.legend()
plt.show()
```

![Two broad maxima per 100 s under uniform rotation and about six narrower peaks per 100 s during tumbling.](../assets/figures/e03-2.png)

Each curve spans zero to one by construction. Compare peak times and
shapes here. Keep `curve` in W/(sr·μm) to compare amplitudes.

The uniform rotation gives two broad maxima per cycle. The tumbling
spheroid presents a similar projected shape roughly twice per precession
turn, producing about six peaks per cycle. The number depends on the
shape, viewing direction and temperature history. A spacing of about
17 s between peaks therefore need not imply a 17 s rotation period.
