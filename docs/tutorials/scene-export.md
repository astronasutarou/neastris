# Saving and restoring a scene

Suppose a calculation at 5 μm is finished and you need a light curve at
20 μm. Saving the prepared scene lets you reuse the illumination, visibility
and thermal solution at new times and wavelengths.

[Tutorial 13 · Full notebook on GitHub](https://github.com/astronasutarou/neastris/blob/9026e1adb8fbc4638b3df98e02b1fd3735ebde92/notebook/tutorial_13_scene_export.ipynb)

## Prepare the model once

This is the [random convex body](random-convex-body.md) with a denser
mesh. Each hull triangle is divided into four by `n_divide=2`. A
`ConvexScene` would suffice here. The notebook uses `Scene` to illustrate
the cost of reconstructing the ray tracing and thermal coupling.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from neastris import Scene
from neastris.body import create_random_convex_body
from neastris.scene import load_scene

body = create_random_convex_body(
    thermal_inertia=100, n_samples=10_000, n_divide=2, random_seed=0,
    transform_matrix=np.diag([0.3, 1.0, 1.0]),
)
scene = Scene(body, distance=1.0, pole=(np.pi / 6, np.pi / 3))
times = np.linspace(0, body.rotation_period, 100, endpoint=False)
original = scene.thermal_intensity(times, 5e-6).sum(axis=0)
```

## Save a snapshot and check the restored solution

**Load only trusted files.** Scene snapshots use Python pickle. For this
exercise a temporary directory keeps the example safe to rerun. To retain
the file between sessions, use a permanent path such as `Path('scene.pkl')`.
An existing file is protected unless you pass `overwrite=True`.

```python
with TemporaryDirectory() as directory:
    path = Path(directory) / 'scene.pkl'
    scene.save(path)
    restored = load_scene(path)

curves = restored.thermal_intensity(times, [5e-6, 20e-6]).sum(axis=0)
np.testing.assert_allclose(curves[:, :1], original)
print(curves.shape)  # (100, 2)
```

The first column reproduces the original 5 μm curve. The second uses the
same temperature history at 20 μm. The snapshot contains the prepared
solution, so it can also reproduce a map at any chosen rotation phase.

![Surface temperatures of the original and restored bodies at 25 seconds show the same warm region and cool lower edge.](../assets/figures/t13-1.png)

When you know the saved type, use `Scene.load(path)` or
`ConvexScene.load(path)` to check it explicitly. See
[Saving and loading](../references/scenes.md#saving-and-loading) for
compatibility checks.
