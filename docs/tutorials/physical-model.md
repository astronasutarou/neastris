# Loading a DAMIT shape model

Use the reconstructed shape of (4896) Tomoegozen to calculate relative
light curves. The [DAMIT model 1568 record](https://damit.cuni.cz/projects/damit/asteroid_models/view/1568)
identifies the shape as convex, so we can use `ConvexScene`.

[Tutorial 06 · Full notebook on GitHub](https://github.com/astronasutarou/neastris/blob/9026e1adb8fbc4638b3df98e02b1fd3735ebde92/notebook/tutorial_06_physical_model.ipynb)

## Read the triangle connectivity

This example downloads the [shape file](https://damit.cuni.cz/projects/damit/stored_files/open/5458/shape.txt).
To work offline, save it locally and replace `source` with the local path.
Pass the data file directly to the reader.

```python
import numpy as np

from neastris import Body, ConvexScene

source = 'https://damit.cuni.cz/projects/damit/stored_files/open/5458/shape.txt'
body = Body.from_DAMIT(source, thermal_inertia=100, rotation_period=100)
print(body.vertices().shape)  # (2040, 3, 3)
scene = ConvexScene(body, distance=1.0, pole=(np.pi, np.pi / 2))
```

The header gives 1,022 vertices and 2,040 triangles. Each triangle lists
three one-based indices. The reader preserves the facet order, so
`body.facets[0]` corresponds to the first triangle in the file. The
[mesh reference](../references/bodies.md#mesh-import-and-export) also
covers Wavefront OBJ and exporting a mesh.

## Distinguish shape from physical scale

This model is normalized to unit volume. The rotation period, pole and
thermal inertia above are demonstration parameters. The shape file does
not supply them to the scene. To set a known volume-equivalent radius
R in meters for a unit-volume model, pass
`transform_matrix=np.eye(3) * R * (4 * np.pi / 3)**(1 / 3)` on import.
Check the [size calibration](https://damit.cuni.cz/pages/documentation)
before applying this conversion to other models.

```python
t = np.linspace(0, body.rotation_period, 200, endpoint=False)
temperature = scene.surface_temperature(t)
selected = [0, 100, 200, 300]
print(scene.equilibrium_temperature[selected].round(1))
thermal = scene.thermal_intensity(t, [5e-6, 20e-6]).sum(axis=0)
relative = thermal / thermal.max(axis=0)
print(relative.shape)  # (200, 2)
```

![Four facets from the DAMIT mesh have different temperature histories, with facet 0 the coolest.](../assets/figures/t06-3.png)

Facet 0 has a normal close to the spin axis and receives grazing sunlight.
A uniform rescaling of this convex mesh leaves the normals and temperatures
unchanged. Projected areas and intensities scale with the square of the
length factor, which cancels in each normalized light curve.
