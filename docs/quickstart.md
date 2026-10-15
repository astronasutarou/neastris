# Quick start

After [installing neastris](installation.md), create a spherical body and
calculate surface temperatures over one rotation:

```python
import numpy as np

from neastris import ConvexScene
from neastris.body import create_spherical_body

body = create_spherical_body(nside=16, rotation_period=4.0 * 3600.0)
scene = ConvexScene(body, distance=1.0)
times = np.linspace(0.0, body.rotation_period, 24, endpoint=False)

temperature = scene.surface_temperature(times)
print(temperature.shape)  # (62, 24)
```

## Interpret the result

The rotation period and sample times are in seconds. The scene's `distance`
is in astronomical units. Temperatures are in kelvin, with one row per
facet and one column per sample time.

This example uses `ConvexScene`, which assumes a convex body without mutual
facet occultation. See [Units and conventions](references/conventions.md)
for the coordinate frame and model assumptions.

## Next steps

- Follow the [Tutorials](tutorials/index.md) for guided explanations.
- Browse the [Examples](examples/index.md) for planned applications.
- Consult the [API reference](references/api.md) for the public interface outline.
