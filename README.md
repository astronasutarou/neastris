# astris

## Overview

`astris` (Asteroid Thermal Response and Irradiance Simulator) is a Python
package for modeling the thermal response of rotating asteroids. It
represents the surface with triangular facets and calculates solar
illumination, surface and subsurface temperatures, and thermal emission.

Models rotate about their local +z axis. A `Scene` sets the spin pole and
observation geometry in an external frame, where +x points toward the Sun
and +z is the solar-system north pole. Sunlight is approximated as parallel
rays. The observer lies in the external xy plane, with phase angle π/2
along +y. All angles are in radians.

The package is released under the [MIT License](LICENSE).

## Installation

Python 3.11 or later and Git are required. Install directly from GitHub:

```bash
python -m pip install 'git+https://github.com/astronasutarou/astiris.git'
```

To work with a local checkout, clone the repository and install it:

```bash
git clone https://github.com/astronasutarou/astiris.git
cd astiris
python -m pip install .
```

For development, install in editable mode with the test dependencies:

```bash
python -m pip install -e '.[test]'
```

## Minimal example

Create a spherical body and calculate its surface temperatures over one
rotation:

```python
import numpy as np

from astris import Scene
from astris.body import create_spherical_body

body = create_spherical_body(nside=16, rotation_period=4.0 * 3600.0)
scene = Scene(body, distance=1.0)
times = np.linspace(0.0, body.rotation_period, 24, endpoint=False)

temperature = scene.surface_temperature(times)
print(temperature.shape)  # (62, 24)
```

Times are in seconds and `distance` is in astronomical units. The output
contains temperatures in kelvin, with rows for facets and columns for
sampling times.

## Package structure

| Module | Role |
| --- | --- |
| `astris.facet` | `Facet`: triangular geometry, area, and unit normal. |
| `astris.material` | `Material`: surface thermal and optical properties. |
| `astris.body.core` | `Body`: surface mesh, shared material, and spin period. |
| `astris.body.builder` | Body factories for single/double facets, tetrahedra, and Fibonacci spheres. |
| `astris.scene.core` | `Scene`: model placement, illumination, observation, and temperature calculations. |
| `astris.scene.fourier` | Fourier coefficients for solar incidence. |
| `astris.scene.thermal` | Thermal response amplitudes, phase delays, and depth profiles. |
| `astris.geometry` | Fibonacci sphere sampling and surface tessellation. |
| `astris.emission` | `Blackbody`: spectral radiance from Planck's law. |

`Body`, `Facet`, `Material`, and `Scene` are available directly from `astris`.
Body builders are exposed through `astris.body`.
