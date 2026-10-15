# neastris

`neastris` (Near-Earth Asteroid Thermal Response and Irradiance Simulator) is a Python package for modeling the thermal response of rotating asteroids. It represents the surface with triangular facets and calculates solar illumination, surface and subsurface temperatures, and thermal emission.

Models rotate about their local +z axis. A scene sets the spin pole and observation geometry in an external frame, where +x points toward the Sun and +z is normal to the observing plane. Sunlight is approximated as parallel rays. The observer lies in the external xy plane, with phase angle π/2 along +y. All angles are in radians. The `neastris.coordinate.ecliptic_to_scene_angles` function converts heliocentric ecliptic positions and an ecliptic spin pole to this frame, returning signed phase angles in [-π, π].

The package is released under the [MIT License](LICENSE).

## Installation

Python 3.11 or later and Git are required. Install directly from GitHub:

```bash
python -m pip install 'git+https://github.com/astronasutarou/neastris.git'
```

On Ubuntu or Debian, install the system libraries required by
[Open3D](https://www.open3d.org/docs/latest/docker.html):

```bash
sudo apt-get update
sudo apt-get install --no-install-recommends -y libegl1 libgl1
```

To work with a local checkout, clone the repository and install it:

```bash
git clone https://github.com/astronasutarou/neastris.git
cd neastris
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

from neastris import ConvexScene
from neastris.body import create_spherical_body

body = create_spherical_body(nside=16, rotation_period=4.0 * 3600.0)
scene = ConvexScene(body, distance=1.0)
times = np.linspace(0.0, body.rotation_period, 24, endpoint=False)

temperature = scene.surface_temperature(times)
print(temperature.shape)  # (62, 24)
```

Times are in seconds and `distance` is in astronomical units. The output contains temperatures in kelvin, with rows for facets and columns for sampling times.

`ConvexScene` assumes a convex body without mutual facet occultation. Scene, Body, Facet, and material properties are immutable. `scene.with_updated_params(...)` returns a new scene with changes to `phase_angle`, `pole`, `thermal_inertia`, or a material instance. All update arguments are keyword-only; `thermal_inertia` and `material` cannot be specified together. `BaseScene` defines the shared interface. The general-mesh `Scene` accounts for mutual facet occultation and radiative coupling in equilibrium temperatures.

## Package structure

| Module | Role |
| --- | --- |
| `neastris.facet` | `Facet`: triangular geometry, area, and unit normal. |
| `neastris.material` | `BaseMaterial`, `LambertMaterial`, `LommelSeeligerMaterial`, and `LSLMaterial`: surface thermal properties and reflection models. |
| `neastris.body` | `Body`: surface mesh, shared material, spin period, and body factories. |
| `neastris.scene` | `BaseScene`, `ConvexScene`, and `Scene`: model placement, illumination, observation, and temperature calculations. |
| `neastris.coordinate` | Ecliptic-to-scene parameters and Sun/observer directions in model coordinates. |
| `neastris.geometry` | Fibonacci sphere sampling, surface tessellation, and facet visibility with `Raycaster`. |
| `neastris.emission` | `Blackbody`: spectral radiance from Planck's law. |
