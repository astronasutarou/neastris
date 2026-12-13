# neastris

`neastris` (Near-Earth Asteroid Thermal Response and Irradiance Simulator) is a Python package for modeling the periodic thermal response of rotating asteroids. It divides the surface into triangular facets and uses Fourier series to calculate surface and subsurface temperatures over a rotation. The heliocentric distance and observing geometry remain fixed during the calculation. It also predicts reflected and thermal light curves, with optional corrections for crater shadowing and thermal beaming.

- Use `ConvexScene` for a convex body rotating uniformly about its model +z axis. It computes illumination analytically and treats each facet independently.
- Use `Scene` for nonconvex shapes or tumbling motion. It traces rays to determine which facets receive sunlight and which are visible to the observer. Radiative exchange between facets affects both equilibrium temperatures and their variations over a rotation.

In the scene frame, +x points toward the Sun and +z is normal to the observing plane. Sunlight is approximated as parallel rays. The observer lies in the xy plane at a phase angle measured from +x toward +y, so π/2 places the observer on +y. All angles are in radians. `neastris.coordinate.ecliptic_to_scene_angles` converts heliocentric ecliptic positions and an ecliptic spin pole to a signed phase angle in [−π, π] and a scene-frame pole.

The scene's `pole` sets the spin axis for a `Body` and the angular momentum direction for a `TumblingBody`. For tumbling, the orientation must repeat within the specified phase tolerance after a common cycle of the rotation and precession. `rotation_period` gives the duration of that cycle.

The package is released under the [MIT License](LICENSE).

## Installation

`neastris` requires Python 3.11 or later. Install the latest release from [PyPI](https://pypi.org/project/neastris/) with pip.

```bash
python -m pip install neastris
```

On Ubuntu or Debian, install the system libraries required by [Open3D](https://www.open3d.org/docs/latest/docker.html).

```bash
sudo apt-get update
sudo apt-get install --no-install-recommends -y libegl1 libgl1
```

### Installing from source

If you need a version that is unavailable on PyPI, you can install it directly from GitHub with Git and pip. This example uses the `master` branch. Replace `master` with a [Git tag, branch name, or full commit hash](https://pip.pypa.io/en/stable/topics/vcs-support/#git) to select a different revision.

```bash
python -m pip install 'git+https://github.com/astronasutarou/neastris.git@master'
```

Alternatively, clone the repository and install from your local checkout.

```bash
git clone https://github.com/astronasutarou/neastris.git
cd neastris
python -m pip install .
```

For development, replace the last command with an editable installation that includes the test dependencies.

```bash
python -m pip install -e '.[test]'
```

## Minimal example

Consider a spherical asteroid with a four-hour rotation period at 1 au from the Sun. The example calculates the temperature of each facet and the thermal light curves of the whole body at 5 and 20 μm.

```python
import numpy as np

from neastris import ConvexScene
from neastris.body import create_spherical_body

body = create_spherical_body(nside=16, rotation_period=4.0 * 3600.0)
scene = ConvexScene(body, distance=1.0)
times = np.linspace(0.0, body.rotation_period, 24, endpoint=False)

temperature = scene.surface_temperature(times)
print(temperature.shape)  # (62, 24)

wavelengths = np.array([5.0, 20.0]) * 1e-6
light_curves = scene.thermal_intensity(times, wavelengths).sum(axis=0)
print(light_curves.shape)  # (24, 2)
```

In this example, `distance` is in astronomical units, times are in seconds, and wavelengths are in meters. `surface_temperature` returns temperatures in kelvin, with one row per facet and one column per time. `thermal_intensity` returns spectral radiant intensities in an array of shape `(facets, times, wavelengths)`. Summing over facets gives one light curve per wavelength in W/(sr·μm) for mesh coordinates in meters.

Scenes, bodies, facets, and materials are immutable. Use `scene.with_updated_params(thermal_inertia=200.0)` to create a new scene that reuses unchanged calculations. All arguments are keyword-only. You can update `phase_angle`, `pole`, `rotation_period`, and individual material properties. If you replace the entire `body`, omit `rotation_period`. If you supply a `material` instance, omit individual material properties.

To reuse the prepared scene in another session, call `scene.save("scene.pkl")` and restore it with `ConvexScene.load("scene.pkl")`. Use `Scene.load` for a saved `Scene`. Only load pickle files from trusted sources.

The [tutorials and examples](https://github.com/astronasutarou/neastris/tree/master/notebook) cover both scene types, surface roughness, and tumbling motion.

## Package structure

| Module | Role |
| --- | --- |
| `neastris.facet` | Triangular `Facet` geometry, area, unit normal, and equal-area subdivision. |
| `neastris.material` | `BaseMaterial` and the built-in `LambertMaterial`, `LommelSeeligerMaterial`, and `LSLMaterial` models for thermal properties, reflection, and optional crater roughness. |
| `neastris.body` | `Body` and `TumblingBody`, shape builders, and mesh import and export in DAMIT text and Wavefront OBJ formats. |
| `neastris.scene` | `ConvexScene` and `Scene` share the `BaseScene` interface for illumination, visibility, temperatures, and light curves. `load_scene` restores either scene type. |
| `neastris.coordinate` | Ecliptic-to-scene angles and directions to the Sun and observer in model coordinates. |
| `neastris.geometry` | Fibonacci spheres, random convex shapes, triangulation, and visibility calculations with `Raycaster`. |
| `neastris.emission` | Planck spectral radiance evaluated by `Blackbody`. |
| `neastris.constants` | Physical constants in SI units. |
