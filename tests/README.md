# Tests

Tests follow the package's functional areas. Files within each directory
identify the specific model or calculation being checked.

| Location | Coverage |
| --- | --- |
| `body/` | Body construction, immutable geometry, updates, builders, meshes, and DAMIT loading. |
| `geometry/` | Shape generation, convex-hull tessellation, and raycasting. |
| `material/` | Material contracts, updates, BRDFs, and radiance laws. |
| `material/surface/` | Surface properties, beaming, shadowing, and coefficient interpolation. |
| `material/crater/` | Crater irradiation, emission, reflection, and hemispherical harmonics. |
| `scene/` | Scene geometry, illumination, temperatures, coupling, observables, and visualization. |
| `scene/updates/` | Update results, cache reuse, and argument validation. |
| `scripts/` | Thermal and shadowing coefficient builders, multiprocessing, and HDF5 output. |
| `test_coordinate*.py` | Ecliptic-to-scene angles and model-frame Sun/observer directions. |
| `test_emission.py`, `test_facet.py` | Planck radiance and individual facet geometry. |

Shared fixtures live in `conftest.py`; test-specific fixtures stay with their
tests. Related test packages keep their fixtures in local `conftest.py` files.
The script tests share their execution helper in `scripts/_build_utils.py`.

Parameter validation is tested in the class that owns the parameter. Scene
tests check delegation and combined behavior, while numerical surface
corrections are checked in the material tests. Shape combinations cover
scalar, singleton, multiple, and empty axes without repeating every Cartesian
product.

Run the entire suite from the repository root:

```sh
python -m pytest tests
```

Run a functional area by selecting its directory, for example:

```sh
python -m pytest tests/scene
python -m pytest tests/material/crater
python -m pytest tests/scripts
```

The script tests include real multiprocessing checks and take longer than
most numerical unit tests.
