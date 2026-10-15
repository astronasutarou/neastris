# Tests

Tests follow the package's functional areas. Files within each directory
identify the specific model or calculation being checked.

| Location | Coverage |
| --- | --- |
| `body/` | Immutable body geometry, builders, closed meshes, and DAMIT loading. |
| `geometry/` | Shape generation, convex-hull tessellation, and raycasting. |
| `material/` | Material contracts, BRDFs, surfaces, and coefficient interpolation. |
| `material/crater/` | Crater irradiation, emission, reflection, and hemispherical harmonics. |
| `scene/` | Convex and nonconvex scenes, placement, temperatures, coupling, observables, updates, and visualization. |
| `scripts/` | Thermal and shadowing coefficient builders, multiprocessing, and HDF5 output. |
| `test_coordinate*.py` | Ecliptic-to-scene angles and model-frame Sun/observer directions. |
| `test_emission.py`, `test_facet.py` | Planck radiance and individual facet geometry. |

Shared fixtures live in `conftest.py`; test-specific fixtures stay with their
tests. The script tests share their execution helper in `scripts/_build_utils.py`.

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
