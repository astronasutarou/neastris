# Parameter study

> Example outline. A complete script and comparison plots will be added here.

## Baseline model

Define a shared body, observing geometry, time samples, and wavelengths.

## Vary model parameters

Use `scene.with_updated_params(...)` to compare thermal inertia, phase angle,
and spin pole while retaining the baseline scene.

## Compare results

Plot temperatures and thermal intensity using consistent axes and units,
and record the parameters used for each curve.

Prerequisite: [Temperature calculations](../tutorials/temperatures.md).
