# Units and conventions

## Common units

| Quantity | Convention |
| --- | --- |
| Rotation period and time | Seconds. |
| Heliocentric distance in a scene | Astronomical units. |
| Temperature | Kelvin. |
| Angles | Radians. |

## Coordinate frames

Bodies rotate about their local +z axis. In the external scene frame, +x
points toward the Sun and +z is normal to the observing plane. The observer
lies in the xy plane; a phase angle of pi/2 places the observer along +y.

`ecliptic_to_scene_angles` converts heliocentric ecliptic positions and an
ecliptic spin pole to scene parameters, returning a signed phase angle
between -pi and pi.

## Array conventions

The quick start's `surface_temperature(times)` output has shape
`(number_of_facets, number_of_times)`.

## Model assumptions

Sunlight is approximated as parallel rays. `ConvexScene` assumes a convex
body without mutual facet occultation. The general-mesh `Scene` accounts
for mutual facet occultation and radiative coupling in equilibrium
temperatures.

## Planned additions

Expand this reference with geometry and depth units, spectral radiance and
intensity units, wavelength axes, pole-angle definitions, and diagrams of
both coordinate frames.
