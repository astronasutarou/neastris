# Materials and surface roughness

A [body](bodies.md) uses one material for all facets. The material sets
the thermal properties, the reflection law and the fraction of each facet
covered by unresolved craters. A [scene](scenes.md) supplies the illumination
and viewing geometry and accounts for occultation by other facets.

## Material parameters

Import `LambertMaterial`, `LommelSeeligerMaterial` or `LSLMaterial` from
`neastris` or `neastris.material`. All parameters are scalars. The first
five arguments are common to all three constructors, in the order below.
`LSLMaterial` also accepts `lambert_fraction` as the sixth argument.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `thermal_inertia` | Required | Finite positive thermal inertia Γ in J/(m²·K·√s). |
| `specific_heat_capacity` | `2000.0` | Specific heat capacity c in J/(kg·K). |
| `density` | `700.0` | Density ρ in kg/m³. |
| `albedo` | `0.15` | Hemispherical–hemispherical reflectance a in [0, 1). |
| `emissivity` | `0.85` | Intrinsic thermal emissivity ε in (0, 1]. |
| `lambert_fraction` | `0.1` | Lambert weight f in [0, 1] for `LSLMaterial`. |
| `opening_angle` | `0.0` | Crater half-angle γ in [0, π/2] radians. π/2 gives a hemisphere. |
| `covering_factor` | `0.0` | Fraction of facet area covered by crater apertures, in [0, 1]. |
| `beaming_strength` | `0.5` | Finite positive divisor of the crater coupling coefficient. Larger values weaken thermal contact with the subsurface. |

The last three parameters are keyword-only. Zero opening angle or zero
coverage gives a smooth surface. Use positive c and ρ. The properties
`thermal_conductivity` and `thermal_diffusivity` return k = Γ²/(ρc) in
W/(m·K) and k/(ρc) in m²/s, respectively.

Materials are immutable. `with_updated_params(**options)` validates a
replacement of the same class, ignores `None` values and raises `TypeError`
for unknown fields. Invalid bounds raise `ValueError`.

```python
import numpy as np

from neastris import LambertMaterial
from neastris.constants import SIGMA_SB, SOLAR_CONSTANT

smooth = LambertMaterial(thermal_inertia=200.0)
rough = smooth.with_updated_params(
    opening_angle=np.pi / 2, covering_factor=0.5,
)
print(smooth.effective_emissivity, round(rough.effective_emissivity, 4))
# 0.85 0.8845
```

With S = sin²(γ/2) and coverage p, the effective emissivity is
ε [1 − p + p / (1 − (1 − ε) S)]. It accounts for radiation trapped in
craters. The subsolar reference temperature uses the intrinsic ε.

## Reflection laws

The bidirectional reflectance distribution function (BRDF) converts
incident irradiance to reflected radiance. `brdf(μ_in, μ_out, φ)` returns
values in sr⁻¹ with the broadcast shape of the three NumPy arrays.
Use nonnegative incidence and emergence cosines and a signed relative
azimuth in radians. The built-in laws are independent of azimuth.

| Material | BRDF |
| --- | --- |
| `LambertMaterial` | L = a/π |
| `LommelSeeligerMaterial` | LS = a / [4π C (μ_in + μ_out)], with C = 2(1 − ln 2)/3 |
| `LSLMaterial` | f L + (1 − f) LS |

For any nonzero LS weight, require μ_in + μ_out > 0. The LS and mixed
laws issue a `UserWarning` when a > 1 / [f + (1 − f)/(2 C)], taking
f = 0 for pure LS. The fraction of incident light reflected into the
hemisphere can then exceed one at grazing incidence.
See [Comparing reflection laws](../tutorials/material-reflection-types.md).

`reflected_radiance(irradiance, solar_mu, observer_mu, relative_azimuth)`
returns W/(m²·sr) with the broadcast input shape. Supply incident irradiance
in W/m² **including** solar projection and shadowing by the mesh.
`solar_mu` and `observer_mu` are signed direction cosines with the outward
normal. `relative_azimuth` runs from the Sun to the observer around that
normal in radians. Either cosine ≤ 0 gives zero reflected radiance.

```python
mu_s = np.array([0.8, -0.3])
mu_o = np.array([0.6, 0.6])
phi = np.zeros(2)
irradiance = SOLAR_CONSTANT * np.maximum(mu_s, 0.0)
reflected = rough.reflected_radiance(irradiance, mu_s, mu_o, phi)
assert reflected[0] > 0 and reflected[1] == 0
```

`shadowing_factor(solar_mu, observer_mu, relative_azimuth)` gives the
crater-to-flat Lambert reflection ratio R, including multiple scattering.
R can exceed one. The material multiplies irradiance times the chosen BRDF
by 1 − p + p R. The bundled reflection fit covers ε in [0.1, 1] and uses
wall albedo 1 − ε internally, even when the BRDF has a different albedo.
Outside that range the fitted crater contribution is zero.

## Thermal beaming

Thermal beaming is the angular redistribution of crater emission.
Both radiance methods take temperatures in kelvin and positive wavelengths
in meters. They return W/(m²·sr·μm) with a trailing wavelength axis.
For N facets, T times and L shared wavelengths, the result has shape
`(N, T, L)`, or `(N, L)` for one temperature per facet without a time
axis. Scalar temperatures and directions give `(1, L)`.

- `isotropic_thermal_radiance(temperature, wavelength)` multiplies Planck
  radiance by the effective emissivity. Nonpositive temperatures give zero.
- `thermal_radiance(temperature, wavelength, solar_mu, observer_mu, relative_azimuth, angular_frequency, subsolar_temperature)`
  includes the angular pattern. Use angular frequency ω in rad/s and a
  common subsolar temperature T_ss in K. A warm night-side facet still
  emits. Directions with `observer_mu <= 0` give zero.
- `projected_beaming_factor(solar_mu, observer_mu, relative_azimuth, coupling_coefficient, subsurface_temperature_ratio, wavelength, subsolar_temperature)`
  returns the dimensionless, area-weighted pattern g, **including** observer
  projection. The smooth limit is `max(observer_mu, 0)` with a trailing
  axis of length one that broadcasts across wavelengths.

For a visible facet, directional radiance times the emergence cosine
equals isotropic radiance times g. This example checks that identity for
two facets at 1 au with a four-hour period.

```python
temperature = np.array([360.0, 240.0])
wavelength = np.array([5e-6, 20e-6])
omega = 2 * np.pi / (4 * 3600)
absorbed = (1 - rough.albedo) * SOLAR_CONSTANT
t_ss = (absorbed / (rough.emissivity * SIGMA_SB)) ** 0.25
coupling = rough.thermal_inertia * np.sqrt(omega / 2) / (
    rough.emissivity * SIGMA_SB * t_ss**3
)
g = rough.projected_beaming_factor(
    mu_s, mu_o, phi, coupling, temperature / t_ss, wavelength, t_ss,
)
radiance = rough.thermal_radiance(
    temperature, wavelength, mu_s, mu_o, phi, omega, t_ss,
)
isotropic = rough.isotropic_thermal_radiance(temperature, wavelength)
np.testing.assert_allclose(radiance * mu_o[:, None], isotropic * g)
np.testing.assert_allclose(g[1], [0.6, 0.6])  # Smooth night-side pattern
```

Pass the **unscaled** coupling above. The material divides it by
`beaming_strength` once. The bundled daytime fit uses a = 0.15 and ε = 0.85
for the wall calculations. It covers scaled coupling from 0.01 to 100,
λ T_ss from 10⁻⁴ to 0.1 m·K and bath temperature ratio from 0 to 1.
Ratios above 1 use the upper endpoint. Other out-of-range inputs suppress
the daytime crater term, leaving only the uncovered fraction.
See [Surface roughness](../tutorials/surface-roughness.md).

## Spherical craters

Use `neastris.material.crater.SphericalCrater` for direct calculations on
one crater wall. This mutable model takes six required scalars. Supply the
actual bath coupling here, including any scaling used in the material model.

```python
from neastris.material.crater import SphericalCrater

crater = SphericalCrater(
    solar_mu=mu_s[0],
    opening_angle=rough.opening_angle,
    albedo=rough.albedo,
    emissivity=rough.emissivity,
    coupling_coefficient=coupling / rough.beaming_strength,
    subsurface_temperature_ratio=temperature[0] / t_ss,
)
theta = np.array([0.0, np.pi / 4])
wall_temperature = t_ss * crater.t1(theta, 0.0)
scaled = crater.intensity(mu_o[0], phi[0], wavelength * t_ss)
assert scaled.shape == (1, 2)
```

The constructor accepts `solar_mu` in [−1, 1], opening angles in [0, π],
positive coupling and a nonnegative bath temperature ratio. Measure
`theta` from the bottom at the sphere center and `phi` from the projected
Sun direction toward +y, in [−π, π] radians. Wall fields broadcast their
coordinates. `shape_parameter` gives S, `crater_reflection_coupling` the
uniform contribution of scattered sunlight and `crater_thermal_coupling`
the coefficient of the wall-averaged fourth power of temperature.

| Method | Dimensionless result |
| --- | --- |
| `visibility(theta, phi, mu0, phi0)` | Emergence cosine toward direction (μ₀, φ₀), zero where the wall is hidden. |
| `m0(theta, phi)` | Direct heating coefficient, zero in shadow. |
| `u4(theta, phi)` | Instantaneous radiative-equilibrium (T/T_ss)⁴, including wall exchange and neglecting conduction. |
| `irradiation_variance(solar_mu)` | Fitted wall-area variance of `m0`, with the input cosine shape. |
| `d1(theta, phi)`, `d2(theta, phi)`, `t1(theta, phi)` | First and second temperature corrections and their sum with unity, T/T_ss ≈ 1 + d1 + d2. |
| `bb(theta, phi, wavelength_temperature)` | Planck occupation factor at the perturbative wall temperature. Supply λ T_ss in m·K, broadcast with the coordinates. |
| `intensity(observer_mu, relative_azimuth, wavelength_temperature, n_sample=1000, seed=42)` | Wall-area mean of `bb` times visibility, shape `(M, L)` for M paired directions. Physical wall area, emissivity and the Planck prefactor are excluded. |
| `shadowing(observer_mu, relative_azimuth, n_sample=1000, seed=42)` | Reflection relative to a flat Lambert aperture, shape `(M,)`. Requires γ < π. |

The variance fit, `d2`, `t1`, `bb` and `intensity` require γ ≤ π/2 and
`solar_mu >= 0`. The expansion assumes the magnitude of `d1` is small
compared with one. Large corrections can yield nonpositive temperatures,
for which `bb` returns zero. The last two methods sample the wall uniformly
in area. See the [spherical crater example](../examples/spherical-crater-model.md).

## Hemispherical expansions

These functions in `neastris.material.crater` represent patterns symmetric
under azimuth reversal. Use paired direction cosines μ and azimuths φ
in radians. For maximum degree D there are B = (D + 1)(D + 2)/2 modes,
sorted by degree n and then order m, with 0 ≤ m ≤ n.

- `hemispherical_basis(n, m, mu, phi)` returns the real orthonormal cosine
  basis for M directions and B index pairs, shape `(M, B)`.
- `estimate_hemispherical_coefficients(max_degree, value, mu, phi)` fits
  samples of shape `(M, ...)` on 0 ≤ μ ≤ 1 by least squares. Normalize the
  input to a hemisphere integral of π. The fit fixes the first coefficient
  to √(π/2) and returns shape `(..., B)`.
- `evaluate_hemispherical_expansion(coeff, mu, phi)` reconstructs shape
  `(M, ...)`, returning zero for μ < 0. The fit can take negative values.

The smooth projected pattern g = μ is linear in μ and has hemisphere
integral π, so degree one suffices to recover it.

```python
from neastris.material.crater import (
    estimate_hemispherical_coefficients,
    evaluate_hemispherical_expansion,
)

mu = np.linspace(0.0, 1.0, 12)
az = np.linspace(-np.pi, np.pi, mu.size, endpoint=False)
coeff = estimate_hemispherical_coefficients(1, mu, mu, az)
fit = evaluate_hemispherical_expansion(coeff, mu, az)
np.testing.assert_allclose(fit, mu, atol=1e-14)
```

## Custom materials

`neastris.material.BaseMaterial` defines the abstract interface. To build
a frozen dataclass, inherit a reflection mixin (`LambertBRDF`,
`LommelSeeligerBRDF` or `LSLBRDF`), a surface mixin (`SmoothSurface` or
`CraterSurface`) and `BaseMaterial`, in that order. All are available
from `neastris.material`. The three built-in classes use `CraterSurface`.
