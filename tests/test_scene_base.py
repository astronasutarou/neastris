"""Checks for scene abstraction, immutability, and harmonic phase handling."""

from dataclasses import FrozenInstanceError, dataclass, replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from astris import BaseScene, Body, ConvexScene, Material, Scene


@dataclass(frozen=True, eq=False)
class IndependentPhaseScene(ConvexScene):
    """Synthetic heating with independent phases and partial visibility."""

    def _harmonic_parameters(self, order):
        count = len(self.body.facets)
        coeff = np.full(count, [1.0, 0.2, 0.1][order])
        phase = np.full(count, [0.0, 0.4, 1.7][order])
        return coeff, phase

    def _observer_visibility(self, t):
        fractions = np.arange(1, len(self.body.facets) + 1) / 4.0
        return fractions[..., np.newaxis] * np.maximum(
            self.observer_mu(t), 0.0
        )


def test_base_scene_requires_scene_specific_models(axis_facets):
    body = Body(axis_facets, Material(100.0), 4.0)
    with pytest.raises(TypeError, match='abstract'):
        BaseScene(body, distance=1.0)


def test_illumination_models_must_define_thermal_response(axis_facets):
    class IlluminationOnlyScene(BaseScene):
        """Scene without an equilibrium or harmonic thermal model."""

        def _harmonic_parameters(self, order):
            values = np.zeros(len(self.body.facets))
            return values, values

        def _observer_visibility(self, t):
            return np.maximum(self.observer_mu(t), 0.0)

    body = Body(axis_facets, Material(100.0), 4.0)
    with pytest.raises(TypeError) as error:
        IlluminationOnlyScene(body, distance=1.0)

    assert 'equilibrium_temperature' in str(error.value)
    assert '_thermal_response_parameters' in str(error.value)


def test_general_scene_provides_heating_and_visibility_models(axis_facets):
    body = Body(axis_facets, Material(100.0), 4.0)
    scene = Scene(body, distance=1.0, n_sampling=64)

    assert isinstance(scene, BaseScene)
    assert scene.q0.shape == (len(body.facets),)
    assert scene._observer_visibility(np.array([0.0])).shape == (3, 1)


@pytest.mark.parametrize('time', [0.0, np.float64(-0.23), np.array(0.5)])
def test_convex_scene_observer_visibility_accepts_scalar_times(
    axis_facets, time,
):
    scene = ConvexScene(Body(axis_facets, Material(100.0), 4.0), 1.0)

    assert_allclose(
        scene._observer_visibility(time),
        np.maximum(scene.observer_mu(time), 0.0),
    )


@pytest.mark.parametrize('scene_type', [ConvexScene, Scene])
@pytest.mark.parametrize('times', [np.nan, np.inf, -np.inf, [[0.0, 1.0]]])
def test_scene_observer_visibility_rejects_invalid_times(
    axis_facets, scene_type, times,
):
    kwargs = {'n_sampling': 64} if scene_type is Scene else {}
    scene = scene_type(Body(axis_facets, Material(100.0), 4.0), 1.0, **kwargs)

    with pytest.raises(ValueError, match='t must'):
        scene._observer_visibility(times)


@pytest.mark.parametrize(
    'attribute',
    [
        'body',
        'distance',
        'phase_angle',
        'subsurface_depth',
        'pole',
        'expansion_order',
        '_rotation_matrix',
        '_thermal_input_coefficients',
        '_thermal_input_phase',
        '_thermal_response_cache',
    ],
)
def test_convex_scene_attributes_are_frozen(axis_facets, attribute):
    scene = ConvexScene(Body(axis_facets, Material(100.0), 4.0), 1.0)
    assert isinstance(scene, BaseScene)
    with pytest.raises(FrozenInstanceError):
        setattr(scene, attribute, getattr(scene, attribute))


def test_scene_copies_pole_and_protects_cached_arrays(axis_facets):
    pole = np.array([0.4, 0.6])
    scene = ConvexScene(
        Body(axis_facets, Material(100.0), 4.0), 1.0, pole=pole
    )
    before = scene.normals(0.7)
    coeff, phase = scene._fourier_parameters()

    pole[:] = 0.0

    assert scene.pole == (0.4, 0.6)
    assert_array_equal(scene.normals(0.7), before)
    for cached in (scene._rotation_matrix, coeff, phase, scene.q0):
        with pytest.raises(ValueError, match='read-only'):
            cached.flat[0] = 0.0


def test_replace_rebuilds_placement_and_spectrum(axis_facets):
    material = Material(100.0)
    original = ConvexScene(
        Body(axis_facets[:1], material, 4.0), 1.0, expansion_order=6
    )
    updated = replace(
        original,
        body=Body(axis_facets, material, 4.0),
        pole=(0.0, 0.0),
        expansion_order=2,
    )

    assert updated.body.material is original.body.material
    assert original._fourier_parameters()[0].shape == (1, 7)
    assert updated._fourier_parameters()[0].shape == (3, 3)
    assert_allclose(original.q0, [2.0 / np.pi])
    assert_array_equal(updated.q0, [0.0, 0.0, 2.0])
    assert_allclose(updated.normals(0.0)[2], [1, 0, 0], atol=1e-15)


def test_convex_heating_harmonics_match_clipped_geometric_incidence(
    axis_facets,
):
    scene = ConvexScene(
        Body(axis_facets, Material(200.0), 100.0),
        1.0,
        pole=(0.4, 0.6),
        expansion_order=6,
    )
    times = np.linspace(0, scene.body.rotation_period, 8192, endpoint=False)
    heating = np.maximum(scene.solar_mu(times), 0.0)
    spectrum = 2.0 * np.fft.rfft(heating, axis=1) / times.size

    for order in range(scene.expansion_order + 1):
        coeff, phase = scene._harmonic_parameters(order)
        assert_allclose(
            spectrum[:, order], coeff * np.exp(-1j * phase), atol=2e-7
        )


def test_base_temperature_uses_independent_harmonic_phases(axis_facets):
    scene = IndependentPhaseScene(
        Body(axis_facets[:2], Material(200.0), 100.0),
        1.0,
        expansion_order=2,
    )
    times = np.linspace(0, scene.body.rotation_period, 64, endpoint=False)
    temperatures = scene.surface_temperature(times)
    spectrum = 2.0 * np.fft.rfft(temperatures, axis=1) / times.size
    t0 = scene.equilibrium_temperature
    material = scene.body.material
    radiative_response = 4.0 * material.emissivity * 5.670374419e-8 * t0**3

    for order, coefficient, phase in [(1, 0.2, 0.4), (2, 0.1, 1.7)]:
        conduction = material.thermal_inertia * np.sqrt(
            order * scene.body.angular_frequency / 2.0
        )
        amplitude = scene.thermal_input * coefficient / np.hypot(
            radiative_response + conduction, conduction
        )
        delay = np.arctan2(conduction, radiative_response + conduction)
        expected = amplitude * np.exp(-1j * (phase + delay))
        assert_allclose(spectrum[:, order], expected, atol=1e-12)

    assert_allclose(
        temperatures.mean(axis=1), t0 + scene.temperature_shift
    )


@pytest.mark.parametrize('emissivity', [0.2, 0.7, 1.0])
def test_equilibrium_temperature_satisfies_uncoupled_energy_balance(
    axis_facets, emissivity
):
    material = Material(100.0, emissivity=emissivity)
    scene = ConvexScene(Body(axis_facets, material, 100.0), 1.0)
    emitted_flux = (
        emissivity * 5.670374419e-8 * scene.equilibrium_temperature**4
    )
    absorbed_flux = scene.solar_flux * (1 - material.albedo) * scene.q0 / 2

    assert_allclose(emitted_flux, absorbed_flux, rtol=1e-14)


def test_equilibrium_temperature_uses_current_emissivity(axis_facets):
    material = Material(100.0, emissivity=0.7)
    scene = ConvexScene(Body(axis_facets, material, 100.0), 1.0)
    before = scene.equilibrium_temperature

    material.emissivity = 0.35

    assert_allclose(scene.equilibrium_temperature, before * 2**0.25)


def test_base_observables_use_mean_visibility_and_positive_incidence(
    axis_facets,
):
    scene = IndependentPhaseScene(
        Body(axis_facets, Material(200.0), 4.0),
        1.0,
        phase_angle=0.0,
        expansion_order=2,
    )
    times = np.arange(4, dtype=float)
    expected_area = np.array([
        [0.125, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.25],
        [0.0, 0.0, 0.0, 0.0],
    ])

    assert_allclose(scene.projected_area(times), expected_area, atol=1e-15)
    assert_allclose(
        scene.lambert_reflection(times),
        expected_area * scene.body.material.albedo,
        atol=1e-15,
    )
    assert_allclose(scene.solar_mu(times)[0, 2], -1.0)
    assert_allclose(scene.observer_mu(times)[0, 2], -1.0)

    dark_side = replace(scene, phase_angle=np.pi)
    assert dark_side.projected_area(times)[0, 2] > 0.0
    assert dark_side.lambert_reflection(times)[0, 2] == 0.0


@pytest.mark.parametrize(
    'property_name', ['thermal_inertia', 'emissivity', 'albedo']
)
def test_material_updates_change_response_without_changing_spectrum(
    axis_facets, property_name
):
    scene = ConvexScene(Body(axis_facets[:1], Material(200.0), 100.0), 1.0)
    times = np.array([5.0, 15.0])
    before_temperature = scene.surface_temperature(times)
    coeff, phase = scene._fourier_parameters()

    values = {'thermal_inertia': 400.0, 'emissivity': 0.9, 'albedo': 0.1}
    setattr(scene.body.material, property_name, values[property_name])
    after_temperature = scene.surface_temperature(times)

    assert not np.allclose(after_temperature, before_temperature)
    assert_allclose(
        after_temperature, replace(scene).surface_temperature(times)
    )
    assert scene._fourier_parameters()[0] is coeff
    assert scene._fourier_parameters()[1] is phase
