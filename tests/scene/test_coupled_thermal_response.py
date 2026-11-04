"""Checks for coupled harmonic temperatures and facet-dependent phases."""

from dataclasses import dataclass, field, replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neastris import Body, LambertMaterial, Scene


@dataclass(frozen=True, eq=False)
class PrescribedHarmonicScene(Scene):
    """Two facets with prescribed mean heating and harmonic forcing."""

    heating: tuple[float, float] = field(kw_only=True)
    harmonics: tuple[tuple[float, float], ...] = field(kw_only=True)
    phases: tuple[tuple[float, float], ...] = field(kw_only=True)

    def _harmonic_parameters(self, order):
        if order == 0:
            return np.asarray(self.heating), np.zeros(2)
        return (
            np.asarray(self.harmonics[order - 1]),
            np.asarray(self.phases[order - 1]),
        )


@pytest.fixture
def coupled_scene_factory(facing_vertices):
    """Construct facing facets with unequal areas and temperatures."""

    def create(
        emissivity=0.7,
        heating=(2.0, 0.8),
        harmonics=((0.2, 0.1), (0.12, 0.17), (0.11, 0.06)),
        phases=((0.4, 1.7), (-0.8, 0.3), (1.2, -2.0)),
    ):
        return PrescribedHarmonicScene(
            Body(
                facing_vertices,
                LambertMaterial(100.0, emissivity=emissivity),
                100.0,
            ),
            1.0,
            expansion_order=len(harmonics),
            n_sampling=16,
            heating=heating,
            harmonics=harmonics,
            phases=phases,
        )

    return create


def _two_facet_response(scene):
    """Evaluate the closed-form solution of each two-facet complex system."""

    material = scene.body.material
    hr = (
        4
        * material.emissivity
        * 5.670374419e-8
        * (scene.equilibrium_temperature**3)
    )
    coupling = material.emissivity * scene._thermal_coupling
    response = np.empty((2, scene.expansion_order), dtype=complex)
    for order in range(1, scene.expansion_order + 1):
        coeff, phase = scene._harmonic_parameters(order)
        forcing = (
            scene.thermal_input
            * coeff
            * (np.cos(phase) - 1.0j * np.sin(phase))
        )
        conduction = material.thermal_inertia * np.sqrt(
            order * scene.body.angular_frequency / 2
        )
        diagonal = hr + (1.0 + 1.0j) * conduction
        determinant = (
            diagonal[0] * diagonal[1]
            - coupling[0, 1] * coupling[1, 0] * hr[0] * hr[1]
        )
        response[0, order - 1] = (
            diagonal[1] * forcing[0] + coupling[0, 1] * hr[1] * forcing[1]
        ) / determinant
        response[1, order - 1] = (
            diagonal[0] * forcing[1] + coupling[1, 0] * hr[0] * forcing[0]
        ) / determinant
    return response


@pytest.mark.parametrize('emissivity', [0.2, 0.7, 1.0])
def test_coupled_harmonics_match_two_facet_analytic_solution(
    coupled_scene_factory,
    emissivity,
):
    scene = coupled_scene_factory(emissivity=emissivity)
    amplitude, delay = scene._thermal_response_parameters()
    expected = _two_facet_response(scene)
    phases = np.asarray(scene.phases).T

    assert amplitude.shape == delay.shape == (2, 3)
    assert not amplitude.flags.writeable
    assert not delay.flags.writeable
    assert_allclose(amplitude, np.abs(expected), rtol=1e-13)
    assert_allclose(
        amplitude * np.exp(-1.0j * (phases + delay)),
        expected,
        rtol=1e-13,
    )


@pytest.mark.parametrize('emissivity', [0.2, 0.7, 1.0])
def test_surface_temperature_harmonics_obey_coupled_energy_balance(
    coupled_scene_factory,
    emissivity,
):
    scene = coupled_scene_factory(emissivity=emissivity)
    times = np.arange(128) * scene.body.rotation_period / 128
    temperature = scene.surface_temperature(times)
    spectrum = 2 * np.fft.rfft(temperature, axis=1, norm='forward')
    material = scene.body.material
    t0 = scene.equilibrium_temperature
    hr = 4 * material.emissivity * 5.670374419e-8 * t0**3

    for order in range(1, scene.expansion_order + 1):
        response = spectrum[:, order]
        emitted = hr * response
        conduction = (
            material.thermal_inertia
            * np.sqrt(order * scene.body.angular_frequency / 2)
            * (1.0 + 1.0j)
            * response
        )
        net_flux = (
            emitted
            - material.emissivity * scene._thermal_coupling @ emitted
            + conduction
        )
        coeff, phase = scene._harmonic_parameters(order)
        assert_allclose(
            net_flux,
            scene.thermal_input * coeff * np.exp(-1.0j * phase),
            rtol=1e-12,
            atol=1e-11,
        )

    shift = -0.75 * np.sum(
        np.abs(_two_facet_response(scene)) ** 2, axis=1
    ) / t0
    assert_allclose(temperature.mean(axis=1), t0 + shift, atol=1e-12)


def test_coupling_drives_a_facet_without_direct_harmonic_heating(
    coupled_scene_factory,
):
    scene = coupled_scene_factory(
        heating=(2.0, 0.0),
        harmonics=((0.2, 0.0),),
        phases=((0.4, 0.0),),
    )
    amplitude, delay = scene._thermal_response_parameters()
    expected = _two_facet_response(scene)

    assert scene.equilibrium_temperature[1] > 0.0
    assert amplitude[1, 0] > 0.0
    assert_allclose(
        amplitude * np.exp(-1.0j * (np.asarray(scene.phases).T + delay)),
        expected,
        rtol=1e-13,
    )


def test_one_facet_heating_phase_changes_both_coupled_amplitudes(
    coupled_scene_factory,
):
    scene = coupled_scene_factory()
    updated = replace(scene, phases=((0.4, 2.2),) + scene.phases[1:])
    before = scene._thermal_response_parameters()[0]
    after = updated._thermal_response_parameters()[0]

    assert np.all(np.abs(after[:, 0] - before[:, 0]) > 1e-5)
    assert_allclose(after, np.abs(_two_facet_response(updated)), rtol=1e-13)


def test_common_heating_phase_shift_produces_a_temperature_time_shift(
    coupled_scene_factory,
):
    scene = coupled_scene_factory()
    spin_phase = 0.8
    shifted = replace(
        scene,
        phases=tuple(
            tuple(phi + order * spin_phase for phi in phase)
            for order, phase in enumerate(scene.phases, start=1)
        ),
    )
    times = np.array([0.0, 5.0, 17.0])

    assert_allclose(
        shifted.surface_temperature(
            times + spin_phase / scene.body.angular_frequency
        ),
        scene.surface_temperature(times),
        rtol=1e-13,
    )
