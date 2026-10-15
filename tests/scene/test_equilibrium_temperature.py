"""Checks for coupled and uncoupled radiative equilibrium temperatures."""

from dataclasses import dataclass, field, replace
from unittest.mock import Mock

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neastris import Body, ConvexScene, LambertMaterial, Scene
from neastris.body import create_concave_body
from neastris.scene import thermal


@dataclass(frozen=True, eq=False)
class HeatedCouplingScene(Scene):
    """Scene with prescribed zeroth-order solar-heating coefficients."""

    n_sampling: int = field(default=64, kw_only=True)
    heating: tuple[float, ...] = field(kw_only=True)

    def _harmonic_parameters(self, order):
        coeff = (
            np.asarray(self.heating)
            if order == 0
            else np.zeros_like(self.heating, dtype=float)
        )
        return coeff, np.zeros_like(coeff)


def _equilibrium_solve_count(solve):
    """Count equilibrium solves separately from harmonic batches."""

    return sum(call.args[0].ndim == 2 for call in solve.call_args_list)


@pytest.mark.parametrize('heating', [(2.0, 0.6), (2.0, 0.0), (0.0, 0.0)])
@pytest.mark.parametrize('emissivity', [0.2, 0.7, 1.0])
def test_equilibrium_temperature_matches_two_facet_analytic_solution(
    facing_vertices, heating, emissivity
):
    material = LambertMaterial(100.0, emissivity=emissivity)
    scene = HeatedCouplingScene(
        Body(facing_vertices, material, 100.0), 1.0, heating=heating
    )
    q = scene.thermal_input * np.asarray(heating) / 2
    a = emissivity * 6 / (16 * np.pi)
    b = emissivity * 1.5 / (16 * np.pi)
    emitted_flux = np.array([q[0] + a * q[1], q[1] + b * q[0]]) / (1 - a * b)
    expected = (emitted_flux / (emissivity * 5.670374419e-8)) ** 0.25

    with np.errstate(all='raise'):
        actual = scene.equilibrium_temperature

    assert actual.shape == (2,)
    assert_allclose(actual, expected, rtol=1e-14)


@pytest.mark.parametrize('emissivity', [0.2, 0.7, 1.0])
def test_equilibrium_temperature_recovers_prescribed_concave_body_solution(
    emissivity,
):
    body = create_concave_body()
    body = replace(
        body, material=replace(body.material, emissivity=emissivity)
    )
    geometry = Scene(body, 1.0, expansion_order=0, n_sampling=1)
    emitted_flux = np.full(len(body.facets), 300.0)
    absorbed_flux = emitted_flux - (
        emissivity * geometry._thermal_coupling @ emitted_flux
    )
    heating = tuple(2 * absorbed_flux / geometry.thermal_input)
    scene = HeatedCouplingScene(body, 1.0, heating=heating)
    expected = (300.0 / (emissivity * 5.670374419e-8)) ** 0.25

    assert_allclose(scene.equilibrium_temperature, expected, rtol=1e-14)


@pytest.mark.parametrize('heating', [(2.0,), (0.0,)])
@pytest.mark.parametrize('emissivity', [0.2, 1.0])
def test_equilibrium_temperature_keeps_single_facet_and_dark_cases(
    facing_vertices, heating, emissivity
):
    material = LambertMaterial(100.0, emissivity=emissivity)
    scene = HeatedCouplingScene(
        Body(facing_vertices[:1], material, 100.0), 1.0, heating=heating
    )
    expected = (
        scene.thermal_input
        * np.asarray(heating)
        / (2 * emissivity * 5.670374419e-8)
    ) ** 0.25

    with np.errstate(all='raise'):
        actual = scene.equilibrium_temperature

    assert actual.shape == (1,)
    assert_allclose(actual, expected, rtol=1e-14)


def test_equilibrium_temperature_uses_updated_material_properties(
    facing_vertices,
):
    material = LambertMaterial(100.0, emissivity=0.7)
    scene = HeatedCouplingScene(
        Body(facing_vertices, material, 100.0), 1.0, heating=(2.0, 0.0)
    )
    before = scene.equilibrium_temperature
    coupling = scene._thermal_coupling
    material = replace(material, emissivity=0.2, albedo=0.1)
    updated = scene.with_updated_params(material=material)
    emitted_flux = (
        material.emissivity
        * 5.670374419e-8
        * (updated.equilibrium_temperature**4)
    )

    assert not np.allclose(updated.equilibrium_temperature, before)
    assert_allclose(
        emitted_flux - material.emissivity * coupling @ emitted_flux,
        updated.thermal_input * updated.q0 / 2,
        rtol=1e-14,
        atol=1e-12,
    )
    assert updated._thermal_coupling is coupling
    assert scene.equilibrium_temperature is before


def test_equilibrium_temperature_reuses_solve_for_unchanged_material(
    facing_vertices,
    monkeypatch,
):
    material = LambertMaterial(100.0)
    solve = Mock(wraps=np.linalg.solve)
    monkeypatch.setattr(np.linalg, 'solve', solve)
    scene = HeatedCouplingScene(
        Body(facing_vertices, material, 100.0), 1.0, heating=(2.0, 0.0)
    )

    temperature = scene.equilibrium_temperature
    assert scene.equilibrium_temperature is temperature
    material = replace(
        material,
        thermal_inertia=200.0,
        density=800.0,
        specific_heat_capacity=1500.0,
    )
    updated = scene.with_updated_params(material=material)
    assert updated.equilibrium_temperature is temperature
    updated.surface_temperature(np.array([0.0, 25.0]))

    assert _equilibrium_solve_count(solve) == 1
    with pytest.raises(ValueError, match='read-only'):
        temperature[0] = 0.0


@pytest.mark.parametrize(
    ('name', 'value'), [('albedo', 0.1), ('emissivity', 0.2)]
)
def test_equilibrium_temperature_recomputes_after_material_change(
    facing_vertices,
    monkeypatch,
    name,
    value,
):
    material = LambertMaterial(100.0)
    solve = Mock(wraps=np.linalg.solve)
    monkeypatch.setattr(np.linalg, 'solve', solve)
    scene = HeatedCouplingScene(
        Body(facing_vertices, material, 100.0), 1.0, heating=(2.0, 0.0)
    )

    before = scene.equilibrium_temperature
    updated = scene.with_updated_params(
        material=replace(material, **{name: value})
    )
    after = updated.equilibrium_temperature
    updated_material = updated.body.material

    assert not np.allclose(after, before)
    assert updated.equilibrium_temperature is after
    assert _equilibrium_solve_count(solve) == 2
    emitted = updated_material.emissivity * 5.670374419e-8 * after**4
    assert_allclose(
        emitted
        - updated_material.emissivity * updated._thermal_coupling @ emitted,
        updated.thermal_input * updated.q0 / 2,
        rtol=1e-14,
        atol=1e-12,
    )

    restored = updated.with_updated_params(
        material=material
    ).equilibrium_temperature
    assert _equilibrium_solve_count(solve) == 3
    assert_allclose(restored, before, rtol=1e-14)


def test_coupled_equilibrium_is_baseline_of_temperature_profile(
    facing_vertices,
):
    scene = HeatedCouplingScene(
        Body(facing_vertices, LambertMaterial(100.0), 100.0),
        1.0,
        expansion_order=0,
        heating=(2.0, 0.0),
    )
    profile = scene.temperature_profile(np.array([0.0, 25.0]), [0.0, 0.001])
    expected = np.broadcast_to(
        scene.equilibrium_temperature[..., np.newaxis, np.newaxis], (2, 2, 2)
    )

    assert np.all(scene.equilibrium_temperature > 0.0)
    assert_allclose(profile, expected, rtol=1e-14)
    assert_allclose(scene.surface_temperature([0.0, 25.0]), profile[:, :, 0])


@pytest.mark.parametrize('coupling', [1.0, 2.0])
def test_equilibrium_temperature_rejects_singular_or_negative_flux(
    facing_vertices, coupling, monkeypatch
):
    monkeypatch.setattr(
        thermal,
        '_compute_thermal_coupling',
        Mock(return_value=np.array([[0.0, coupling], [coupling, 0.0]])),
    )

    error = np.linalg.LinAlgError if coupling == 1.0 else ValueError
    with pytest.raises(error):
        HeatedCouplingScene(
            Body(
                facing_vertices, LambertMaterial(100.0, emissivity=1.0), 100.0
            ),
            1.0,
            heating=(2.0, 2.0),
        )

    material = LambertMaterial(100.0, emissivity=0.2)
    scene = HeatedCouplingScene(
        Body(facing_vertices, material, 100.0),
        1.0,
        heating=(2.0, 2.0),
    )
    temperature = scene.equilibrium_temperature
    solve = Mock(wraps=np.linalg.solve)
    monkeypatch.setattr(np.linalg, 'solve', solve)
    updated_material = replace(material, emissivity=1.0)

    for _ in range(2):
        with pytest.raises(error):
            scene.with_updated_params(material=updated_material)
    assert solve.call_count == 2
    assert scene.equilibrium_temperature is temperature


@pytest.mark.parametrize('emissivity', [0.2, 0.7, 1.0])
def test_equilibrium_temperature_satisfies_uncoupled_energy_balance(
    axis_facets, emissivity
):
    material = LambertMaterial(100.0, emissivity=emissivity)
    scene = ConvexScene(Body(axis_facets, material, 100.0), 1.0)
    emitted_flux = (
        emissivity * 5.670374419e-8 * scene.equilibrium_temperature**4
    )
    absorbed_flux = scene.solar_flux * (1 - material.albedo) * scene.q0 / 2

    assert_allclose(emitted_flux, absorbed_flux, rtol=1e-14)


def test_equilibrium_temperature_uses_updated_emissivity(axis_facets):
    material = LambertMaterial(100.0, emissivity=0.7)
    scene = ConvexScene(Body(axis_facets, material, 100.0), 1.0)
    before = scene.equilibrium_temperature

    updated = scene.with_updated_params(
        material=replace(material, emissivity=0.35)
    )

    assert_allclose(updated.equilibrium_temperature, before * 2**0.25)
    assert scene.equilibrium_temperature is before
