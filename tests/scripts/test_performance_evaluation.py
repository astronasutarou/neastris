"""Checks for scene-construction timing and isolated instrumentation."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neastris import ConvexScene, Scene
from neastris.body import create_concave_body
from neastris.geometry import Raycaster
from neastris.scene import nonconvex
from neastris.scene.base import BaseScene
from scripts import performance_evaluation


@pytest.fixture
def scene_options():
    return {
        'body': create_concave_body(
            thermal_inertia=180.0, rotation_period=43.0
        ),
        'distance': 1.3,
        'phase_angle': 0.6,
        'pole': (0.2, 1.1),
        'subsurface_depth': 0.4,
        'expansion_order': 2,
    }


def _instrumented_attributes():
    targets = [
        (BaseScene, '__post_init__'),
        (Scene, '_model_directions'),
        (ConvexScene, '_incidence_coefficients'),
        (Raycaster, '__post_init__'),
        (Scene, '_initialize_directional_parameters'),
        (Raycaster, 'facet_visibility'),
        (nonconvex.thermal, '_compute_thermal_coupling'),
        (ConvexScene, '_initialize_illumination'),
    ]
    targets.extend(
        (scene_class, name)
        for scene_class in (Scene, ConvexScene)
        for name in (
            'equilibrium_temperature', '_thermal_response_parameters'
        )
    )
    return [
        (owner, name, getattr(owner, name)) for owner, name in targets
    ]


def _assert_instrumentation_restored(attributes):
    for owner, name, original in attributes:
        assert getattr(owner, name) is original


def test_performance_samples_have_exclusive_stage_accounting(scene_options):
    attributes = _instrumented_attributes()
    results = performance_evaluation.evaluate_performance(
        **scene_options, repeat=2, warmup=1, n_sampling=17
    )

    assert set(results) == {'Scene', 'ConvexScene'}
    stage_names = (
        'initialization_ms', 'thermal_input_ms', 'temperature_response_ms'
    )
    for measurements in results.values():
        assert set(measurements) == {'profiled_total_ms', *stage_names}
        for values in measurements.values():
            assert values.shape == (2,)
            assert np.all(np.isfinite(values))
            assert np.all(values >= 0.0)
        assert_allclose(
            sum(measurements[name] for name in stage_names),
            measurements['profiled_total_ms'],
            rtol=1e-12,
            atol=1e-9,
        )
    _assert_instrumentation_restored(attributes)


@pytest.mark.parametrize('scene_class', [Scene, ConvexScene])
def test_profile_creation_preserves_thermal_solution(
    scene_options, scene_class
):
    options = dict(scene_options)
    if scene_class is Scene:
        options['n_sampling'] = 17
    reference = scene_class(**options)
    attributes = _instrumented_attributes()

    profiled, timings = performance_evaluation._profile_creation(
        scene_class, options
    )

    _assert_instrumentation_restored(attributes)
    assert isinstance(profiled, scene_class)
    for values in timings.values():
        assert np.isfinite(values)
        assert values >= 0.0
    assert_allclose(
        profiled._thermal_input_coefficients,
        reference._thermal_input_coefficients,
        rtol=1e-13,
        atol=1e-13,
    )
    assert_allclose(
        profiled._thermal_input_phase,
        reference._thermal_input_phase,
        rtol=1e-13,
        atol=1e-13,
    )
    assert_allclose(
        profiled.equilibrium_temperature,
        reference.equilibrium_temperature,
        rtol=1e-13,
        atol=1e-13,
    )
    times = np.array([0.0, 8.0, 31.0])
    assert_allclose(
        profiled.surface_temperature(times),
        reference.surface_temperature(times),
        rtol=1e-13,
        atol=1e-13,
    )


def test_raycaster_creation_is_counted_as_thermal_input(
    scene_options, monkeypatch
):
    elapsed_ns = 0
    original = Raycaster.__post_init__

    def create_raycaster(self):
        nonlocal elapsed_ns
        original(self)
        elapsed_ns += 250_000_000

    monkeypatch.setattr(Raycaster, '__post_init__', create_raycaster)
    monkeypatch.setattr(
        performance_evaluation, 'perf_counter_ns', lambda: elapsed_ns
    )

    _, timings = performance_evaluation._profile_creation(
        Scene, {**scene_options, 'n_sampling': 17}
    )

    assert timings['thermal_input_ms'] == 250.0
    assert timings['profiled_total_ms'] == 250.0
    assert timings['initialization_ms'] == 0.0
    assert timings['temperature_response_ms'] == 0.0


def test_profile_creation_restores_patches_after_thermal_failure(
    scene_options, monkeypatch
):
    def fail_response(self):
        raise RuntimeError('thermal response failed')

    monkeypatch.setattr(Scene, '_thermal_response_parameters', fail_response)
    attributes = _instrumented_attributes()

    with pytest.raises(RuntimeError, match='thermal response failed'):
        performance_evaluation._profile_creation(
            Scene, {**scene_options, 'n_sampling': 17}
        )

    _assert_instrumentation_restored(attributes)


@pytest.mark.parametrize(
    ('model', 'facet_count'), [('sphere', 6), ('local-file', 4)]
)
@pytest.mark.parametrize(
    ('warmup_args', 'warmups'), [([], 0), (['--warmup'], 1)]
)
def test_performance_cli_builds_model_and_reports_stages(
    tmp_path, monkeypatch, capsys, model, facet_count, warmup_args, warmups
):
    if model == 'sphere':
        model_arguments = ['2']
    else:
        source = tmp_path / 'tetrahedron shape.txt'
        source.write_text(
            '4 4\n'
            '0 0 0\n1 0 0\n0 1 0\n0 0 1\n'
            '1 3 2\n1 2 4\n1 4 3\n2 3 4\n',
            encoding='utf-8',
        )
        model_arguments = ['--source', str(source)]
    monkeypatch.setattr(
        performance_evaluation,
        'collect_environment',
        lambda: {'CPU': 'test processor', 'RAM (GiB)': '8.0'},
    )

    performance_evaluation.main([
        *model_arguments,
        '--repeat', '1',
        *warmup_args,
        '--expansion_order', '2',
        '--n_sampling', '9',
    ])

    output, progress = capsys.readouterr()
    labels = {line.partition(':')[0] for line in progress.splitlines()}
    for name in ('Scene', 'ConvexScene'):
        assert name in labels
        assert (f'{name} warmup' in labels) == bool(warmups)
    assert '100%' not in output
    for label in (
        'test processor',
        'RAM (GiB)',
        'Scene',
        'ConvexScene',
        'Initialization / coordinates',
        'Thermal input environment',
        'Temperature response',
        'Total (with mock)',
        'Median',
        'Min',
        'Max',
    ):
        assert label in output
    assert 'Total (without mock)' not in output
    lines = output.splitlines()
    assert f'# Facets: {facet_count}' in lines
    assert f'# Repeats: 1; warmups per class: {warmups}' in lines


@pytest.mark.parametrize('whole', [False, True])
def test_performance_constructs_each_scene_once_per_run(
    scene_options, monkeypatch, whole
):
    constructions = []
    original = BaseScene.__post_init__

    def record_creation(self):
        constructions.append(type(self))
        original(self)

    monkeypatch.setattr(BaseScene, '__post_init__', record_creation)
    results = performance_evaluation.evaluate_performance(
        **scene_options, repeat=2, warmup=1, whole=whole, n_sampling=17
    )

    for scene_class in (Scene, ConvexScene):
        assert constructions.count(scene_class) == 3
        if whole:
            samples = results[scene_class.__name__]
            assert set(samples) == {'total_ms'}
            assert samples['total_ms'].shape == (2,)


def test_performance_cli_whole_skips_profiling(monkeypatch, capsys):
    def reject_profiling(*args):
        pytest.fail('--whole must bypass the profiler')

    monkeypatch.setattr(
        performance_evaluation, '_profile_creation', reject_profiling
    )
    performance_evaluation.main([
        '2', '--whole', '--warmup', '--repeat', '1',
        '--expansion_order', '2', '--n_sampling', '9',
    ])

    output, progress = capsys.readouterr()
    assert '100%' in progress
    assert '100%' not in output
    assert output.count('Total (without mock)') == 2
    assert 'Total (with mock)' not in output
    assert 'Initialization / coordinates' not in output
    assert 'Thermal input environment' not in output
    assert 'Temperature response' not in output


@pytest.mark.parametrize('arguments', [[], ['2', '--source', 'unused.txt']])
def test_performance_cli_requires_exactly_one_model_source(
    arguments, monkeypatch, capsys
):
    def reject_environment_collection():
        pytest.fail('model selection must be validated before benchmarking')

    monkeypatch.setattr(
        performance_evaluation,
        'collect_environment',
        reject_environment_collection,
    )

    with pytest.raises(SystemExit) as error:
        performance_evaluation.main(arguments)

    assert error.value.code == 2
    assert 'error:' in capsys.readouterr().err
