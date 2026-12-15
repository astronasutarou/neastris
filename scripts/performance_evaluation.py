#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Measure Scene and ConvexScene construction in milliseconds.

Each repetition constructs one scene per class. By default, mocks measure
each stage and the total time. Use --whole to measure only the total time
without mocks. Timing excludes body creation, imports, environment
collection, and mock setup. Progress goes to stderr and results to stdout.

The exclusive categories are initialization/coordinate transformations,
thermal-input environment (including Raycaster construction, illumination,
observer visibility, Fourier coefficients, and radiative coupling), and
temperature response (equilibrium and harmonic amplitudes/delays).
"""

from __future__ import annotations

from argparse import ArgumentParser, ArgumentTypeError
from contextlib import ExitStack
from functools import wraps
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns

from unittest.mock import patch

import numpy as np
from numpy.typing import NDArray
from tqdm import tqdm

from neastris import Body, ConvexScene, Scene, __version__
from neastris.body import create_spherical_body
from neastris.geometry import Raycaster
from neastris.scene import nonconvex
from neastris.scene.base import BaseScene


_CATEGORIES = (
    'initialization_ms',
    'thermal_input_ms',
    'temperature_response_ms',
)
_LABELS = {
    'total_ms': 'Total (without mock)',
    'initialization_ms': 'Initialization / coordinates',
    'thermal_input_ms': 'Thermal input environment',
    'temperature_response_ms': 'Temperature response',
    'profiled_total_ms': 'Total (with mock)',
}


def _sysctl(name: str) -> str | None:
    """Read one macOS system setting when it is available."""

    try:
        result = subprocess.run(
            ['sysctl', '-n', name],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def _cpu_model() -> str:
    """Return the CPU model reported by the operating system."""

    if platform.system() == 'Linux':
        try:
            fields = {}
            for line in Path('/proc/cpuinfo').read_text().splitlines():
                key, separator, value = line.partition(':')
                if separator:
                    fields.setdefault(key.strip(), value.strip())
            model = fields.get('model name') or fields.get('Hardware')
            if model:
                return model
        except OSError:
            pass
    elif platform.system() == 'Darwin':
        model = _sysctl('machdep.cpu.brand_string') or _sysctl('hw.model')
        if model:
            return model
    return platform.processor() or 'unknown'


def _physical_ram_bytes() -> int | None:
    """Return total physical RAM in bytes when the OS reports it."""

    try:
        page_size = os.sysconf('SC_PAGE_SIZE')
        page_count = os.sysconf('SC_PHYS_PAGES')
        if page_size > 0 and page_count > 0:
            return page_size * page_count
    except (AttributeError, OSError, ValueError):
        pass
    if platform.system() == 'Darwin':
        memory = _sysctl('hw.memsize')
        if memory is not None:
            return int(memory)
    return None


def collect_environment() -> dict[str, str]:
    """Return machine details, package versions, and thread settings."""

    memory = _physical_ram_bytes()
    info = {
        'OS': (
            f'{platform.system()} {platform.release()} ({platform.machine()})'
        ),
        'CPU': _cpu_model(),
        'Logical CPUs': str(os.cpu_count() or 'unknown'),
        'RAM (GiB)': f'{memory / 1024**3:.2f}' if memory else 'unknown',
        'Python': platform.python_version(),
        'neastris': __version__,
    }
    for label, distribution in (
        ('NumPy', 'numpy'),
        ('SciPy', 'scipy'),
        ('Open3D', 'open3d'),
    ):
        try:
            info[label] = version(distribution)
        except PackageNotFoundError:
            info[label] = 'unknown'
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        info[name] = os.environ.get(name, 'unset')
    return info


class _CategoryTimer:
    """Attribute elapsed nanoseconds to exclusive nested categories."""

    def __init__(self, start: int) -> None:
        """Start in the initialization category at the supplied timestamp."""

        self.elapsed = dict.fromkeys(_CATEGORIES, 0)
        self.current = 'initialization_ms'
        self.started = start

    def _switch(self, category: str) -> None:
        """Finish the current interval and enter another category."""

        now = perf_counter_ns()
        self.elapsed[self.current] += now - self.started
        self.current = category
        self.started = now

    def wrap(self, function, category: str):
        """Wrap a callable while retaining its result and exceptions."""

        @wraps(function)
        def measured(*args, **kwargs):
            """Run the original callable in the selected timing category."""

            previous = self.current
            self._switch(category)
            try:
                return function(*args, **kwargs)
            finally:
                self._switch(previous)

        return measured

    def finish(self, end: int) -> dict[str, float]:
        """Return category durations in milliseconds at the end timestamp."""

        self.elapsed[self.current] += end - self.started
        return {key: elapsed / 1e6 for key, elapsed in self.elapsed.items()}


def _time_creation(
    scene_class: type[BaseScene],
    arguments: dict,
) -> tuple[BaseScene, dict[str, float]]:
    """Time the entire constructor without installing any mocks."""

    start = perf_counter_ns()
    scene = scene_class(**arguments)
    elapsed = perf_counter_ns() - start
    return scene, {'total_ms': elapsed / 1e6}


def _profile_creation(
    scene_class: type[BaseScene],
    arguments: dict,
) -> tuple[BaseScene, dict[str, float]]:
    """Construct a scene with exclusive category timing.

    Arguments:
        scene_class (type[BaseScene]):
            Scene or ConvexScene class to construct.
        arguments (dict):
            Constructor keyword arguments, including the prepared body.

    Returns:
        tuple[BaseScene, dict[str, float]]:
            New scene and category/profiled-total durations in milliseconds.
    """

    timer = _CategoryTimer(0)
    targets = (
        (BaseScene, '__post_init__', 'initialization_ms'),
        (Scene, '_model_directions', 'initialization_ms'),
        (ConvexScene, '_incidence_coefficients', 'initialization_ms'),
        (Raycaster, '__post_init__', 'thermal_input_ms'),
        (Raycaster, 'facet_visibility', 'thermal_input_ms'),
        (nonconvex.thermal, '_compute_thermal_coupling', 'thermal_input_ms'),
        (Scene, '_initialize_directional_parameters', 'thermal_input_ms'),
        (ConvexScene, '_initialize_illumination', 'thermal_input_ms'),
        (Scene, 'equilibrium_temperature', 'temperature_response_ms'),
        (ConvexScene, 'equilibrium_temperature', 'temperature_response_ms'),
        (Scene, '_thermal_response_parameters', 'temperature_response_ms'),
        (
            ConvexScene,
            '_thermal_response_parameters',
            'temperature_response_ms',
        ),
    )
    with ExitStack() as patches:
        for owner, name, category in targets:
            original = getattr(owner, name)
            if isinstance(original, property):
                replacement = property(
                    timer.wrap(original.fget, category),
                    original.fset,
                    original.fdel,
                    original.__doc__,
                )
            else:
                replacement = timer.wrap(original, category)
            patches.enter_context(patch.object(owner, name, new=replacement))
        start = perf_counter_ns()
        timer.started = start
        try:
            scene = scene_class(**arguments)
        finally:
            end = perf_counter_ns()
            durations = timer.finish(end)
    durations['profiled_total_ms'] = (end - start) / 1e6
    return scene, durations


def evaluate_performance(
    body: Body,
    *,
    repeat: int = 5,
    warmup: int = 0,
    whole: bool = False,
    distance: float = 1.0,
    phase_angle: float = np.pi / 2,
    pole: tuple[float, float] = (0.0, np.pi / 2),
    subsurface_depth: float = 1.0,
    expansion_order: int = 16,
    n_sampling: int = 360,
) -> dict[str, dict[str, NDArray]]:
    """Measure fresh construction of both scene classes for one body.

    Arguments:
        body (Body):
            Body constructed before timing. The same body is used in all runs.
        repeat (int):
            Positive number of measured constructions per class.
        warmup (int):
            Warmup runs per class, excluded from the reported timings.
        whole (bool):
            Measure only the total construction time without mocks.
            Otherwise, profile the individual stages and the total.
        distance (float):
            Heliocentric distance in au. Defaults to 1.0.
        phase_angle (float):
            Observer phase angle in radians. Defaults to pi / 2.
        pole (tuple[float, float]):
            Pole longitude/latitude in radians. Defaults to (0, pi / 2).
        subsurface_depth (float):
            Bottom depth in meters. Defaults to 1.0.
        expansion_order (int):
            Maximum Fourier order. Defaults to 16.
        n_sampling (int):
            Phase samples for Scene; must exceed twice expansion_order.
            ConvexScene uses analytic illumination. Defaults to 360.

    Returns:
        dict:
            Class names mapped to timing arrays of length repeat in ms.
            Whole runs return total_ms only. Profiled runs return three
            category arrays and their sum, profiled_total_ms.
    """

    if repeat < 1 or warmup < 0:
        raise ValueError('repeat must be positive and warmup nonnegative')
    if n_sampling < 2 * expansion_order + 1:
        raise ValueError('n_sampling must be at least 2*expansion_order + 1')
    common = dict(
        body=body,
        distance=distance,
        phase_angle=phase_angle,
        pole=pole,
        subsurface_depth=subsurface_depth,
        expansion_order=expansion_order,
    )
    measure = _time_creation if whole else _profile_creation
    result = {}
    for scene_class in (Scene, ConvexScene):
        arguments = dict(common)
        if scene_class is Scene:
            arguments['n_sampling'] = n_sampling
        name = scene_class.__name__
        if warmup:
            for _ in tqdm(
                range(warmup), desc=f'{name} warmup', file=sys.stderr
            ):
                measure(scene_class, arguments)
        samples = {}
        for _ in tqdm(range(repeat), desc=name, file=sys.stderr):
            scene, durations = measure(scene_class, arguments)
            del scene
            for key, elapsed in durations.items():
                samples.setdefault(key, []).append(elapsed)
        result[name] = {
            key: np.asarray(values, dtype=np.float64)
            for key, values in samples.items()
        }
    return result


def print_results(
    body: Body,
    results: dict[str, dict[str, NDArray]],
    environment: dict[str, str],
    *,
    repeat: int,
    warmup: int,
    expansion_order: int,
    n_sampling: int,
) -> None:
    """Print environment, model settings, and timing summaries to stdout."""

    for name, value in environment.items():
        print(f'# {name}: {value}')
    print(f'# Facets: {len(body.facets)}')
    print(
        f'# Fourier order: {expansion_order}; '
        f'Scene phase samples: {n_sampling}'
    )
    print(f'# Repeats: {repeat}; warmups per class: {warmup}')
    print()
    print('## Body creation, imports and scene deletion are outside timing.')
    if any('profiled_total_ms' in samples for samples in results.values()):
        print('## Mock setup is outside timing. Categories are exclusive.')
        print(
            '# Thermal input includes Raycaster, '
            'viewing visibility and coupling.'
        )
    print()
    print(
        f'{"Class":<12} {"Measurement":<31}'
        f' {"Median (ms)":>13} {"Min (ms)":>13} {"Max (ms)":>13}'
    )
    for name, samples in results.items():
        for key, values in samples.items():
            label = _LABELS[key]
            print(
                f'{name:<12} {label:<31}'
                f' {np.median(values):13.6f}'
                f' {np.min(values):13.6f} {np.max(values):13.6f}'
            )


def _nonnegative_int(value: str) -> int:
    """Parse a nonnegative integer option."""

    number = int(value)
    if number < 0:
        raise ArgumentTypeError('must be nonnegative')
    return number


def _positive_int(value: str) -> int:
    """Parse a positive integer option."""

    number = int(value)
    if number < 1:
        raise ArgumentTypeError('must be positive')
    return number


def main(argv: list[str] | None = None) -> None:
    """Run the scene construction benchmark."""

    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        'nside',
        nargs='?',
        type=_positive_int,
        help='Fibonacci sphere resolution (4*nside - 2 facets)',
    )

    parser.add_argument(
        '--source',
        type=Path,
        help='local DAMIT text or OBJ file; used instead of nside',
    )
    parser.add_argument(
        '--format',
        type=str,
        choices=('txt', 'obj'),
        help='shape file format',
    )
    parser.add_argument(
        '--repeat',
        type=_positive_int,
        default=5,
        help='number of iterations (defaults to 5)',
    )
    parser.add_argument(
        '--whole',
        action='store_true',
        help='measure only total construction time without mocks',
    )
    parser.add_argument(
        '--warmup',
        action='store_true',
        help='construct each scene class once before timing',
    )
    parser.add_argument(
        '--expansion_order',
        type=_nonnegative_int,
        default=16,
        help='Fourier expansion order (defaults to 16)',
    )
    parser.add_argument(
        '--n_sampling',
        type=_positive_int,
        default=360,
        help='number of phase sampling (defaults to 360)',
    )
    args = parser.parse_args(argv)

    if (args.nside is None) == (args.source is None):
        parser.error('provide either nside or --source, but not both')
    if args.nside is not None and args.nside < 2:
        parser.error('nside must be at least 2')
    if args.n_sampling < 2 * args.expansion_order + 1:
        parser.error('n_sampling must be at least 2*expansion_order + 1')

    environment = collect_environment()

    if args.nside is not None:
        body = create_spherical_body(args.nside)
    else:
        body = Body.from_DAMIT(args.source, format=args.format)

    settings = dict(
        repeat=args.repeat,
        warmup=int(args.warmup),
        expansion_order=args.expansion_order,
        n_sampling=args.n_sampling,
    )

    results = evaluate_performance(body, whole=args.whole, **settings)
    print_results(body, results, environment, **settings)


if __name__ == '__main__':
    main()
