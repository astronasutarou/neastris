"""Shared in-process and multiprocessing coefficient-builder checks."""

from importlib import import_module
import os
from pathlib import Path
import runpy
import subprocess
import sys


_ROOT = Path(__file__).resolve().parents[2]


def run_build(script, output, options, monkeypatch, *extra_options):
    """Exercise argument parsing and HDF5 output in the current process."""

    path = _ROOT / 'scripts' / script
    with monkeypatch.context() as patch:
        patch.setattr(
            sys,
            'argv',
            [
                str(path),
                str(output),
                '--workers',
                '1',
                *options,
                *extra_options,
            ],
        )
        module = import_module(f'scripts.{path.stem}')
        main = getattr(module, 'main', None)
        if main is None:
            runpy.run_path(str(path), run_name='__main__')
        else:
            main()


def run_parallel_build(script, output, options):
    """Exercise real process spawning with an isolated CLI invocation."""

    environment = dict(os.environ)
    environment.update(
        PYTHONPATH=os.pathsep.join(
            filter(
                None,
                (
                    str(_ROOT),
                    environment.get('PYTHONPATH'),
                ),
            )
        ),
        PYTHONDONTWRITEBYTECODE='1',
        OPEN3D_DISABLE_WEB_VISUALIZER='true',
        MPLBACKEND='Agg',
        MPLCONFIGDIR=str(output.parent / 'matplotlib'),
        OPENBLAS_NUM_THREADS='1',
        OMP_NUM_THREADS='1',
    )
    result = subprocess.run(
        [
            sys.executable,
            str(_ROOT / 'scripts' / script),
            str(output),
            '--workers',
            '2',
            *options,
        ],
        cwd=_ROOT,
        env=environment,
        text=True,
        capture_output=True,
        timeout=90,
        check=False,
    )
    assert result.returncode == 0, result.stderr
