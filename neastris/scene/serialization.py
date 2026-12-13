"""Save and restore prepared asteroid scenes."""

from __future__ import annotations

from dataclasses import fields
from errno import EEXIST
from os import link, replace
from pathlib import Path
import pickle
from tempfile import NamedTemporaryFile
from typing import TypeVar, cast

import numpy as np
from numpy.typing import NDArray

from ..body import Body, TumblingBody
from ..body.tumbler import _compile_rotation
from ..facet import Facet
from ..material import (
    BaseMaterial,
    LambertMaterial,
    LommelSeeligerMaterial,
    LSLMaterial,
)
from ..material.surface import _crater_coefficient_sources
from .base import BaseScene
from .convex import ConvexScene
from .nonconvex import Scene

__all__ = ['load_scene']

_FORMAT = 'neastris.scene'
_FORMAT_VERSION = 1
_SCENE_TYPES = {'Scene': Scene, 'ConvexScene': ConvexScene}
_BODY_TYPES = {'Body': Body, 'TumblingBody': TumblingBody}
_MATERIAL_TYPES = {
    cls.__name__: cls
    for cls in (LambertMaterial, LommelSeeligerMaterial, LSLMaterial)
}
_SCENE_SETTINGS = (
    'distance',
    'pole',
    'phase_angle',
    'subsurface_depth',
    'expansion_order',
)
_SCENE_ARRAYS = (
    '_rotation_matrix',
    '_thermal_input_coefficients',
    '_thermal_input_phase',
    '_equilibrium_cache',
    '_thermal_response_cache',
)
_GENERAL_ARRAYS = (
    '_thermal_coupling',
    '_observer_visibility_coefficients',
    '_observer_visibility_phase',
)
_TUMBLING_FIELDS = (
    'inertia_tensor',
    'max_denominator',
    'phase_tolerance',
    '_period_ratio',
    '_period_ratio_fraction',
    '_dimensionless_period',
)
_T = TypeVar('_T')
_S = TypeVar('_S', bound=BaseScene)


def _kind(instance, supported: dict[str, type]) -> str:
    cls = type(instance)
    if supported.get(cls.__name__) is not cls:
        raise TypeError(f'{cls.__name__} is not supported by scene snapshots')
    return cls.__name__


def _capture_scene(scene: BaseScene) -> dict:
    from .. import __version__

    scene_kind = _kind(scene, _SCENE_TYPES)
    body = scene.body
    body_kind = _kind(body, _BODY_TYPES)
    material = body.material
    material_kind = _kind(material, _MATERIAL_TYPES)
    if any(type(facet) is not Facet for facet in body.facets):
        raise TypeError(
            'facet subclasses are not supported by scene snapshots'
        )

    scene_fields = _SCENE_SETTINGS + _SCENE_ARRAYS
    if type(scene) is Scene:
        scene_fields += ('n_sampling',) + _GENERAL_ARRAYS
    body_fields = ('rotation_period', '_vertices', '_normals', '_areas')
    if type(body) is TumblingBody:
        body_fields += _TUMBLING_FIELDS

    return {
        'format': _FORMAT,
        'format_version': _FORMAT_VERSION,
        'neastris_version': __version__,
        'scene': {
            'kind': scene_kind,
            'state': {name: getattr(scene, name) for name in scene_fields},
        },
        'body': {
            'kind': body_kind,
            'state': {name: getattr(body, name) for name in body_fields},
        },
        'material': {
            'kind': material_kind,
            'parameters': {
                p.name: getattr(material, p.name)
                for p in fields(material)
                if p.init
            },
            'coefficient_sources': _crater_coefficient_sources(material),
        },
    }


def _save_scene(
    scene: BaseScene,
    filename: str | Path,
    *,
    overwrite: bool,
) -> None:
    destination = Path(filename)
    if not overwrite and (destination.exists() or destination.is_symlink()):
        raise FileExistsError(
            EEXIST, 'Scene snapshot already exists', filename
        )
    snapshot = _capture_scene(scene)

    stream = NamedTemporaryFile(
        mode='wb',
        dir=destination.parent,
        delete=False,
    )
    temporary = Path(stream.name)
    try:
        with stream:
            pickle.dump(snapshot, stream, protocol=5)
        if overwrite:
            replace(temporary, destination)
        else:
            link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _restore_instance(cls: type[_T], state: dict) -> _T:
    instance = object.__new__(cls)
    for name, value in state.items():
        object.__setattr__(instance, name, value)
    return instance


def _read_only_array(
    value: NDArray,
    shape: tuple[int, ...],
    name: str,
) -> NDArray:
    if (
        not isinstance(value, np.ndarray)
        or value.shape != shape
        or value.dtype != np.float64
    ):
        raise ValueError(f'{name} must be a float64 array of shape {shape}')
    value.setflags(write=False)
    return value


def _restore_body(snapshot: dict, material: BaseMaterial) -> Body:
    body_type = _BODY_TYPES[snapshot['kind']]
    state = snapshot['state']
    size = len(state['_areas'])
    if size == 0:
        raise ValueError('body must contain at least one facet')
    vertices = _read_only_array(state['_vertices'], (size, 3, 3), 'vertices')
    normals = _read_only_array(state['_normals'], (size, 3), 'normals')
    areas = _read_only_array(state['_areas'], (size,), 'areas')
    facets = tuple(
        _restore_instance(
            Facet,
            {
                'vertices': triangle,
                'normal': normal,
                'area': float(area),
            },
        )
        for triangle, normal, area in zip(vertices, normals, areas)
    )
    body_state = {
        'facets': facets,
        'material': material,
        'rotation_period': state['rotation_period'],
        '_vertices': vertices,
        '_normals': normals,
        '_areas': areas,
    }
    if body_type is TumblingBody:
        body_state.update({name: state[name] for name in _TUMBLING_FIELDS})
        inertia = _read_only_array(
            state['inertia_tensor'],
            (3, 3),
            'inertia_tensor',
        )
        attitude, component_period = _compile_rotation(inertia)
        ratio = state['_period_ratio_fraction']
        denominator = 1 if ratio is None else ratio[1]
        if not np.isclose(
            denominator * component_period,
            state['_dimensionless_period'],
            rtol=1e-12,
            atol=0.0,
        ):
            raise ValueError('regenerated attitude has a different period')
        body_state['_attitude_function'] = attitude
    return _restore_instance(body_type, body_state)


def _restore_scene(
    scene_type: type[_S],
    state: dict,
    body: Body,
) -> _S:
    size = len(body.facets)
    order = state['expansion_order']
    if not isinstance(order, int) or order < 0:
        raise ValueError('expansion_order must be a nonnegative integer')
    coefficients = (size, order + 1)
    general = scene_type is Scene
    shapes = {
        '_rotation_matrix': (3, 3),
        '_thermal_input_coefficients': coefficients,
        '_thermal_input_phase': coefficients if general else (size,),
        '_equilibrium_cache': (size,),
    }
    settings = _SCENE_SETTINGS
    if general:
        settings += ('n_sampling',)
        shapes.update({
            '_thermal_coupling': (size, size),
            '_observer_visibility_coefficients': coefficients,
            '_observer_visibility_phase': coefficients,
        })
    scene_state = {'body': body, **{name: state[name] for name in settings}}
    scene_state.update({
        name: _read_only_array(state[name], shape, name)
        for name, shape in shapes.items()
    })
    amplitude, delay = state['_thermal_response_cache']
    scene_state['_thermal_response_cache'] = (
        _read_only_array(
            amplitude, (size, order), 'thermal response amplitude'
        ),
        _read_only_array(delay, (size, order), 'thermal response delay'),
    )
    return _restore_instance(scene_type, scene_state)


def _load_scene(filename: str | Path, expected_type: type[_S]) -> _S:
    with Path(filename).open('rb') as stream:
        snapshot = pickle.load(stream)

    if not isinstance(snapshot, dict) or snapshot.get('format') != _FORMAT:
        raise ValueError('file is not a neastris scene snapshot')
    if snapshot.get('format_version') != _FORMAT_VERSION:
        raise ValueError('unsupported neastris scene snapshot format version')
    try:
        scene_snapshot = snapshot['scene']
        scene_type = _SCENE_TYPES[scene_snapshot['kind']]
    except (KeyError, TypeError) as error:
        raise ValueError('invalid scene type in snapshot') from error
    if not issubclass(scene_type, expected_type):
        raise TypeError(
            f'snapshot contains {scene_type.__name__}, '
            f'expected {expected_type.__name__}'
        )

    try:
        material_snapshot = snapshot['material']
        material_type = _MATERIAL_TYPES[material_snapshot['kind']]
        material = material_type(**material_snapshot['parameters'])
        sources = _crater_coefficient_sources(material)
        if sources != material_snapshot['coefficient_sources']:
            raise ValueError(
                'crater coefficient tables differ from the snapshot'
            )
        body = _restore_body(snapshot['body'], material)
        return _restore_scene(
            cast(type[_S], scene_type),
            scene_snapshot['state'],
            body,
        )
    except (KeyError, TypeError) as error:
        raise ValueError('invalid state in neastris scene snapshot') from error


def load_scene(filename: str | Path) -> BaseScene:
    """Load a prepared scene saved with Scene.save or ConvexScene.save.

    The saved scene type determines the class of the restored object.
    Only load pickle files from trusted sources.

    Arguments:
        filename (str or Path):
            Path to the scene snapshot.

    Returns:
        Scene or ConvexScene:
            The reconstructed scene with its stored calculation results.
    """

    return _load_scene(filename, BaseScene)
