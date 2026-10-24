"""Checks for Wavefront OBJ geometry and mesh format selection."""

from io import BytesIO, StringIO

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris import Body
from neastris.body.loader import _read_damit


VERTICES = np.array([[0, 0, 0], [2, 0, 0], [0, 3, 0]])
OBJ = """v 0 0 0
v 2 0 0
v 0 3 0
f 1 2 3
"""
TXT = """3 1
0 0 0
2 0 0
0 3 0
1 2 3
"""


@pytest.mark.parametrize('source_type', ['path', 'text-stream', 'byte-stream'])
def test_obj_is_detected_from_contents_after_bom_comments_and_blank_lines(
    tmp_path, source_type
):
    data = '\ufeff  # Wavefront mesh\n\n' + OBJ
    if source_type == 'path':
        source = tmp_path / 'misleading-extension.txt'
        source.write_text(data, encoding='utf-8')
    elif source_type == 'text-stream':
        source = StringIO('prefix\n' + data)
        source.readline()
    else:
        source = BytesIO(('prefix\n' + data).encode('utf-8'))
        source.readline()

    body = Body.from_DAMIT(source)

    assert_array_equal(body.vertices(), VERTICES[np.newaxis, ...])
    assert_array_equal(body.normals(), [[0, 0, 1]])
    assert_allclose(body.areas, [3.0])
    if hasattr(source, 'read'):
        assert not source.closed
        assert source.read() in ('', b'')


def test_obj_and_damit_import_produce_equivalent_transformed_bodies():
    matrix = np.array([[-2, 0.5, 0], [0, 3, 0.2], [0, 0, 4]])

    obj = Body.from_DAMIT(StringIO(OBJ), 250.0, 3600.0, matrix)
    txt = Body.from_DAMIT(StringIO(TXT), 250.0, 3600.0, matrix)

    assert_array_equal(obj.vertices(), txt.vertices())
    assert_allclose(obj.normals(), txt.normals())
    assert_allclose(obj.areas, txt.areas)
    assert obj.material == txt.material
    assert obj.rotation_period == txt.rotation_period


@pytest.mark.parametrize(
    'face', ['1/1 2/2 3/3', '1//1 2//1 3//1', '1/1/1 2/2/1 3/3/1']
)
def test_obj_faces_accept_texture_and_normal_vertex_references(face):
    data = OBJ.replace('f 1 2 3', f'f {face} # triangular facet')

    vertices, indices = _read_damit(StringIO(data))

    assert_array_equal(vertices, VERTICES)
    assert_array_equal(indices, [[0, 1, 2]])


def test_obj_negative_indices_are_relative_to_each_face_record():
    data = OBJ.replace('f 1 2 3', 'f -3 -2 -1')
    data += 'v 0 0 4\nf -4 -3 -1\n'

    vertices, indices = _read_damit(StringIO(data))

    assert_array_equal(vertices, np.vstack([VERTICES, [0, 0, 4]]))
    assert_array_equal(indices, [[0, 1, 2], [0, 1, 3]])


@pytest.mark.parametrize(('data', 'format'), [(TXT, '.TXT'), (OBJ, 'ObJ')])
def test_explicit_format_selects_the_mesh_parser(data, format):
    vertices, indices = _read_damit(StringIO(data), format=format)

    assert_array_equal(vertices, VERTICES)
    assert_array_equal(indices, [[0, 1, 2]])


def test_explicit_obj_format_accepts_metadata_before_vertex_records():
    data = 'o asteroid\nmtllib ignored.mtl\n' + OBJ
    data += 'vt 0 0\nvn 0 0 1\nusemtl ignored\n'

    with pytest.raises(ValueError):
        _read_damit(StringIO(data))
    body = Body.from_DAMIT(StringIO(data), format='obj')

    assert_array_equal(body.vertices(), VERTICES[np.newaxis, ...])


def test_unknown_mesh_format_is_rejected():
    with pytest.raises(ValueError, match='format'):
        _read_damit(StringIO(OBJ), format='ply')


@pytest.mark.parametrize(
    'data',
    [
        OBJ.replace('v 2 0 0', 'v 2 0'),
        OBJ.replace('v 2 0 0', 'v 2 0 0 1'),
        OBJ.replace('v 2 0 0', 'v x 0 0'),
        OBJ.replace('v 2 0 0', 'v inf 0 0'),
        OBJ.replace('f 1 2 3', 'f 1 2'),
        OBJ.replace('f 1 2 3', 'f 1 2 3 1'),
        OBJ.replace('f 1 2 3', 'f 0 2 3'),
        OBJ.replace('f 1 2 3', 'f 4 2 3'),
        OBJ.replace('f 1 2 3', 'f -4 -2 -1'),
        OBJ.replace('f 1 2 3', 'f 1.5 2 3'),
        'f 1 2 3\n' + OBJ,
        OBJ.replace('f 1 2 3\n', ''),
    ],
    ids=[
        'short-vertex',
        'homogeneous-vertex',
        'nonnumeric-vertex',
        'nonfinite-vertex',
        'short-face',
        'polygon-face',
        'zero-index',
        'large-positive-index',
        'large-negative-index',
        'noninteger-index',
        'forward-reference',
        'no-facets',
    ],
)
def test_obj_import_rejects_invalid_vertices_and_triangular_faces(data):
    with pytest.raises(ValueError):
        Body.from_DAMIT(StringIO(data))
