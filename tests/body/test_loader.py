"""Checks for loading DAMIT meshes from local files and file objects."""

from contextlib import ExitStack
from dataclasses import FrozenInstanceError
from io import BytesIO, StringIO

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neastris import Body, Facet


SHAPE = """4 4
0 0 0
2 0 0
0 3 0
0 0 4
1 3 2
1 2 4
1 4 3
2 3 4
"""
VERTICES = np.array([[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 4]])
TRIANGLES = VERTICES[[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]]
NORMALS = np.array([
    [0, 0, -1],
    [0, -1, 0],
    [-1, 0, 0],
    np.array([6, 4, 3]) / np.sqrt(61),
])


@pytest.mark.parametrize(
    'source_type',
    ['filename', 'path', 'text-file', 'binary-file', 'string-io', 'bytes-io'],
)
def test_damit_import_accepts_local_paths_and_readable_files(
    tmp_path, source_type
):
    path = tmp_path / 'asteroid shape.txt'
    path.write_text(SHAPE, encoding='utf-8')
    with ExitStack() as stack:
        sources = {
            'filename': str(path),
            'path': path,
            'text-file': stack.enter_context(path.open(encoding='utf-8')),
            'binary-file': stack.enter_context(path.open('rb')),
            'string-io': StringIO(SHAPE),
            'bytes-io': BytesIO(SHAPE.encode('utf-8')),
        }
        source = sources[source_type]
        body = Body.from_DAMIT(source)

        assert_array_equal(body.vertices(), TRIANGLES)
        assert_allclose(body.normals(), NORMALS)
        assert_allclose(body.areas, [3, 4, 6, np.sqrt(61)])
        assert all(isinstance(facet, Facet) for facet in body.facets)
        if hasattr(source, 'read'):
            assert not source.closed
            assert source.read() in ('', b'')


@pytest.mark.parametrize('binary', [False, True])
def test_damit_import_reads_current_position_and_accepts_bom_and_blank_lines(
    binary,
):
    data = 'prefix\n\ufeff\n' + SHAPE.replace(' ', '\t') + '\n'
    source = BytesIO(data.encode('utf-8')) if binary else StringIO(data)
    source.readline()

    body = Body.from_DAMIT(source)

    assert_array_equal(body.vertices(), TRIANGLES)
    assert not source.closed


def test_damit_import_ignores_comment_and_blank_lines_between_records():
    separator = '\n  # comment\n\n  % another comment\n'
    data = '# DAMIT shape model\n% vertex and facet counts\n\n'
    data += separator.join(SHAPE.splitlines())

    body = Body.from_DAMIT(StringIO(data))

    assert_array_equal(body.vertices(), TRIANGLES)
    assert_allclose(body.normals(), NORMALS)


@pytest.mark.parametrize(
    'matrix',
    [
        [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
        [[2, 0.5, 0], [0, 3, 0.2], [0, 0, 4]],
        [[-2, 0.5, 0], [0, 3, 0.2], [0, 0, 4]],
    ],
    ids=['rotation', 'scale-and-shear', 'reflection'],
)
def test_damit_import_transforms_geometry_and_preserves_surface_orientation(
    matrix,
):
    matrix = np.asarray(matrix, dtype=float)
    expected = TRIANGLES @ matrix.T
    normal = NORMALS @ np.linalg.inv(matrix)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    if np.linalg.det(matrix) < 0:
        expected = expected[:, ::-1, :]

    body = Body.from_DAMIT(StringIO(SHAPE), 250.0, 3600.0, matrix)
    matrix[:] = 0.0

    assert_allclose(body.vertices(), expected)
    assert_allclose(body.normals(), normal)
    assert body.material.thermal_inertia == 250.0
    assert body.rotation_period == 3600.0
    with pytest.raises(FrozenInstanceError):
        body.material.albedo = 0.2


def test_damit_import_handles_one_facet_and_returns_the_called_class():
    class ImportedBody(Body):
        """A Body subclass using the inherited DAMIT constructor."""

    body = ImportedBody.from_DAMIT(StringIO('3 1\n0 0 0\n1 0 0\n0 1 0\n1 2 3'))

    assert isinstance(body, ImportedBody)
    assert body.vertices().shape == (1, 3, 3)
    assert_array_equal(body.normals(), [[0, 0, 1]])
    assert_allclose(body.areas, [0.5])


@pytest.mark.parametrize(
    ('data', 'message'),
    [
        ('', 'header'),
        (SHAPE.replace('4 4', '4'), 'header'),
        (SHAPE.replace('4 4', '4.0 4'), 'counts'),
        (SHAPE.replace('4 4', '2 4'), 'at least'),
        (SHAPE.replace('4 4', '4 0'), 'at least'),
        (SHAPE.replace('4 4', '4 5'), 'row count'),
        (SHAPE + '1 2 3\n', 'row count'),
        (SHAPE.replace('2 0 0', '2 0'), 'three values'),
        (SHAPE.replace('2 0 0', 'x 0 0'), 'numeric'),
        (SHAPE.replace('2 0 0', 'nan 0 0'), 'finite'),
        (SHAPE.replace('2 0 0', 'inf 0 0'), 'finite'),
        (SHAPE.replace('1 3 2', '1 3 2.5'), 'integers'),
        (SHAPE.replace('1 3 2', '0 3 2'), 'facet indices'),
        (SHAPE.replace('1 3 2', '5 3 2'), 'facet indices'),
        (SHAPE.replace('1 3 2', '1 3 -2'), 'facet indices'),
        (SHAPE.replace('1 3 2', '1 3 1'), 'nondegenerate'),
    ],
)
def test_damit_import_rejects_malformed_mesh_data(data, message):
    with pytest.raises(ValueError, match=message):
        Body.from_DAMIT(StringIO(data))


@pytest.mark.parametrize(
    'matrix', [np.eye(2), np.full((3, 3), np.nan), np.diag([1, 1, 0])]
)
def test_damit_import_rejects_invalid_transforms(matrix):
    with pytest.raises(ValueError, match='transform_matrix'):
        Body.from_DAMIT(StringIO(SHAPE), transform_matrix=matrix)


@pytest.mark.parametrize('source', [None, 123, object()])
def test_damit_import_rejects_unsupported_sources(source):
    with pytest.raises(TypeError, match='source'):
        Body.from_DAMIT(source)


@pytest.mark.parametrize('option', ['thermal_inertia', 'rotation_period'])
def test_damit_import_validates_material_and_spin_period(option):
    with pytest.raises(ValueError):
        Body.from_DAMIT(StringIO(SHAPE), **{option: 0.0})
